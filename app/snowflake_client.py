from __future__ import annotations

from contextlib import contextmanager
from typing import Iterable, Tuple
import json
import re
import threading

import snowflake.connector
from cryptography.hazmat.primitives import serialization

from .config import Settings


class SnowflakeClient:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._conn: snowflake.connector.SnowflakeConnection | None = None
        self._lock = threading.RLock()

    def _auth_method(self) -> str:
        return (self._settings.snowflake_auth_method or "password").strip().lower()

    def _validate_credentials(self) -> None:
        required = {
            "SNOWFLAKE_ACCOUNT": self._settings.snowflake_account,
            "SNOWFLAKE_USER": self._settings.snowflake_user,
            "SNOWFLAKE_WAREHOUSE": self._settings.snowflake_warehouse,
            "SNOWFLAKE_DATABASE": self._settings.snowflake_database,
            "SNOWFLAKE_SCHEMA": self._settings.snowflake_schema,
        }
        auth_method = self._auth_method()
        if auth_method in {"aws_secrets_key_pair", "aws_secret_key_pair", "key_pair_aws_secret"}:
            required["AWS_SECRET_NAME"] = self._settings.aws_secret_name
            required["AWS_REGION"] = self._settings.aws_region
        else:
            required["SNOWFLAKE_PASSWORD"] = self._settings.snowflake_password
        missing = [key for key, value in required.items() if not value]
        if missing:
            raise RuntimeError(f"Missing Snowflake credentials: {', '.join(missing)}")

    def _load_private_key_from_aws_secret(self) -> bytes:
        try:
            import boto3
        except ImportError as exc:
            raise RuntimeError("boto3 is required for Snowflake AWS Secrets Manager auth") from exc

        session_kwargs = {"region_name": self._settings.aws_region}
        if self._settings.aws_access_key_id and self._settings.aws_secret_access_key:
            session_kwargs.update(
                {
                    "aws_access_key_id": self._settings.aws_access_key_id,
                    "aws_secret_access_key": self._settings.aws_secret_access_key,
                }
            )
        if self._settings.aws_session_token:
            session_kwargs["aws_session_token"] = self._settings.aws_session_token

        session = boto3.Session(**session_kwargs)
        client = session.client("secretsmanager")
        response = client.get_secret_value(SecretId=self._settings.aws_secret_name)
        secret_string = response.get("SecretString")
        if not secret_string:
            raise RuntimeError("AWS secret does not contain SecretString")

        try:
            secret = json.loads(secret_string)
        except json.JSONDecodeError as exc:
            raise RuntimeError("AWS secret SecretString must be JSON") from exc

        encrypted_pem = (
            secret.get("EncryptedPEM")
            or secret.get("encrypted_pem")
            or secret.get("private_key")
            or secret.get("PrivateKey")
        )
        passphrase = (
            secret.get("PrivateKeyPassphrase")
            or secret.get("private_key_passphrase")
            or secret.get("passphrase")
        )
        if not encrypted_pem or not passphrase:
            raise RuntimeError("AWS secret must contain EncryptedPEM and PrivateKeyPassphrase")

        private_key = serialization.load_pem_private_key(
            str(encrypted_pem).encode("utf-8"),
            password=str(passphrase).encode("utf-8"),
        )
        return private_key.private_bytes(
            encoding=serialization.Encoding.DER,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        )

    def _open_connection(self) -> snowflake.connector.SnowflakeConnection:
        self._validate_credentials()
        connect_kwargs = {
            "account": self._settings.snowflake_account,
            "user": self._settings.snowflake_user,
            "warehouse": self._settings.snowflake_warehouse,
            "database": self._settings.snowflake_database,
            "schema": self._settings.snowflake_schema,
            "role": self._settings.snowflake_role or None,
            "client_session_keep_alive": True,
            "session_parameters": {
                "STATEMENT_TIMEOUT_IN_SECONDS": self._settings.snowflake_statement_timeout_seconds,
            },
        }
        if self._auth_method() in {"aws_secrets_key_pair", "aws_secret_key_pair", "key_pair_aws_secret"}:
            connect_kwargs["private_key"] = self._load_private_key_from_aws_secret()
        else:
            connect_kwargs["password"] = self._settings.snowflake_password
            connect_kwargs["authenticator"] = self._settings.snowflake_authenticator or None
        return snowflake.connector.connect(**connect_kwargs)

    def _get_connection(self) -> snowflake.connector.SnowflakeConnection:
        with self._lock:
            if self._conn is None or self._conn.is_closed():
                self._conn = self._open_connection()
            return self._conn

    def _reset_connection(self) -> None:
        if self._conn is None:
            return
        try:
            if not self._conn.is_closed():
                self._conn.close()
        finally:
            self._conn = None

    @contextmanager
    def _connect(self):
        conn = self._get_connection()
        yield conn

    def ensure_connection(self) -> None:
        with self._lock:
            _ = self._get_connection()

    def execute(self, sql: str, max_rows: int) -> Tuple[list[str], list[tuple]]:
        with self._lock:
            conn = self._get_connection()
            try:
                with conn.cursor() as cur:
                    cur.execute(sql)
                    rows = cur.fetchmany(max_rows)
                    columns = [col[0] for col in cur.description] if cur.description else []
                    return columns, rows
            except snowflake.connector.errors.Error:
                if conn.is_closed():
                    self._reset_connection()
                raise

    def find_user_by_email(self, email: str, table: str) -> dict | None:
        if not email:
            return None
        safe_table = "".join(ch for ch in table if ch.isalnum() or ch == "_")
        if not safe_table:
            raise ValueError("Invalid user access table name")
        sql = (
            f"SELECT EMAILID, LOGIN_PAGE, TAB_NAME, REPORT_NAME, BLH_REPORT, PAM "
            f"FROM {safe_table} WHERE LOWER(EMAILID) = LOWER(%s) LIMIT 1"
        )
        with self._lock:
            conn = self._get_connection()
            try:
                with conn.cursor() as cur:
                    cur.execute(sql, (email,))
                    row = cur.fetchone()
                    if not row:
                        return None
                    columns = [col[0] for col in cur.description]
                    return dict(zip(columns, row))
            except snowflake.connector.errors.Error:
                if conn.is_closed():
                    self._reset_connection()
                raise

    def find_employee_attributes(self, email: str, table: str, timeout_seconds: int = 10) -> dict | None:
        """Name, department and work country of one employee (most common value per email)."""
        email_text = (email or "").strip()
        if not email_text:
            return None
        if not re.fullmatch(r"[A-Za-z0-9_.$]+", table or ""):
            raise ValueError(f"Unsafe table name: {table}")
        sql = (
            "SELECT MODE(NULLIF(TRIM(EMPLOYEENAME), '')) AS NAME, "
            "MODE(NULLIF(TRIM(DEPARTMENT), '')) AS DEPARTMENT, "
            "MODE(NULLIF(TRIM(WORKCOUNTRY), '')) AS WORKCOUNTRY "
            f"FROM {table} WHERE LOWER(TRIM(EMAILID)) = LOWER(%s)"
        )
        with self._lock:
            conn = self._get_connection()
            try:
                with conn.cursor() as cur:
                    cur.execute(sql, (email_text,), timeout=timeout_seconds)
                    row = cur.fetchone()
            except snowflake.connector.errors.Error:
                if conn.is_closed():
                    self._reset_connection()
                raise
        if not row or not any(row):
            return None
        return {"name": row[0], "department": row[1], "work_country": row[2]}

    def fetch_distinct_companies(self, table_name: str, user_email: str, max_rows: int = 1000) -> list[str]:
        email_text = (user_email or "").strip()
        if not email_text:
            return []
        sql = f"""
            SELECT DISTINCT COMPANYNAME
            FROM {table_name}
            WHERE EMAILID ILIKE %s
              AND COMPANYNAME IS NOT NULL
              AND TRIM(COMPANYNAME) <> ''
            ORDER BY COMPANYNAME
        """
        with self._lock:
            conn = self._get_connection()
            try:
                with conn.cursor() as cur:
                    cur.execute(sql, (email_text,))
                    rows = cur.fetchmany(max_rows)
            except snowflake.connector.errors.Error:
                if conn.is_closed():
                    self._reset_connection()
                raise
        companies: list[str] = []
        for row in rows:
            if not row:
                continue
            value = str(row[0] or "").strip()
            if value:
                companies.append(value)
        return companies

    def fetch_distinct_column_values(
        self,
        table_names: Iterable[str],
        column_name: str,
        max_rows: int = 20000,
    ) -> list[str]:
        column = (column_name or "").strip().upper()
        if not re.fullmatch(r"[A-Z_][A-Z0-9_]*", column):
            raise ValueError(f"Unsafe column name: {column_name}")

        selects: list[str] = []
        seen_tables: set[str] = set()
        for raw_table in table_names:
            table = (raw_table or "").strip()
            if not table or table.upper() in seen_tables:
                continue
            if not re.fullmatch(r"[A-Za-z0-9_.$\"]+", table):
                raise ValueError(f"Unsafe table name: {table}")
            seen_tables.add(table.upper())
            selects.append(
                f"""
                SELECT DISTINCT TRIM(TO_VARCHAR({column})) AS VALUE
                FROM {table}
                WHERE {column} IS NOT NULL
                  AND TRIM(TO_VARCHAR({column})) <> ''
                """
            )

        if not selects:
            return []

        sql = f"""
            SELECT DISTINCT VALUE
            FROM (
                {" UNION ".join(selects)}
            )
            ORDER BY VALUE
        """
        with self._lock:
            conn = self._get_connection()
            try:
                with conn.cursor() as cur:
                    cur.execute(sql)
                    rows = cur.fetchmany(max_rows)
            except snowflake.connector.errors.Error:
                if conn.is_closed():
                    self._reset_connection()
                raise

        values: list[str] = []
        seen_values: set[str] = set()
        for row in rows:
            if not row:
                continue
            value = str(row[0] or "").strip()
            key = value.casefold()
            if value and key not in seen_values:
                seen_values.add(key)
                values.append(value)
        return values

    def fetch_matching_column_values(
        self,
        table_names: Iterable[str],
        column_name: str,
        search_terms: Iterable[str],
        max_rows: int = 500,
    ) -> list[str]:
        column = (column_name or "").strip().upper()
        if not re.fullmatch(r"[A-Z_][A-Z0-9_]*", column):
            raise ValueError(f"Unsafe column name: {column_name}")

        terms = [
            re.sub(r"[^A-Za-z0-9]+", "", str(term or "")).upper()
            for term in search_terms
        ]
        terms = [term for term in terms if len(term) >= 3]
        if not terms:
            return []

        selects: list[str] = []
        params: list[str] = []
        seen_tables: set[str] = set()
        for raw_table in table_names:
            table = (raw_table or "").strip()
            if not table or table.upper() in seen_tables:
                continue
            if not re.fullmatch(r"[A-Za-z0-9_.$\"]+", table):
                raise ValueError(f"Unsafe table name: {table}")
            seen_tables.add(table.upper())
            where_terms = " OR ".join([f"UPPER(TO_VARCHAR({column})) LIKE %s" for _ in terms])
            params.extend([f"%{term}%" for term in terms])
            selects.append(
                f"""
                SELECT DISTINCT TRIM(TO_VARCHAR({column})) AS VALUE
                FROM {table}
                WHERE {column} IS NOT NULL
                  AND TRIM(TO_VARCHAR({column})) <> ''
                  AND ({where_terms})
                """
            )

        if not selects:
            return []

        sql = f"""
            SELECT DISTINCT VALUE
            FROM (
                {" UNION ".join(selects)}
            )
            ORDER BY VALUE
        """
        with self._lock:
            conn = self._get_connection()
            try:
                with conn.cursor() as cur:
                    cur.execute(sql, tuple(params))
                    rows = cur.fetchmany(max_rows)
            except snowflake.connector.errors.Error:
                if conn.is_closed():
                    self._reset_connection()
                raise

        values: list[str] = []
        seen_values: set[str] = set()
        for row in rows:
            if not row:
                continue
            value = str(row[0] or "").strip()
            key = value.casefold()
            if value and key not in seen_values:
                seen_values.add(key)
                values.append(value)
        return values

    def fetch_distinct_column_values_for_email(
        self,
        table_name: str,
        column_name: str,
        user_email: str,
        max_rows: int = 20000,
    ) -> list[str]:
        table = (table_name or "").strip()
        column = (column_name or "").strip().upper()
        email_text = (user_email or "").strip()
        if not table:
            raise ValueError("table_name is required")
        if not email_text:
            raise ValueError("user_email is required")
        if not re.fullmatch(r"[A-Za-z0-9_.$\"]+", table):
            raise ValueError(f"Unsafe table name: {table}")
        if not re.fullmatch(r"[A-Z_][A-Z0-9_]*", column):
            raise ValueError(f"Unsafe column name: {column_name}")

        sql = f"""
            SELECT DISTINCT {column}
            FROM {table}
            WHERE EMAILID = %s
              AND {column} IS NOT NULL
              AND TRIM(TO_VARCHAR({column})) <> ''
            ORDER BY {column}
        """
        with self._lock:
            conn = self._get_connection()
            try:
                with conn.cursor() as cur:
                    cur.execute(sql, (email_text,))
                    rows = cur.fetchmany(max_rows)
            except snowflake.connector.errors.Error:
                if conn.is_closed():
                    self._reset_connection()
                raise

        values: list[str] = []
        seen_values: set[str] = set()
        for row in rows:
            if not row:
                continue
            value = str(row[0] or "").strip()
            key = value.casefold()
            if value and key not in seen_values:
                seen_values.add(key)
                values.append(value)
        return values

    def fetch_schema(self) -> list[dict]:
        with self._lock:
            conn = self._get_connection()
            try:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT table_name, column_name, data_type
                        FROM information_schema.columns
                        WHERE table_schema = %s
                        ORDER BY table_name, ordinal_position
                        """,
                        (self._settings.snowflake_schema,),
                    )
                    rows = cur.fetchall()
            except snowflake.connector.errors.Error:
                if conn.is_closed():
                    self._reset_connection()
                raise

        tables: dict[str, dict] = {}
        for table_name, column_name, data_type in rows:
            entry = tables.setdefault(
                table_name,
                {"table": table_name, "description": None, "columns": []},
            )
            entry["columns"].append({"name": column_name, "type": data_type, "description": None})
        return list(tables.values())

    def close(self) -> None:
        with self._lock:
            self._reset_connection()
