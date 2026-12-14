from app.validators import validate_sql


def test_validate_sql_accepts_email_only_when_company_not_required():
    sql = """
    SELECT FINANCIALYEAR, SUM(NETSALES_FP) AS REVENUE
    FROM HEXA_DEV.VW_GENAI_REVENUE_SUMMARY
    WHERE EMAILID = 'user@example.com'
    GROUP BY FINANCIALYEAR
    """.strip()
    is_valid, error = validate_sql(sql, require_company_filter=False)
    assert is_valid is True
    assert error is None


def test_validate_sql_requires_company_filter_when_enabled():
    sql = """
    SELECT FINANCIALYEAR, SUM(NETSALES_FP) AS REVENUE
    FROM HEXA_DEV.VW_GENAI_REVENUE_SUMMARY
    WHERE EMAILID = 'user@example.com'
    GROUP BY FINANCIALYEAR
    """.strip()
    is_valid, error = validate_sql(sql, require_company_filter=True)
    assert is_valid is False
    assert error == "Missing required COMPANYNAME filter (COMPANYNAME = '<company>')"


def test_validate_sql_accepts_company_filter_when_enabled():
    sql = """
    SELECT FINANCIALYEAR, SUM(NETSALES_FP) AS REVENUE
    FROM HEXA_DEV.VW_GENAI_REVENUE_SUMMARY
    WHERE EMAILID = 'user@example.com'
      AND COMPANYNAME ILIKE 'ACME'
    GROUP BY FINANCIALYEAR
    """.strip()
    is_valid, error = validate_sql(sql, require_company_filter=True)
    assert is_valid is True
    assert error is None
