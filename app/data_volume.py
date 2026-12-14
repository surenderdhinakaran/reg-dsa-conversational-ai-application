"""Refuse to start a container whose database folder is not on a mounted volume.

Without ``-v "$PWD/data:/app/data"`` the SQLite database (chat history, user
profiles and usage analytics) is written inside the container, and every
redeploy silently deletes it. The container entrypoint calls ``check`` after
loading settings, so a deploy that forgets the volume fails at once with a
clear message instead of losing data later.

Only applies inside a container (Docker or Podman) on Linux. Set
``ALLOW_EPHEMERAL_DATA=1`` to skip it, for example for a throwaway test run.
"""

from __future__ import annotations

import os
import posixpath
import re
from collections.abc import Iterable, Mapping

# Paths are container (Linux) paths, so use POSIX rules even when tests run on Windows.

DEFAULT_CHAT_HISTORY_DB = "data/chat_history.db"
MOUNTINFO_PATH = "/proc/self/mountinfo"
CONTAINER_MARKERS = ("/.dockerenv", "/run/.containerenv")
_TRUE = {"1", "true", "yes", "on"}
_OCTAL_ESCAPE = re.compile(r"\\([0-7]{3})")


def _unescape(field: str) -> str:
    """mountinfo writes spaces, tabs, newlines and backslashes as octal escapes."""
    return _OCTAL_ESCAPE.sub(lambda m: chr(int(m.group(1), 8)), field)


def parse_mount_points(mountinfo_lines: Iterable[str]) -> list[str]:
    """Mount points from /proc/self/mountinfo (the 5th field of each line)."""
    points = []
    for line in mountinfo_lines:
        fields = line.split()
        if len(fields) >= 5:
            points.append(posixpath.normpath(_unescape(fields[4])))
    return points


def mount_point_for(path: str, mount_points: Iterable[str]) -> str:
    """The most specific mount point that contains ``path``."""
    path = posixpath.normpath(path)
    best = "/"
    for point in mount_points:
        inside = point == "/" or path == point or path.startswith(point.rstrip("/") + "/")
        if inside and len(point) > len(best):
            best = point
    return best


def data_paths(env: Mapping[str, str], cwd: str) -> list[str]:
    """Folders that must survive a redeploy: the database folder and the analytics journal."""
    db = env.get("CHAT_HISTORY_DB") or DEFAULT_CHAT_HISTORY_DB
    paths = [posixpath.dirname(posixpath.join(cwd, db)) or cwd]
    journal = env.get("ANALYTICS_JOURNAL_DIR")
    if journal:
        paths.append(posixpath.join(cwd, journal))
    return [posixpath.normpath(p) for p in paths]


def find_problem(env: Mapping[str, str], cwd: str, mountinfo_lines: Iterable[str]) -> str | None:
    """Return why the data would be lost on redeploy, or None when it is on a volume."""
    points = parse_mount_points(mountinfo_lines)
    for path in data_paths(env, cwd):
        if mount_point_for(path, points) == "/":
            return (
                f"{path} is not on a mounted volume, so the chat history and usage analytics database "
                "would be deleted on the next redeploy. Start the container with "
                '-v "$PWD/data:/app/data" (see data/DOCKER_OPERATIONS.md), or set '
                "ALLOW_EPHEMERAL_DATA=1 for a throwaway test run."
            )
    return None


def check(env: Mapping[str, str] | None = None, cwd: str | None = None) -> str | None:
    """The problem to report, or None when the data is safe or the check does not apply."""
    env = os.environ if env is None else env
    if str(env.get("ALLOW_EPHEMERAL_DATA", "")).strip().lower() in _TRUE:
        return None
    if not any(os.path.exists(marker) for marker in CONTAINER_MARKERS):
        return None  # not in a container: the host's disk is persistent
    try:
        with open(MOUNTINFO_PATH, encoding="utf-8") as f:
            lines = f.readlines()
    except OSError:
        return None  # not Linux, or /proc unavailable: cannot tell, so do not block
    return find_problem(env, cwd or os.getcwd(), lines)
