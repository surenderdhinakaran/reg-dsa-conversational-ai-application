"""The container refuses to start when the database folder would not survive a redeploy."""

from __future__ import annotations

import pytest

from app import aws_secrets, data_volume
from app.data_volume import find_problem, mount_point_for, parse_mount_points

# Trimmed /proc/self/mountinfo lines as Docker writes them.
ROOT = "620 540 0:51 / / rw,relatime master:288 - overlay overlay rw,lowerdir=/var/lib/docker/l1\n"
PROC = "621 620 0:54 / /proc rw,nosuid,nodev,noexec,relatime - proc proc rw\n"
DATA = "640 620 259:1 /home/ubuntu/app/data /app/data rw,relatime - ext4 /dev/nvme0n1p1 rw\n"
CREDS = "641 620 259:1 /home/ubuntu/app/credentials /app/credentials ro,relatime - ext4 /dev/nvme0n1p1 ro\n"
HISTORY_ONLY = "642 620 259:1 /srv/history /app/data/history rw,relatime - ext4 /dev/nvme0n1p1 rw\n"
SPACED = "643 620 259:1 /srv/my\\040data /app/my\\040data rw,relatime - ext4 /dev/nvme0n1p1 rw\n"

WITH_VOLUME = [ROOT, PROC, DATA, CREDS]
WITHOUT_VOLUME = [ROOT, PROC, CREDS]


def test_parse_mount_points_reads_the_fifth_field_and_unescapes_spaces():
    assert parse_mount_points([ROOT, DATA, SPACED, "garbage\n"]) == ["/", "/app/data", "/app/my data"]


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("/app/data", "/app/data"),
        ("/app/data/history", "/app/data"),
        ("/app/database", "/"),  # a sibling with a shared prefix is not inside /app/data
        ("/app", "/"),
    ],
)
def test_mount_point_for_picks_the_most_specific_containing_mount(path, expected):
    assert mount_point_for(path, ["/", "/proc", "/app/data", "/app/credentials"]) == expected


def test_default_database_on_the_data_volume_is_fine():
    assert find_problem({}, "/app", WITH_VOLUME) is None


def test_missing_data_volume_is_reported_with_the_fix():
    problem = find_problem({}, "/app", WITHOUT_VOLUME)
    assert problem is not None
    assert "/app/data" in problem
    assert '-v "$PWD/data:/app/data"' in problem


def test_custom_database_path_is_checked_where_it_really_is():
    env = {"CHAT_HISTORY_DB": "/app/data/history/chat_history.db"}
    assert find_problem(env, "/app", WITH_VOLUME) is None
    assert find_problem(env, "/app", [ROOT, HISTORY_ONLY]) is None
    assert find_problem({"CHAT_HISTORY_DB": "/tmp/chat.db"}, "/app", WITH_VOLUME) is not None


def test_journal_outside_the_volume_is_reported():
    env = {"ANALYTICS_JOURNAL_DIR": "/var/journal"}
    problem = find_problem(env, "/app", WITH_VOLUME)
    assert problem is not None and "/var/journal" in problem


def _fake_container(monkeypatch, tmp_path, mountinfo_lines, in_container=True):
    mountinfo = tmp_path / "mountinfo"
    mountinfo.write_text("".join(mountinfo_lines), encoding="utf-8")
    marker = tmp_path / ".dockerenv"
    if in_container:
        marker.write_text("", encoding="utf-8")
    monkeypatch.setattr(data_volume, "MOUNTINFO_PATH", str(mountinfo))
    monkeypatch.setattr(data_volume, "CONTAINER_MARKERS", (str(marker),))


def test_check_blocks_a_container_without_the_volume(monkeypatch, tmp_path):
    _fake_container(monkeypatch, tmp_path, WITHOUT_VOLUME)
    assert data_volume.check(env={}, cwd="/app") is not None


def test_check_can_be_overridden_for_throwaway_runs(monkeypatch, tmp_path):
    _fake_container(monkeypatch, tmp_path, WITHOUT_VOLUME)
    assert data_volume.check(env={"ALLOW_EPHEMERAL_DATA": "1"}, cwd="/app") is None


def test_check_does_nothing_outside_a_container(monkeypatch, tmp_path):
    _fake_container(monkeypatch, tmp_path, WITHOUT_VOLUME, in_container=False)
    assert data_volume.check(env={}, cwd="/app") is None


def test_check_does_not_block_when_mountinfo_is_unreadable(monkeypatch, tmp_path):
    _fake_container(monkeypatch, tmp_path, WITHOUT_VOLUME)
    monkeypatch.setattr(data_volume, "MOUNTINFO_PATH", str(tmp_path / "missing"))
    assert data_volume.check(env={}, cwd="/app") is None


def test_entrypoint_exits_before_starting_the_app_without_a_volume(monkeypatch):
    started = []
    monkeypatch.setattr(aws_secrets, "load_app_secrets", lambda: [])
    monkeypatch.setattr(data_volume, "check", lambda: "no volume")
    monkeypatch.setattr(aws_secrets.os, "execvp", lambda *a: started.append(a))
    with pytest.raises(SystemExit) as exc:
        aws_secrets.main(["gunicorn", "app.api:app"])
    assert exc.value.code == 1
    assert started == []


def test_entrypoint_starts_the_app_when_the_volume_is_mounted(monkeypatch):
    started = []
    monkeypatch.setattr(aws_secrets, "load_app_secrets", lambda: [])
    monkeypatch.setattr(data_volume, "check", lambda: None)
    monkeypatch.setattr(aws_secrets.os, "execvp", lambda *a: started.append(a))
    aws_secrets.main(["gunicorn", "app.api:app"])
    assert started == [("gunicorn", ["gunicorn", "app.api:app"])]
