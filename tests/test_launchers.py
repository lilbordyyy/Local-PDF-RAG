"""Tests for Windows launcher scripts (install.ps1, run.ps1, uninstall.ps1)."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PS_SCRIPTS = ("install.ps1", "run.ps1", "uninstall.ps1")


def test_powershell_scripts_are_pure_ascii() -> None:
    for name in PS_SCRIPTS:
        raw = (REPO_ROOT / name).read_bytes()
        non_ascii = [b for b in raw if b >= 128]
        assert non_ascii == [], f"{name} contains non-ASCII bytes"


def _write_fake_bin(bin_dir: Path, log_path: Path) -> None:
    bin_dir.mkdir(parents=True, exist_ok=True)
    uv_cmd = (
        "@echo off\r\n"
        f'echo %*>>"{log_path}"\r\n'
        'if /I "%1"=="sync" (\r\n'
        '  if "%FAKE_UV_FAIL_SYNC%"=="1" (\r\n'
        "    echo fake sync failure 1>&2\r\n"
        "    exit 2\r\n"
        "  )\r\n"
        '  echo %* | findstr /C:"--offline" >nul\r\n'
        "  if not errorlevel 1 (\r\n"
        '    if "%FAKE_UV_FAIL_OFFLINE%"=="1" (\r\n'
        "      echo fake offline miss 1>&2\r\n"
        "      exit 1\r\n"
        "    )\r\n"
        "  )\r\n"
        '  if not "%FAKE_UV_SKIP_STREAMLIT%"=="1" (\r\n'
        '    if not exist ".venv\\Scripts" mkdir ".venv\\Scripts"\r\n'
        '    echo stub>".venv\\Scripts\\streamlit.exe"\r\n'
        "  )\r\n"
        "  echo synced 1>&2\r\n"
        "  exit 0\r\n"
        ")\r\n"
        'if /I "%1"=="run" (\r\n'
        "  echo LAUNCH_OK\r\n"
        "  exit 0\r\n"
        ")\r\n"
        "exit 0\r\n"
    )
    (bin_dir / "uv.cmd").write_bytes(uv_cmd.encode("ascii"))
    (bin_dir / "ollama.cmd").write_bytes(b"@echo off\r\nexit 1\r\n")


def _setup_sandbox_app(tmp_path: Path) -> tuple[Path, Path, Path]:
    # Include brackets in path to verify -LiteralPath handling in PS 5.1.
    app_dir = tmp_path / "app [v2]"
    bin_dir = tmp_path / "bin"
    log_path = tmp_path / "uv.log"
    app_dir.mkdir(parents=True, exist_ok=True)
    for name in ("install.ps1", "run.ps1"):
        shutil.copy2(REPO_ROOT / name, app_dir / name)
    (app_dir / "pyproject.toml").write_text('[project]\nname = "local-pdf-rag"\n', encoding="utf-8")
    (app_dir / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    (app_dir / ".python-version").write_text("3.12\n", encoding="utf-8")
    scripts_dir = app_dir / "scripts"
    scripts_dir.mkdir(exist_ok=True)
    (scripts_dir / "setup_wizard.py").write_text("print('WIZARD_OK')\n", encoding="utf-8")
    _write_fake_bin(bin_dir, log_path)
    return app_dir, bin_dir, log_path


def _run_ps51(
    script_path: Path,
    args: list[str],
    bin_dir: Path,
    extra_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    ps51 = Path(os.environ.get("SystemRoot", r"C:\Windows")) / (
        r"System32\WindowsPowerShell\v1.0\powershell.exe"
    )
    env = os.environ.copy()
    env["PATH"] = f"{bin_dir};{env.get('PATH', '')}"
    for key in ("FAKE_UV_FAIL_SYNC", "FAKE_UV_FAIL_OFFLINE", "FAKE_UV_SKIP_STREAMLIT"):
        env.pop(key, None)
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [str(ps51), "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script_path), *args],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
        check=False,
    )


def _read_uv_log(log_path: Path) -> list[str]:
    if not log_path.exists():
        return []
    lines = log_path.read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip()]


@pytest.mark.skipif(os.name != "nt", reason="Windows PowerShell 5.1 launcher test")
def test_install_ps1_writes_sync_stamp_only_after_verified_sync(tmp_path: Path) -> None:
    app_dir, bin_dir, log_path = _setup_sandbox_app(tmp_path)
    stamp_path = app_dir / ".venv" / ".sync-stamp"

    # Failed sync must not write a sync stamp.
    failed = _run_ps51(
        app_dir / "install.ps1",
        ["-Tier", "minimum", "-SkipPull"],
        bin_dir,
        extra_env={"FAKE_UV_FAIL_SYNC": "1"},
    )
    assert failed.returncode != 0
    assert not stamp_path.exists()

    # Successful sync verifies streamlit.exe and writes a 64-hex SHA-256 stamp.
    log_path.unlink(missing_ok=True)
    ok = _run_ps51(app_dir / "install.ps1", ["-Tier", "minimum", "-SkipPull"], bin_dir)
    assert ok.returncode == 0, ok.stdout + ok.stderr
    assert stamp_path.is_file()
    stamp = stamp_path.read_text(encoding="utf-8").strip()
    assert len(stamp) == 64
    assert all(ch in "0123456789abcdef" for ch in stamp)
    calls = _read_uv_log(log_path)
    assert any(line.startswith("sync --frozen") for line in calls)


@pytest.mark.skipif(os.name != "nt", reason="Windows PowerShell 5.1 launcher test")
def test_run_ps1_recovers_partial_and_stale_venv_and_skips_sync_when_fresh(tmp_path: Path) -> None:
    app_dir, bin_dir, log_path = _setup_sandbox_app(tmp_path)
    venv_dir = app_dir / ".venv"
    stamp_path = venv_dir / ".sync-stamp"

    # 1. Partial .venv (directory exists, streamlit.exe missing) triggers sync recovery.
    venv_dir.mkdir(parents=True, exist_ok=True)
    res_partial = _run_ps51(
        app_dir / "run.ps1",
        [],
        bin_dir,
        extra_env={"FAKE_UV_FAIL_OFFLINE": "1"},
    )
    assert res_partial.returncode == 0, res_partial.stdout + res_partial.stderr
    calls_partial = _read_uv_log(log_path)
    assert any("sync --frozen --inexact --offline" in c for c in calls_partial)
    assert any(c == "sync --frozen --inexact" for c in calls_partial)
    assert any(c.startswith("run --no-sync streamlit") for c in calls_partial)
    assert (venv_dir / "Scripts" / "streamlit.exe").is_file()
    first_stamp = stamp_path.read_text(encoding="utf-8").strip()
    assert len(first_stamp) == 64

    # 2. Healthy .venv with matching stamp skips uv sync completely.
    log_path.unlink(missing_ok=True)
    res_fresh = _run_ps51(app_dir / "run.ps1", [], bin_dir)
    assert res_fresh.returncode == 0, res_fresh.stdout + res_fresh.stderr
    calls_fresh = _read_uv_log(log_path)
    assert not any(c.startswith("sync") for c in calls_fresh)
    assert any(c.startswith("run --no-sync streamlit") for c in calls_fresh)

    # 3. Stale .venv after lockfile upgrade triggers resync and updates the stamp.
    (app_dir / "uv.lock").write_text("version = 2\n", encoding="utf-8")
    log_path.unlink(missing_ok=True)
    res_upgrade = _run_ps51(app_dir / "run.ps1", [], bin_dir)
    assert res_upgrade.returncode == 0, res_upgrade.stdout + res_upgrade.stderr
    calls_upgrade = _read_uv_log(log_path)
    assert any(c.startswith("sync --frozen --inexact") for c in calls_upgrade)
    second_stamp = stamp_path.read_text(encoding="utf-8").strip()
    assert second_stamp != first_stamp

    # 4. Failed recovery exits non-zero without launching Streamlit or advancing the stamp.
    (app_dir / "uv.lock").write_text("version = 3\n", encoding="utf-8")
    log_path.unlink(missing_ok=True)
    res_fail = _run_ps51(
        app_dir / "run.ps1",
        [],
        bin_dir,
        extra_env={"FAKE_UV_FAIL_SYNC": "1"},
    )
    assert res_fail.returncode != 0
    calls_fail = _read_uv_log(log_path)
    assert not any(c.startswith("run --no-sync streamlit") for c in calls_fail)
    assert stamp_path.read_text(encoding="utf-8").strip() == second_stamp
