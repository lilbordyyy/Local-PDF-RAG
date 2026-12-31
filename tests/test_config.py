"""Unit tests for hardware profiles and active profile persistence."""

from __future__ import annotations

import tempfile
from pathlib import Path

from local_pdf_rag.config import (
    DEFAULT_MODEL_CACHE_DIR,
    get_model_cache_dir,
    load_active_profile,
    load_profiles,
    save_active_profile,
)


def test_load_profiles_contains_three_tiers() -> None:
    profiles = load_profiles()
    assert set(profiles.keys()) == {"minimum", "recommended", "best"}
    assert profiles["minimum"].model == "qwen2.5:1.5b"
    assert profiles["minimum"].num_ctx == 2048
    assert profiles["minimum"].top_k == 3
    assert profiles["minimum"].vision is False
    assert profiles["recommended"].model == "gemma3:4b"
    assert profiles["recommended"].num_ctx == 4096
    assert profiles["recommended"].top_k == 5
    assert profiles["recommended"].vision is True
    assert profiles["best"].model == "qwen2.5vl:7b"
    assert profiles["best"].num_ctx == 8192
    assert profiles["best"].top_k == 6
    assert profiles["best"].vision is True


def test_active_profile_defaults_and_roundtrip(tmp_path: Path) -> None:
    profile_path = tmp_path / "hardware_profile.json"
    default_profile = load_active_profile(profile_path=profile_path)
    assert default_profile.id == "recommended"

    profiles = load_profiles()
    save_active_profile(profiles["minimum"], profile_path=profile_path)
    loaded = load_active_profile(profile_path=profile_path)
    assert loaded.id == "minimum"
    assert loaded.model == "qwen2.5:1.5b"
    assert loaded.custom_model is None


def test_active_profile_persists_custom_installed_model_on_preset(tmp_path: Path) -> None:
    from dataclasses import replace

    profile_path = tmp_path / "hardware_profile.json"
    recommended = load_profiles()["recommended"]
    custom = replace(recommended, model="qwen3:4b", custom_model="qwen3:4b", vision=False)
    save_active_profile(custom, profile_path=profile_path)

    loaded = load_active_profile(profile_path=profile_path)
    assert loaded.id == "recommended"
    assert loaded.model == "qwen3:4b"
    assert loaded.custom_model == "qwen3:4b"
    assert loaded.vision is False
    assert loaded.num_ctx == 4096

    # Reverting back to built-in preset clears custom_model.
    save_active_profile(recommended, profile_path=profile_path)
    restored = load_active_profile(profile_path=profile_path)
    assert restored.model == "gemma3:4b"
    assert restored.custom_model is None
    assert restored.vision is True


def test_corrupt_profile_falls_back_to_recommended(tmp_path: Path) -> None:
    profile_path = tmp_path / "hardware_profile.json"
    profile_path.write_text("{not valid json", encoding="utf-8")
    loaded = load_active_profile(profile_path=profile_path)
    assert loaded.id == "recommended"


def test_model_cache_dir_is_persistent_and_respects_overrides(
    tmp_path: Path, monkeypatch
) -> None:
    temp_root = Path(tempfile.gettempdir()).resolve()
    default_resolved = DEFAULT_MODEL_CACHE_DIR.resolve()
    assert default_resolved != temp_root
    assert temp_root not in default_resolved.parents

    monkeypatch.delenv("FASTEMBED_CACHE_PATH", raising=False)
    assert get_model_cache_dir() == DEFAULT_MODEL_CACHE_DIR

    env_dir = tmp_path / "env-cache"
    monkeypatch.setenv("FASTEMBED_CACHE_PATH", str(env_dir))
    assert get_model_cache_dir() == env_dir

    explicit_dir = tmp_path / "explicit-cache"
    assert get_model_cache_dir(explicit_dir) == explicit_dir


def test_inno_setup_script_matches_version_and_user_scope() -> None:
    from local_pdf_rag import __version__

    repo_root = Path(__file__).resolve().parents[1]
    iss_path = repo_root / "installer" / "Local-PDF-RAG.iss"
    assert iss_path.is_file()

    content = iss_path.read_text(encoding="utf-8")
    assert "PrivilegesRequired=lowest" in content
    assert r"DefaultDirName={localappdata}\Programs\Local-PDF-RAG" in content
    assert f'#define AppVersion "{__version__}"' in content
