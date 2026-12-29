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
