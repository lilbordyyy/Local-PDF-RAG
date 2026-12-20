"""Unit tests for hardware profiles and active profile persistence."""

from __future__ import annotations

from pathlib import Path

from local_pdf_rag.config import load_active_profile, load_profiles, save_active_profile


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
    assert profiles["best"].num_ctx == 4096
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
