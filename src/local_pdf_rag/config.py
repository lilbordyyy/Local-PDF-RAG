"""Hardware tier presets and active profile persistence."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROFILES_PATH = PROJECT_ROOT / "config" / "profiles.json"
DEFAULT_ACTIVE_PROFILE_PATH = PROJECT_ROOT / "config" / "hardware_profile.json"
DEFAULT_TIER = "recommended"
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_MODEL_CACHE_DIR = Path.home() / ".cache" / "local-pdf-rag" / "fastembed"


def get_model_cache_dir(cache_dir: Path | str | None = None) -> Path:
    """Return a persistent local cache directory for FastEmbed ONNX models."""
    if cache_dir is not None:
        return Path(cache_dir)
    env_dir = os.environ.get("FASTEMBED_CACHE_PATH", "").strip()
    if env_dir:
        return Path(env_dir)
    return DEFAULT_MODEL_CACHE_DIR


@dataclass(frozen=True)
class HardwareProfile:
    """Model and retrieval settings for a target hardware tier."""

    id: str
    label: str
    target_hardware: str
    model: str
    approx_memory: str
    num_ctx: int
    top_k: int
    vision: bool = False
    custom_model: str | None = None


def load_profiles(profiles_path: Path | str = DEFAULT_PROFILES_PATH) -> dict[str, HardwareProfile]:
    """Load built-in hardware tier presets from JSON."""
    path = Path(profiles_path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    profiles: dict[str, HardwareProfile] = {}
    for key, item in raw.items():
        profiles[key] = HardwareProfile(
            id=str(item.get("id", key)),
            label=str(item["label"]),
            target_hardware=str(item["target_hardware"]),
            model=str(item["model"]),
            approx_memory=str(item["approx_memory"]),
            num_ctx=int(item["num_ctx"]),
            top_k=int(item["top_k"]),
            vision=bool(item.get("vision", False)),
        )
    return profiles


def load_active_profile(
    profile_path: Path | str = DEFAULT_ACTIVE_PROFILE_PATH,
    profiles_path: Path | str = DEFAULT_PROFILES_PATH,
) -> HardwareProfile:
    """Load the saved hardware profile, falling back to the recommended tier."""
    profiles = load_profiles(profiles_path)
    path = Path(profile_path)
    if path.exists():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                raise ValueError("Profile JSON must be an object")
            tier_id = str(raw.get("tier") or raw.get("id") or DEFAULT_TIER)
            raw_custom = raw.get("custom_model")
            custom_model = (
                raw_custom.strip()
                if isinstance(raw_custom, str) and raw_custom.strip()
                else None
            )
            if tier_id in profiles:
                base = profiles[tier_id]
                if custom_model:
                    return HardwareProfile(
                        id=base.id,
                        label=base.label,
                        target_hardware=base.target_hardware,
                        model=custom_model,
                        approx_memory=base.approx_memory,
                        num_ctx=int(raw.get("num_ctx", base.num_ctx)),
                        top_k=int(raw.get("top_k", base.top_k)),
                        vision=bool(raw.get("vision", base.vision)),
                        custom_model=custom_model,
                    )
                return base
            return HardwareProfile(
                id=tier_id,
                label=str(raw.get("label", tier_id)),
                target_hardware=str(raw.get("target_hardware", "Custom")),
                model=custom_model or str(raw["model"]),
                approx_memory=str(raw.get("approx_memory", "Unknown")),
                num_ctx=int(raw.get("num_ctx", 3072)),
                top_k=int(raw.get("top_k", 4)),
                vision=bool(raw.get("vision", False)),
                custom_model=custom_model,
            )
        except (json.JSONDecodeError, KeyError, TypeError, ValueError, OSError):
            pass
    if DEFAULT_TIER in profiles:
        return profiles[DEFAULT_TIER]
    return next(iter(profiles.values()))


def save_active_profile(
    profile: HardwareProfile,
    profile_path: Path | str = DEFAULT_ACTIVE_PROFILE_PATH,
) -> Path:
    """Atomically save the selected hardware profile to disk."""
    path = Path(profile_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"tier": profile.id, **asdict(profile)}
    if payload.get("custom_model") is None:
        payload.pop("custom_model", None)
    text = json.dumps(payload, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return path
