"""Interactive hardware tier setup wizard for local-pdf-rag."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from local_pdf_rag.config import (  # noqa: E402
    DEFAULT_ACTIVE_PROFILE_PATH,
    DEFAULT_PROFILES_PATH,
    PROJECT_ROOT,
    HardwareProfile,
    load_profiles,
    save_active_profile,
)

TIER_ORDER = ("minimum", "recommended", "best")


def check_tool(name: str) -> str | None:
    """Return full executable path if a CLI tool is available on PATH."""
    return shutil.which(name)


def prompt_for_tier(profiles: dict[str, HardwareProfile]) -> HardwareProfile:
    """Prompt the user to choose a hardware tier (1 / 2 / 3)."""
    ordered_keys = [key for key in TIER_ORDER if key in profiles]
    for key in profiles:
        if key not in ordered_keys:
            ordered_keys.append(key)

    print("\nSelect your PC hardware tier:")
    for idx, key in enumerate(ordered_keys, start=1):
        profile = profiles[key]
        vision_flag = "yes" if profile.vision else "no"
        print(
            f"  {idx}. {profile.label}\n"
            f"     Model: {profile.model} ({profile.approx_memory}), "
            f"vision={vision_flag}, num_ctx={profile.num_ctx}, top_k={profile.top_k}"
        )

    while True:
        choice = input(f"\nEnter 1-{len(ordered_keys)} [default 2]: ").strip()
        if not choice:
            default_idx = 2 if len(ordered_keys) >= 2 else 1
            return profiles[ordered_keys[default_idx - 1]]
        if choice.isdigit():
            selected = int(choice)
            if 1 <= selected <= len(ordered_keys):
                return profiles[ordered_keys[selected - 1]]
        print(f"Invalid choice '{choice}'. Enter a number from 1 to {len(ordered_keys)}.")


def run_command(args: list[str], cwd: Path = PROJECT_ROOT) -> int:
    """Run a subprocess command and stream its output."""
    print(f"\nRunning: {' '.join(args)}")
    completed = subprocess.run(args, cwd=str(cwd), check=False)
    return completed.returncode


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="setup_wizard",
        description="Configure hardware tier, install dependencies, and pull the Ollama model.",
    )
    parser.add_argument(
        "--tier",
        choices=TIER_ORDER,
        help="Skip interactive prompt and select a tier directly.",
    )
    parser.add_argument(
        "--skip-sync",
        action="store_true",
        help="Skip running 'uv sync'.",
    )
    parser.add_argument(
        "--skip-pull",
        action="store_true",
        help="Skip running 'ollama pull <model>'.",
    )
    parser.add_argument(
        "--profiles-path",
        default=str(DEFAULT_PROFILES_PATH),
        help="Path to profiles.json.",
    )
    parser.add_argument(
        "--output-path",
        default=str(DEFAULT_ACTIVE_PROFILE_PATH),
        help="Path to write hardware_profile.json.",
    )
    parser.add_argument(
        "--no-launch-hint",
        action="store_true",
        help="Skip printing the manual Streamlit launch command.",
    )
    args = parser.parse_args(argv)

    uv_path = check_tool("uv")
    ollama_path = check_tool("ollama")

    if not args.skip_sync and uv_path is None:
        print("Error: 'uv' was not found on PATH.")
        print("Install uv from: https://docs.astral.sh/uv/getting-started/installation/")
        return 1

    if not args.skip_pull and ollama_path is None:
        print("Error: 'ollama' was not found on PATH.")
        print("Install Ollama from: https://ollama.com/download")
        return 1

    profiles = load_profiles(args.profiles_path)
    profile = profiles[args.tier] if args.tier else prompt_for_tier(profiles)

    if not args.skip_sync:
        code = run_command(["uv", "sync", "--frozen"])
        if code != 0:
            print(f"Error: 'uv sync' failed with exit code {code}.")
            return code

    if not args.skip_pull:
        code = run_command(["ollama", "pull", profile.model])
        if code != 0:
            print(f"Error: 'ollama pull {profile.model}' failed with exit code {code}.")
            return code

    saved_path = save_active_profile(profile, args.output_path)
    print(f"\nSaved hardware profile ({profile.id} / {profile.model}) to: {saved_path}")
    if not args.no_launch_hint:
        print("Start the app with: uv run streamlit run app.py --server.address 127.0.0.1")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
