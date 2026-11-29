#!/usr/bin/env python3
"""Compatibility checks for persistent Apple trainer TTS corpora."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from voice_mix import VOICE_MIX_VERSION, child_voice_mix_enabled, read_sample_metadata
from scripts_macos.child_voice_data import DATA_VERSION
from tts_config import ACTIVE_TTS_POLICY, normalize_tts_mode


def manifest_matches_requested_corpus(
    manifest_path: Path,
    *,
    phrase: str,
    language: str,
    english_accent: str,
    tts_mode: str,
    samples: int,
    batch_size: int,
    voice_count: int,
    child_voice_mix: str | None = None,
) -> bool:
    """Return whether an existing corpus matches user-controlled TTS inputs.

    Older manifests did not record batch size or voice count. Their audio is
    still reusable when all fields they did record match, which lets an app
    update adopt the new stable cache key without regenerating the corpus.
    """
    try:
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    except Exception:
        return False
    signature = manifest.get("signature")
    if not isinstance(signature, dict):
        return False
    required: dict[str, Any] = {
        "phrase": phrase,
        "language": language,
        "english_accent": english_accent,
        "tts_mode": normalize_tts_mode(tts_mode),
        "samples": samples,
    }
    if any(signature.get(key) != value for key, value in required.items()):
        return False
    if child_voice_mix is not None:
        if tts_mode != "piper" and signature.get("provider_policy") != ACTIVE_TTS_POLICY:
            return False
        expected = "balanced" if child_voice_mix_enabled(child_voice_mix, language, tts_mode) else "off"
        if signature.get("child_voice_mix", "off") != expected:
            return False
        if expected == "balanced":
            if signature.get("voice_mix_policy", {}).get("version") != VOICE_MIX_VERSION:
                return False
            if signature.get("voice_mix_policy", {}).get("reference_data_version") != DATA_VERSION:
                return False
            if not signature.get("voice_mix_policy", {}).get("variations_checked_before_acceptance"):
                return False
            metadata_path = manifest_path.parent / ".sample_metadata.jsonl"
            if not metadata_path.is_file():
                return False
            try:
                rows = read_sample_metadata(manifest_path.parent)
                if len(rows) != samples or set(rows) != {path.name for path in manifest_path.parent.glob("*.wav")}:
                    return False
            except (OSError, ValueError, KeyError, TypeError):
                return False
    optional = {"batch_size": batch_size, "voice_count": voice_count}
    return all(
        key not in signature or signature.get(key) == value
        for key, value in optional.items()
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--phrase", required=True)
    parser.add_argument("--language", required=True)
    parser.add_argument("--english-accent", required=True)
    parser.add_argument("--tts-mode", required=True)
    parser.add_argument("--samples", required=True, type=int)
    parser.add_argument("--batch-size", required=True, type=int)
    parser.add_argument("--voice-count", required=True, type=int)
    parser.add_argument("--child-voice-mix", choices=("balanced", "off"), default=os.environ.get("MWW_CHILD_VOICE_MIX", "balanced"))
    args = parser.parse_args()
    return 0 if manifest_matches_requested_corpus(
        args.manifest,
        phrase=args.phrase,
        language=args.language,
        english_accent=args.english_accent,
        tts_mode=args.tts_mode,
        samples=args.samples,
        batch_size=args.batch_size,
        voice_count=args.voice_count,
        child_voice_mix=args.child_voice_mix,
    ) else 1


if __name__ == "__main__":
    raise SystemExit(main())
