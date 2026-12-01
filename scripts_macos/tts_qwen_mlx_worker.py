#!/usr/bin/env python3
"""Persistent Qwen3-TTS worker accelerated by MLX on Apple Silicon."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tts_resume import ClipCheckpoint

import mlx.core as mx
from mlx_audio.audio_io import write as write_audio
from mlx_audio.tts import load


VOICE_DESIGN_MODEL = "mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-6bit"
VOICE_CLONE_MODEL = "mlx-community/Qwen3-TTS-12Hz-0.6B-Base-6bit"


def read_jsonl(path: Path) -> list[dict]:
    entries = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            entries.append(json.loads(line))
    return entries


def chunks(values: list, size: int):
    for index in range(0, len(values), size):
        yield values[index : index + size]


def build_bank(entries: list[dict], output_dir: Path) -> None:
    checkpoint = ClipCheckpoint(entries, output_dir, {"engine": "qwen-mlx", "model": VOICE_DESIGN_MODEL, "mode": "bank"})
    if not checkpoint.pending:
        return
    model = load(VOICE_DESIGN_MODEL)
    for index, item in enumerate(checkpoint.pending, start=len(checkpoint.completed) + 1):
        mx.random.seed(int(item.get("seed", index)))
        result = next(
            model.generate(
                text=str(item["text"]),
                instruct=str(item["instruct"]),
                lang_code=str(item["language_name"]),
                max_tokens=768,
            )
        )
        with checkpoint.writing(item) as temporary:
            write_audio(temporary, result.audio, result.sample_rate)
        mx.clear_cache()
        if index % 10 == 0 or index == len(entries):
            print(f"Qwen voice design created {index}/{len(entries)}", flush=True)
    checkpoint.finish()


def generate_direct(entries: list[dict], output_dir: Path, batch_size: int) -> None:
    """Create every corpus clip from a fresh VoiceDesign condition."""

    checkpoint = ClipCheckpoint(entries, output_dir, {"engine": "qwen-mlx", "model": VOICE_DESIGN_MODEL, "mode": "direct"})
    if not checkpoint.pending:
        return
    model = load(VOICE_DESIGN_MODEL)
    completed = len(checkpoint.completed)
    for batch in chunks(checkpoint.pending, max(1, batch_size)):
        mx.random.seed(int(batch[0].get("seed", completed + 1)))
        results = model.batch_generate(
            texts=[str(item["text"]) for item in batch],
            instructs=[str(item["instruct"]) for item in batch],
            lang_code=str(batch[0]["language_name"]),
            # Qwen emits 12 acoustic frames per second.  Four seconds is a
            # hard ceiling for a wake phrase and prevents decoder rambling.
            max_tokens=48,
            temperature=0.8,
            top_k=50,
            top_p=0.9,
            repetition_penalty=1.12,
        )
        for result in results:
            item = batch[int(result.sequence_idx)]
            with checkpoint.writing(item) as temporary:
                write_audio(temporary, result.audio, result.sample_rate)
            completed = len(checkpoint.completed)
        mx.clear_cache()
        if completed % 25 == 0 or completed == len(entries):
            print(f"Qwen direct generation created {completed}/{len(entries)}", flush=True)
    checkpoint.finish()


def generate(
    entries: list[dict], output_dir: Path, batch_size: int
) -> None:
    checkpoint = ClipCheckpoint(entries, output_dir, {"engine": "qwen-mlx", "model": VOICE_CLONE_MODEL, "mode": "clone"})
    if not checkpoint.pending:
        return
    model = load(VOICE_CLONE_MODEL)
    grouped: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for item in checkpoint.pending:
        grouped[
            (
                str(item["ref_audio"]),
                str(item["ref_text"]),
                str(item["language_name"]),
            )
        ].append(item)

    completed = len(checkpoint.completed)
    for (ref_audio, ref_text, language_name), group in grouped.items():
        for batch in chunks(group, max(1, batch_size)):
            mx.random.seed(int(batch[0].get("seed", completed + 1)))
            results = model.batch_generate(
                texts=[str(item["text"]) for item in batch],
                ref_audio=ref_audio,
                ref_text=ref_text,
                lang_code=language_name,
                # Reference audio conditions the voice; the limit applies to
                # the newly generated wake phrase, not the reference length.
                max_tokens=min(int(item.get("max_tokens", 48)) for item in batch),
                temperature=0.8,
                top_k=50,
                top_p=0.9,
                repetition_penalty=1.12,
            )
            for result in results:
                item = batch[int(result.sequence_idx)]
                with checkpoint.writing(item) as temporary:
                    write_audio(temporary, result.audio, result.sample_rate)
                completed = len(checkpoint.completed)
            mx.clear_cache()
            if completed % 25 == 0 or completed == len(entries):
                print(f"Qwen generated {completed}/{len(entries)}", flush=True)
    checkpoint.finish()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("bank", "direct", "generate"), required=True)
    parser.add_argument("--input-jsonl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    entries = read_jsonl(args.input_jsonl)
    if not entries:
        return 0
    if args.mode == "bank":
        build_bank(entries, args.output_dir)
    elif args.mode == "direct":
        generate_direct(entries, args.output_dir, args.batch_size)
    else:
        generate(entries, args.output_dir, args.batch_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
