#!/usr/bin/env bash
# train_microwakeword_macos.sh
# One-shot: setup (idempotent) + run pipeline on Apple Silicon (macOS).
# Usage:
#   ./train_microwakeword_macos.sh "hey_tater" 50000 100 \
#       --language en --english-accent mixed --tts-mode hybrid \
#       --piper-model /path/to/voice1.onnx --piper-model /path/to/voice2.pt
#
# Hybrid uses Piper as a fourth source when a compatible model is present.

set -euo pipefail

SOURCE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SUPPORT_DIR="${WAKEWORD_TRAINER_SUPPORT_DIR:-${HOME}/.taterwakewordtrainer}"
WORK_DIR="${WAKEWORD_TRAINER_DATA_DIR:-${SUPPORT_DIR}/app/current}"
mkdir -p "$WORK_DIR"
cd "$WORK_DIR"
export WAKEWORD_TRAINER_SUPPORT_DIR="$SUPPORT_DIR"
export WAKEWORD_TRAINER_DATA_DIR="$WORK_DIR"
echo "📁 Trainer source: $SOURCE_DIR"
echo "📁 Training data: $WORK_DIR"

TARGET_WORD="${1:-hey_tater}"
MAX_TTS_SAMPLES="${2:-50000}"
BATCH_SIZE="${3:-100}"
[[ $# -ge 3 ]] && shift 3 || shift $#

# Default language can be overridden by --language or MWW_LANGUAGE
LANGUAGE="${MWW_LANGUAGE:-en}"
ENGLISH_ACCENT="${MWW_ENGLISH_ACCENT:-mixed}"
TTS_MODE="${MWW_TTS_MODE:-hybrid}"
TTS_VOICE_COUNT="${MWW_TTS_VOICE_COUNT:-128}"
CHILD_VOICE_MIX="${MWW_CHILD_VOICE_MIX:-balanced}"
ARTIFACT_SLUG="${MWW_ARTIFACT_SLUG:-}"
BOUNDARY_ONLY="${MWW_BOUNDARY_ONLY:-0}"

# Collect optional flags
PIPER_MODELS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --piper-model) PIPER_MODELS+=("$2"); shift 2 ;;
    --language) LANGUAGE="${2:-}"; shift 2 ;;
    --english-accent) ENGLISH_ACCENT="${2:-}"; shift 2 ;;
    --tts-mode) TTS_MODE="${2:-}"; shift 2 ;;
    --tts-voice-count) TTS_VOICE_COUNT="${2:-}"; shift 2 ;;
    --child-voice-mix) CHILD_VOICE_MIX="${2:-}"; shift 2 ;;
    --boundary-only) BOUNDARY_ONLY=1; shift ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

case "$(printf '%s' "$BOUNDARY_ONLY" | tr '[:upper:]' '[:lower:]')" in
  1|true|yes|on) BOUNDARY_ONLY=1 ;;
  *) BOUNDARY_ONLY=0 ;;
esac

LANGUAGE="$(echo "${LANGUAGE}" | tr '[:upper:]' '[:lower:]')"
if [[ -z "$LANGUAGE" ]]; then
  LANGUAGE="en"
fi
export MWW_LANGUAGE="$LANGUAGE"
echo "🌐 Training language: $LANGUAGE"

ENGLISH_ACCENT="$(echo "${ENGLISH_ACCENT}" | tr '[:upper:] -' '[:lower:]__')"
if [[ "$LANGUAGE" != "en" ]]; then
  ENGLISH_ACCENT="mixed"
fi
case "$ENGLISH_ACCENT" in
  mixed|australian|american|british|canadian|irish|scottish|new_zealand|indian|south_african) ;;
  *) echo "❌ Invalid English accent '${ENGLISH_ACCENT}'."; exit 1 ;;
esac
export MWW_ENGLISH_ACCENT="$ENGLISH_ACCENT"
if [[ "$LANGUAGE" == "en" ]]; then
  echo "🎙️  English accent emphasis: $ENGLISH_ACCENT"
fi

TTS_MODE="$(echo "${TTS_MODE}" | tr '[:upper:]' '[:lower:]')"
case "$TTS_MODE" in
  modern|piper-pocket|piper+pocket) TTS_MODE="piper_pocket" ;;
  piper_pocket|hybrid|piper) ;;
  *) echo "❌ Invalid TTS mode '${TTS_MODE}'. Choose piper_pocket, hybrid, or piper."; exit 1 ;;
esac
if [[ ! "$TTS_VOICE_COUNT" =~ ^[1-9][0-9]*$ ]]; then
  echo "❌ --tts-voice-count must be a positive integer."
  exit 1
fi
export MWW_TTS_MODE="$TTS_MODE" MWW_TTS_VOICE_COUNT="$TTS_VOICE_COUNT"
case "$CHILD_VOICE_MIX" in balanced|off) ;; *) echo "❌ --child-voice-mix must be balanced or off."; exit 2 ;; esac
export MWW_CHILD_VOICE_MIX="$CHILD_VOICE_MIX"
if [[ "$CHILD_VOICE_MIX" == "balanced" && "$LANGUAGE" == "en" && "$TTS_MODE" != "piper" ]]; then
  echo "🗣️  TTS mode: $TTS_MODE (50% children, 10% teenagers, 40% adults; shared reference voices)"
else
  echo "🗣️  TTS mode: $TTS_MODE (direct final-sample generation)"
fi
if [[ "$BOUNDARY_ONLY" == "1" ]]; then
  echo "🧭 Boundary-only mode: detector models will be preserved."
  boundary_artifact_source="${ARTIFACT_SLUG:-${TARGET_WORD}}"
  BOUNDARY_SAFE_WORD="$(printf '%s' "$boundary_artifact_source" | tr '[:upper:]' '[:lower:]' | sed -E 's/[^a-z0-9]+/_/g; s/^_+//; s/_+$//')"
  if [[ -z "$BOUNDARY_SAFE_WORD" ]]; then
    BOUNDARY_SAFE_WORD="wakeword_$(printf '%s' "$TARGET_WORD" | shasum -a 256 | awk '{print substr($1,1,8)}')"
  fi
  if [[ ! -f "${TRAINED_WAKE_WORDS_DIR:-trained_wake_words}/${BOUNDARY_SAFE_WORD}.wake-bundle.json" ]]; then
    echo "❌ Boundary-only training needs an existing detector bundle for '$TARGET_WORD'." >&2
    echo "   Run one full detector training first." >&2
    exit 1
  fi
  if [[ ! -f "trained_models/wakeword/training_config.yaml" ]]; then
    echo "❌ Boundary-only training needs the retained detector training config for this word." >&2
    echo "   Run one full MicroWakeWord training first." >&2
    exit 1
  fi
fi

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "❌ This script is intended for macOS (Apple Silicon)."; exit 1
fi

# ── Ensure system deps ────────────────────────────────────────────────────────
if ! command -v brew &>/dev/null; then
  echo "❌ Homebrew is required but not found. Install from https://brew.sh/ first."
  exit 1
fi

echo "📦 Ensuring FFmpeg + wget are installed (via Homebrew)…"

# wget first
brew list wget &>/dev/null || brew install wget

ffmpeg_health_check() {
  [[ -x "$FFMPEG_BIN" ]] && "$FFMPEG_BIN" \
    -nostdin \
    -hide_banner \
    -loglevel error \
    -f lavfi \
    -i "anullsrc=r=16000:cl=mono" \
    -t 0.05 \
    -ac 1 \
    -ar 16000 \
    -c:a pcm_s16le \
    -f null \
    - >/dev/null 2>&1
}

repair_selected_ffmpeg() {
  echo "🧯 $FFMPEG_FORMULA health check failed; attempting one Homebrew repair…"
  # Repair the dependency from the observed dyld failure when it is present,
  # then reinstall the selected FFmpeg formula so all links are refreshed.
  if brew list libbluray &>/dev/null; then
    brew reinstall libbluray || true
  fi
  brew reinstall "$FFMPEG_FORMULA" || true
}

select_ffmpeg_formula() {
  FFMPEG_FORMULA="$1"
  brew list "$FFMPEG_FORMULA" &>/dev/null || brew install "$FFMPEG_FORMULA"
  FFMPEG_PREFIX="$(brew --prefix "$FFMPEG_FORMULA")"
  FFMPEG_BIN="$FFMPEG_PREFIX/bin/ffmpeg"
}

# Prefer ffmpeg@7 for stable audio tooling compatibility. Keep the selected
# formula and executable paired; mixing one formula's libraries with another
# ffmpeg from PATH can leave normalization unusable after a Homebrew cleanup.
if brew info ffmpeg@7 &>/dev/null; then
  select_ffmpeg_formula "ffmpeg@7"
  if ! ffmpeg_health_check; then
    repair_selected_ffmpeg
    select_ffmpeg_formula "ffmpeg@7"
  fi
  if ! ffmpeg_health_check; then
    echo "⚠️ ffmpeg@7 is still unhealthy; trying the default FFmpeg formula."
    select_ffmpeg_formula "ffmpeg"
  fi
else
  echo "⚠️ ffmpeg@7 is unavailable; using the default FFmpeg formula."
  select_ffmpeg_formula "ffmpeg"
fi

if ! ffmpeg_health_check; then
  repair_selected_ffmpeg
  select_ffmpeg_formula "$FFMPEG_FORMULA"
fi
if ! ffmpeg_health_check; then
  echo "❌ FFmpeg is installed but cannot perform a basic audio conversion."
  echo "   Selected executable: $FFMPEG_BIN"
  echo "   Repair manually with: brew reinstall libbluray $FFMPEG_FORMULA"
  "$FFMPEG_BIN" -version || true
  exit 1
fi

export FFMPEG_BIN
export MWW_FFMPEG_BIN="$FFMPEG_BIN"
export PATH="$FFMPEG_PREFIX/bin:$PATH"
FFMPEG_VERSION_OUTPUT="$("$FFMPEG_BIN" -version 2>/dev/null)"
echo "✅ Using $(printf '%s\n' "$FFMPEG_VERSION_OUTPUT" | sed -n '1p')"

# Make the chosen ffmpeg visible to local audio tooling on macOS (ARM sometimes needs DYLD_*)
FFMPEG_LIB_DIR="$FFMPEG_PREFIX/lib"
if [[ -d "$FFMPEG_LIB_DIR" ]]; then
  export DYLD_FALLBACK_LIBRARY_PATH="$FFMPEG_LIB_DIR:${DYLD_FALLBACK_LIBRARY_PATH:-}"
  export DYLD_LIBRARY_PATH="$FFMPEG_LIB_DIR:${DYLD_LIBRARY_PATH:-}"
  echo "✅ ffmpeg library path set: $FFMPEG_LIB_DIR"
else
  echo "⚠️ Could not find ffmpeg lib dir at $FFMPEG_LIB_DIR"
fi

# ── venv (ARM64 + pinned stack, install once) ────────────────────────────────
PYTHON_BIN="${PYTHON_BIN:-/opt/homebrew/bin/python3.11}"

# The app launcher prepares REC_VENV_DIR before it starts the UI backend. Keep
# that working environment entirely app-managed. Standalone/headless CLI runs
# do not have it, so give them a small isolated QA environment of their own.
REFERENCE_QA_DEPENDENCIES=(
  "piper-phonemize-cross==1.2.1"
  "silero-vad>=5.0.0"
  "numpy>=1.24.0"
)
CLI_MANAGES_REFERENCE_QA=0

reference_qa_dependencies_ready() {
  local qa_python="$1"
  "$qa_python" - <<'PY' >/dev/null 2>&1
import numpy
import onnxruntime
import torch
from piper_phonemize import phonemize_espeak
from silero_vad import load_silero_vad
PY
}

ensure_reference_qa_environment() {
  local qa_venv qa_python pin_file expected_fingerprint installed_fingerprint

  if [[ -n "${REC_VENV_DIR:-}" ]]; then
    qa_venv="$REC_VENV_DIR"
    qa_python="$qa_venv/bin/python"
    if [[ ! -x "$qa_python" ]] || ! reference_qa_dependencies_ready "$qa_python"; then
      echo "❌ The app-managed reference QA environment is unavailable: $qa_venv"
      echo "   Restart the WakeWord Trainer app so it can repair its recorder dependencies."
      return 1
    fi
    echo "✅ Using app-managed reference QA environment: $qa_venv"
    return 0
  fi

  CLI_MANAGES_REFERENCE_QA=1
  qa_venv="${MWW_CLI_QA_VENV_DIR:-${SUPPORT_DIR}/cli-reference-qa-venv}"
  qa_python="$qa_venv/bin/python"
  pin_file="$qa_venv/.dependency_fingerprint"
  expected_fingerprint="$(printf '%s\n' "${REFERENCE_QA_DEPENDENCIES[@]}" | /usr/bin/shasum -a 256 | awk '{print $1}')"

  if [[ ! -x "$qa_python" ]]; then
    echo "🧪 Creating standalone CLI reference QA environment: $qa_venv"
    arch -arm64 "$PYTHON_BIN" -m venv "$qa_venv"
  fi

  installed_fingerprint="$(tr -d '[:space:]' < "$pin_file" 2>/dev/null || true)"
  if [[ "$installed_fingerprint" != "$expected_fingerprint" ]] || ! reference_qa_dependencies_ready "$qa_python"; then
    echo "📦 Installing standalone CLI reference QA dependencies…"
    "$qa_python" -m pip install -U pip setuptools wheel
    "$qa_python" -m pip install "${REFERENCE_QA_DEPENDENCIES[@]}"
    printf '%s\n' "$expected_fingerprint" > "$pin_file"
  fi

  if ! reference_qa_dependencies_ready "$qa_python"; then
    echo "❌ Standalone CLI reference QA environment is incomplete: $qa_venv"
    return 1
  fi

  export REC_VENV_DIR="$qa_venv"
  echo "✅ Standalone CLI reference QA environment ready: $qa_venv"
}


TF_VERSION="${TF_VERSION:-2.16.2}"
TF_METAL_VERSION="${TF_METAL_VERSION:-1.2.0}"
KERAS_VERSION="${KERAS_VERSION:-3.3.3}"
PROTOBUF_VERSION="${PROTOBUF_VERSION:-4.25.8}"
FLATBUFFERS_VERSION="${FLATBUFFERS_VERSION:-23.5.26}"
TORCH_VERSION="${TORCH_VERSION:-2.9.0}"
TORCHAUDIO_VERSION="${TORCHAUDIO_VERSION:-${TORCH_VERSION}}"

if [[ ! -x ".venv/bin/python" ]]; then
  echo "🧪 Creating ARM64 venv with $PYTHON_BIN"
  mkdir -p .venv
  arch -arm64 "$PYTHON_BIN" -m venv "$(cd .venv && pwd -P)"
fi

# Use the environment directly instead of sourcing bin/activate. Python's
# generated activation script can contain an unquoted absolute path when the
# selected trainer data folder has spaces (for example "WakeWord Trainer Data").
VIRTUAL_ENV="$(pwd)/.venv"
export VIRTUAL_ENV
export PATH="$VIRTUAL_ENV/bin:$PATH"
unset PYTHONHOME || true

# canonical python for the rest of the script (never rely on PATH alone)
PY="$VIRTUAL_ENV/bin/python"
if [[ ! -x "$PY" ]]; then
  echo "❌ venv python not found at $PY"
  exit 1
fi
export PYTHONUNBUFFERED=1
export TORCH_VERSION TORCHAUDIO_VERSION

ensure_torch_audio_stack() {
  if "$PY" - <<PY
import importlib.metadata as md
import sys

expected = {
    "torch": "${TORCH_VERSION}",
    "torchaudio": "${TORCHAUDIO_VERSION}",
}
bad = []
for package, expected_version in expected.items():
    try:
        actual = md.version(package).split("+", 1)[0]
    except md.PackageNotFoundError:
        actual = "<missing>"
    if actual != expected_version:
        bad.append((package, actual, expected_version))

if bad:
    print("Torch audio stack drift detected:")
    for package, actual, expected_version in bad:
        print(f"  - {package}: {actual} (expected {expected_version})")
    sys.exit(1)
PY
  then
    echo "✅ Torch audio stack verified."
  else
    echo "🧯 Repairing torch audio stack to torch==${TORCH_VERSION}, torchaudio==${TORCHAUDIO_VERSION}…"
    "$PY" -m pip install -q "torch==${TORCH_VERSION}" "torchaudio==${TORCHAUDIO_VERSION}"
  fi
}

if [[ ! -f ".venv/.pinned_installed" ]]; then
  echo "🧹 Fresh venv → installing pinned toolchain"
  "$PY" -m pip install -U pip setuptools wheel

  # Pinned TF/Keras stack (stable)
  "$PY" -m pip install \
    "protobuf==${PROTOBUF_VERSION}" \
    "flatbuffers==${FLATBUFFERS_VERSION}" \
    "keras==${KERAS_VERSION}" \
    "tensorflow-macos==${TF_VERSION}" \
    "tensorflow-metal==${TF_METAL_VERSION}"

  # Pinned torch stack
  "$PY" -m pip install "torch==${TORCH_VERSION}" "torchaudio==${TORCH_VERSION}"

  touch ".venv/.pinned_installed"
else
  echo "✅ Reusing existing .venv (no upgrades)"
fi

ensure_torch_audio_stack

# ── HARD FAIL: ensure pip is the venv pip ────────────────────────────────────
VENV_PREFIX="$("$PY" -c 'import sys; print(sys.prefix)')"
"$PY" -m pip -V | grep -q "$VENV_PREFIX" || {
  echo "❌ pip is not using venv ($VENV_PREFIX)"
  "$PY" -m pip -V
  exit 1
}

# ── Sanity prints ────────────────────────────────────────────────────────────
echo "python: $PY"
echo "pip:    $("$PY" -m pip -V | awk '{print $1, $2, $3, $4, $5}')"
"$PY" - <<'PY'
import platform, sys
print("Python:", sys.version.replace("\n"," "))
print("Arch:  ", platform.machine())
PY

# ── Ensure we’re on arm64 + supported Python ─────────────────────────────────
ARCH=$("$PY" -c 'import platform; print(platform.machine())')
PYVER=$("$PY" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')

if [[ "$ARCH" != "arm64" ]]; then
  echo "❌ venv arch is $ARCH (needs arm64). Recreate with:"
  echo "   rm -rf .venv && arch -arm64 $PYTHON_BIN -m venv .venv"
  exit 1
fi
case "$PYVER" in
  3.10|3.11) : ;;
  *) echo "❌ Detected Python $PYVER. Use 3.10 or 3.11 for tensorflow-macos."
     exit 1 ;;
esac

# ── HARD FAIL: verify pinned versions (no silent drift) ──────────────────────
"$PY" "$SOURCE_DIR/scripts_macos/prepare_tensorflow_metal.py"
"$PY" - <<PY
import sys
import importlib.metadata as md
import tensorflow as tf
import keras
import google.protobuf
import flatbuffers
import torch

expected = {
  "tensorflow": "${TF_VERSION}",
  "keras": "${KERAS_VERSION}",
  "protobuf": "${PROTOBUF_VERSION}",
  "flatbuffers": "${FLATBUFFERS_VERSION}",
  "torch": "${TORCH_VERSION}",
  "torchaudio": "${TORCHAUDIO_VERSION}",
}

actual = {
  "tensorflow": tf.__version__,
  "keras": keras.__version__,
  "protobuf": google.protobuf.__version__,
  "flatbuffers": flatbuffers.__version__,
  "torch": torch.__version__.split("+", 1)[0],
  "torchaudio": md.version("torchaudio").split("+", 1)[0],
}

bad = [(k, actual[k], expected[k]) for k in expected if actual[k] != expected[k]]
if bad:
  print("❌ Version drift detected:")
  for k,a,e in bad:
    print(f"  - {k}: {a} (expected {e})")
  print("\nFix by rebuilding venv:")
  print("  rm -rf .venv && arch -arm64 ${PYTHON_BIN} -m venv .venv && ./train_microwakeword_macos.sh ...")
  sys.exit(1)

print("✅ Pinned ML stack verified.")
PY

# Other deps (best-effort)
"$PY" -m pip install -q "git+https://github.com/puddly/pymicro-features@puddly/minimum-cpp-version" \
                           "git+https://github.com/whatsnowplaying/audio-metadata@d4ebb238e6a401bb1a5aaaac60c9e2b3cb30929f" || true
"$PY" -m pip install -q datasets librosa scipy numpy tqdm pyyaml requests ipython jupyter silero-vad || true

# microWakeWord source (editable)
if [[ ! -d "micro-wake-word/.git" ]]; then
  echo "⬇️ Cloning microWakeWord…"
  git clone https://github.com/TaterTotterson/micro-wake-word.git >/dev/null
else
  echo "🔁 Updating microWakeWord…"
  (cd micro-wake-word && git pull --ff-only origin main || true)
fi

"$PY" -m pip install -q -e "$(cd micro-wake-word && pwd -P)" || true

# Piper contributes adult voices in both cloning modes and the legacy route.
if [[ "$TTS_MODE" == "piper" ]]; then
  bash "$SOURCE_DIR/scripts_macos/get_piper_generator.sh"
  ensure_torch_audio_stack
elif [[ "$TTS_MODE" == "hybrid" || "$TTS_MODE" == "piper_pocket" ]]; then
  if bash "$SOURCE_DIR/scripts_macos/get_piper_generator.sh"; then
    ensure_torch_audio_stack
  else
    echo "⚠️  Piper setup failed; $TTS_MODE mode will continue with its selected cloning providers."
  fi
fi

# ── verify Metal GPU (optional) ───────────────────────────────────────────────
"$PY" "$SOURCE_DIR/scripts_macos/prepare_tensorflow_metal.py"
"$PY" - <<'PY'
import tensorflow as tf
devs = tf.config.list_logical_devices()
print("✅ TF logical devices:", [d.name for d in devs])
if not any(d.device_type == "GPU" for d in devs):
    print("⚠️  No GPU logical device detected. Will run on CPU.")
PY

# ── export for inline python ──────────────────────────────────────────────────
export TARGET_WORD MAX_TTS_SAMPLES BATCH_SIZE LANGUAGE MWW_LANGUAGE TTS_MODE TTS_VOICE_COUNT

# ── Resolve optional Piper compatibility voices ──────────────────────────────
DEFAULT_MODEL_PT="piper-sample-generator/models/en_US-libritts_r-medium.pt"
if [[ ${#PIPER_MODELS[@]} -eq 0 ]]; then
  if [[ "$LANGUAGE" == "en" ]]; then
    echo "ℹ️  No --piper-model provided; using default English voice:"
    echo "    $DEFAULT_MODEL_PT"
    mkdir -p "$(dirname "$DEFAULT_MODEL_PT")"
    if [[ ! -f "$DEFAULT_MODEL_PT" ]]; then
      if ! wget -q -O "$DEFAULT_MODEL_PT" \
        "https://github.com/TaterTotterson/piper-sample-generator/releases/download/models/en_US-libritts_r-medium.pt"; then
        rm -f "$DEFAULT_MODEL_PT"
        if [[ "$TTS_MODE" == "piper" ]]; then
          echo "❌ Could not download the required English Piper voice."
          exit 1
        fi
        echo "⚠️  Could not download the English Piper voice; $TTS_MODE mode will use its selected cloning providers."
      fi
    fi
    if [[ -f "$DEFAULT_MODEL_PT" ]]; then
      PIPER_MODELS=("$DEFAULT_MODEL_PT")
    fi
  else
    shopt -s nullglob
    language_voice_models=(piper-sample-generator/voices/"${LANGUAGE}"_*.onnx)
    shopt -u nullglob
    if [[ ${#language_voice_models[@]} -eq 0 ]]; then
      if [[ "$TTS_MODE" == "piper" ]]; then
        echo "❌ No Piper ONNX voice models found for language '${LANGUAGE}'."
        echo "   Expected files matching: piper-sample-generator/voices/${LANGUAGE}_*.onnx"
        exit 1
      fi
      echo "⚠️  No Piper voice found for '${LANGUAGE}'; $TTS_MODE mode will use its selected cloning providers."
    else
      echo "ℹ️  Using ${#language_voice_models[@]} Piper compatibility voice(s) for '${LANGUAGE}':"
      for vf in "${language_voice_models[@]}"; do
        echo "    $vf"
      done
      PIPER_MODELS=("${language_voice_models[@]}")
    fi
  fi
fi

count_matching_files() {
  local dir="$1"
  local pattern="$2"
  if [[ -d "$dir" ]]; then
    find "$dir" -type f -name "$pattern" 2>/dev/null | wc -l | tr -d ' '
  else
    echo "0"
  fi
}

dir_has_matching_files() {
  local dir="$1"
  local pattern="$2"
  local first_match=""
  if [[ -d "$dir" ]]; then
    first_match=$(find "$dir" -type f -name "$pattern" -print -quit 2>/dev/null || true)
  fi
  [[ -n "$first_match" ]]
}

features_dir_ready() {
  local dir="$1"
  [[ -d "$dir/training" && -d "$dir/validation" && -d "$dir/testing" ]]
}

read_cache_key() {
  local key_file="$1"
  if [[ -f "$key_file" ]]; then
    tr -d '\n' < "$key_file"
  fi
}

write_cache_key() {
  local key_file="$1"
  local key_value="$2"
  mkdir -p "$(dirname "$key_file")"
  printf '%s\n' "$key_value" > "$key_file"
}

compute_sample_cache_key() {
  {
    printf 'cache_schema=2\n'
    printf 'target=%s\n' "$TARGET_WORD"
    printf 'samples=%s\n' "$MAX_TTS_SAMPLES"
    printf 'batch=%s\n' "$BATCH_SIZE"
    printf 'language=%s\n' "$LANGUAGE"
    printf 'english_accent=%s\n' "$ENGLISH_ACCENT"
    printf 'tts_mode=%s\n' "$TTS_MODE"
    printf 'voice_count=%s\n' "$TTS_VOICE_COUNT"
    printf 'child_voice_mix=%s\n' "$CHILD_VOICE_MIX"
    printf 'child_voice_mix_version=child-reference-mix-v2-pocket\n'
    printf 'tts_provider_policy=qwen-pocket-v1\n'
    for model_path in "${PIPER_MODELS[@]}"; do
      if [[ -e "$model_path" ]]; then
        stat -f 'model=%N:%m:%z' "$model_path"
      else
        printf 'model_missing=%s\n' "$model_path"
      fi
    done
  } | shasum -a 256 | awk '{print $1}'
}

generation_manifest_matches_requested_corpus() {
  local manifest_path="$1"
  [[ -f "$manifest_path" ]] || return 1
  "$PY" "$SOURCE_DIR/scripts_macos/tts_cache.py" \
    "$manifest_path" \
    --phrase "$TARGET_WORD" \
    --language "$LANGUAGE" \
    --english-accent "$ENGLISH_ACCENT" \
    --tts-mode "$TTS_MODE" \
    --samples "$MAX_TTS_SAMPLES" \
    --batch-size "$BATCH_SIZE" \
    --voice-count "$TTS_VOICE_COUNT" \
    --child-voice-mix "$CHILD_VOICE_MIX"
}

compute_personal_cache_key() {
  if ! dir_has_matching_files "personal_samples" "*.wav"; then
    echo "none"
    return
  fi
  {
    find "personal_samples" -type f -name '*.wav' -exec stat -f 'personal=%N:%m:%z' {} \; | sort
  } | shasum -a 256 | awk '{print $1}'
}

compute_reviewed_negative_cache_key() {
  if ! dir_has_matching_files "negative_samples" "*.wav"; then
    echo "none"
    return
  fi
  {
    find "negative_samples" -type f -name '*.wav' -exec stat -f 'negative=%N:%m:%z' {} \; | sort
  } | shasum -a 256 | awk '{print $1}'
}

compute_generated_negative_cache_key() {
  if ! dir_has_matching_files "generated_negative_samples/combined" "*.wav"; then
    echo "none"
    return
  fi
  {
    if [[ -f "generated_negative_samples/.generation_manifest.json" ]]; then
      shasum -a 256 "generated_negative_samples/.generation_manifest.json"
    fi
    find "generated_negative_samples/combined" -type f -name '*.wav' -exec stat -f 'generated_negative=%N:%m:%z' {} \; | sort
  } | shasum -a 256 | awk '{print $1}'
}

compute_boundary_negative_cache_key() {
  if [[ ! -f "boundary_negative_samples/.generation_manifest.json" ]]; then
    echo "missing"
    return
  fi
  shasum -a 256 "boundary_negative_samples/.generation_manifest.json" | awk '{print $1}'
}

compute_feature_cache_key() {
  local sample_key="$1"
  local personal_key="$2"
  local reviewed_negative_key="$3"
  local generated_negative_key="$4"
  local boundary_negative_key="$5"
  {
    printf 'sample_key=%s\n' "$sample_key"
    printf 'personal_key=%s\n' "$personal_key"
    printf 'reviewed_negative_key=%s\n' "$reviewed_negative_key"
    printf 'generated_negative_key=%s\n' "$generated_negative_key"
    printf 'boundary_negative_key=%s\n' "$boundary_negative_key"
    stat -f 'feature_script=%N:%m:%z' "$SOURCE_DIR/scripts_macos/make_features.py"
    stat -f 'speaker_split_script=%N:%m:%z' "$SOURCE_DIR/voice_mix.py"
    for dataset_dir in mit_rirs audioset_16k fma_16k chime_16k; do
      printf '%s=%s\n' "$dataset_dir" "$(count_matching_files "$dataset_dir" '*.wav')"
    done
  } | shasum -a 256 | awk '{print $1}'
}

SAMPLE_CACHE_KEY_FILE="generated_samples/.cache_key"
SAMPLE_CACHE_STAMP_FILE="generated_samples/.cache_stamp"
FEATURE_CACHE_KEY_FILE="generated_augmented_features/.cache_key"
PERSONAL_FEATURE_CACHE_KEY_FILE="personal_augmented_features/.cache_key"
REVIEWED_NEGATIVE_FEATURE_CACHE_KEY_FILE="reviewed_negative_features/.cache_key"
GENERATED_NEGATIVE_FEATURE_CACHE_KEY_FILE="generated_negative_features/.cache_key"
SAMPLE_CACHE_KEY="$(compute_sample_cache_key)"

# ── (A) clean previous run artifacts that must always be rebuilt ─────────────
echo "🧹 Cleaning previous training outputs…"
rm -f training_parameters.yaml
if [[ "$BOUNDARY_ONLY" != "1" ]]; then
  rm -rf trained_models
fi
echo "✅ Training outputs cleared."

mkdir -p generated_samples

# ── (B) bulk TTS (skip if enough files present) ──────────────────────────────
sample_cache_hit=false
count_existing=$(count_matching_files "generated_samples" "*.wav")
cached_sample_key="$(read_cache_key "$SAMPLE_CACHE_KEY_FILE")"
cached_sample_stamp="$(read_cache_key "$SAMPLE_CACHE_STAMP_FILE")"
if [[ "${count_existing:-0}" -eq "$MAX_TTS_SAMPLES" ]]; then
  if [[ -n "$cached_sample_key" && -n "$cached_sample_stamp" && "$cached_sample_key" == "$SAMPLE_CACHE_KEY" ]] && generation_manifest_matches_requested_corpus "generated_samples/.generation_manifest.json"; then
    sample_cache_hit=true
    echo "✅ Reusing generated samples for the same wake word and voice setup."
  elif generation_manifest_matches_requested_corpus "generated_samples/.generation_manifest.json"; then
    sample_cache_hit=true
    echo "✅ Reusing the persistent TTS corpus after the app update."
    # Preserve the old content identity so matching feature caches remain valid.
    # A genuinely changed phrase or TTS setting fails the manifest check and
    # creates a fresh cache using the stable schema-v2 key.
    if [[ -n "$cached_sample_key" ]]; then
      SAMPLE_CACHE_KEY="$cached_sample_key"
    else
      write_cache_key "$SAMPLE_CACHE_KEY_FILE" "$SAMPLE_CACHE_KEY"
    fi
    if [[ -z "$cached_sample_stamp" ]]; then
      cached_sample_stamp="${SAMPLE_CACHE_KEY}:recovered"
      write_cache_key "$SAMPLE_CACHE_STAMP_FILE" "$cached_sample_stamp"
    fi
  fi
fi

if [[ "$sample_cache_hit" != "true" ]]; then
  if [[ "${count_existing:-0}" -gt 0 || -n "$cached_sample_key" || -n "$cached_sample_stamp" ]]; then
    echo "♻️ Generated sample cache changed or is incomplete; rebuilding generated samples."
    # The generator publishes a replacement only after all age quotas pass QA.
    # Keep the previous WAV corpus until that replacement is ready.
    mkdir -p generated_samples
  fi
else
  echo "ℹ️ Skipping TTS generation because cached samples are still valid."
fi

if [[ "$sample_cache_hit" != "true" ]]; then
  # Do this before launching any expensive TTS engine. A missing QA runtime
  # must fail immediately rather than after hours of successful synthesis.
  ensure_reference_qa_environment
  echo "🎤 Generating ${MAX_TTS_SAMPLES} samples for '${TARGET_WORD}' with ${TTS_MODE} TTS…"
  generator_cmd=(
    "$PY"
    "$SOURCE_DIR/scripts_macos/tts_generate_samples.py"
    "$TARGET_WORD"
    "--language" "$LANGUAGE"
    "--english-accent" "$ENGLISH_ACCENT"
    "--tts-mode" "$TTS_MODE"
    "--samples" "$MAX_TTS_SAMPLES"
    "--batch-size" "$BATCH_SIZE"
    "--voice-count" "$TTS_VOICE_COUNT"
    "--child-voice-mix" "$CHILD_VOICE_MIX"
    "--data-dir" "$WORK_DIR"
    "--output-dir" "generated_samples"
    "--ffmpeg" "$FFMPEG_BIN"
  )
  for model_path in "${PIPER_MODELS[@]}"; do
    generator_cmd+=("--piper-model" "$model_path")
  done

  printf 'CMD:'
  printf ' %q' "${generator_cmd[@]}"
  printf '\n'
  "${generator_cmd[@]}"
  generated_files=$(count_matching_files "generated_samples" "*.wav")
  if [[ "${generated_files:-0}" -ne "$MAX_TTS_SAMPLES" ]]; then
    echo "❌ Expected ${MAX_TTS_SAMPLES} generated samples, but found ${generated_files}."
    exit 1
  fi
  write_cache_key "$SAMPLE_CACHE_KEY_FILE" "$SAMPLE_CACHE_KEY"
  write_cache_key "$SAMPLE_CACHE_STAMP_FILE" "${SAMPLE_CACHE_KEY}:$(date +%s)"
fi

# ── (C) pull/prepare shared augmentation datasets ────────────────────────────
# OWW and NWW reuse these raw environmental recordings and room responses even
# when the microWakeWord model itself was not selected.
echo "📚 Preparing augmentation datasets (MIT RIR, AudioSet, FMA, CHiME)…"
"$PY" "$SOURCE_DIR/scripts_macos/prepare_datasets.py"

if [[ "${MWW_GENERATE_ONLY:-0}" == "1" ]]; then
  echo "✅ Shared positive TTS and augmentation corpora are ready; microWakeWord training was not requested."
  exit 0
fi

# ── (D) synthesize optional near-miss phrases for MicroWakeWord ─────────────
# These stay separate from reviewed real-world negatives so the latter can keep
# a stronger training weight. The helper reuses its corpus when the phrase and
# voice configuration are unchanged.
reject_phrases_json="${MWW_GENERATED_NEGATIVE_PHRASES_JSON:-[]}"
if [[ "${MWW_AUTO_REJECT_PHRASES:-0}" == "1" ]]; then
  if suggested_phrases="$("$PY" "$SOURCE_DIR/room_verifier.py" --existing="$reject_phrases_json" -- "$TARGET_WORD" "$LANGUAGE")"; then
    reject_phrases_json="$suggested_phrases"
    echo "Phrases to reject: $reject_phrases_json"
  else
    echo "Could not generate reject phrase suggestions. Continuing with the supplied list."
  fi
fi
generated_negative_cmd=(
  "$PY"
  "$SOURCE_DIR/scripts_macos/generate_negative_tts.py"
  "--phrases-json" "$reject_phrases_json"
  --configured-phrases
  "--target-phrase" "$TARGET_WORD"
  "--root-dir" "generated_negative_samples"
  "--generator-script" "$SOURCE_DIR/scripts_macos/tts_generate_samples.py"
  "--data-dir" "$WORK_DIR"
  "--language" "$LANGUAGE"
  "--english-accent" "$ENGLISH_ACCENT"
  "--tts-mode" "$TTS_MODE"
  "--batch-size" "$BATCH_SIZE"
  "--voice-count" "$TTS_VOICE_COUNT"
  "--child-voice-mix" "$CHILD_VOICE_MIX"
  "--ffmpeg" "$FFMPEG_BIN"
)
for model_path in "${PIPER_MODELS[@]}"; do
  generated_negative_cmd+=("--piper-model" "$model_path")
done
"${generated_negative_cmd[@]}"

# ── (E) trim silence from personal samples, if any exists
if dir_has_matching_files "personal_samples" "*.wav"; then
  echo "✂️ Trimming silence from personal samples…"
  "$PY" "$SOURCE_DIR/scripts_macos/trim_silence.py"
else
  echo "ℹ️ No personal samples uploaded; skipping silence trimming."
fi

echo "🧭 Building wake-end hard negatives for the boundary model…"
"$PY" "$SOURCE_DIR/scripts_macos/prepare_wake_boundary_data.py" \
  --positive-dir "generated_samples" \
  --positive-dir "personal_samples" \
  --output-dir "boundary_negative_samples" \
  --variants 2

# ── (F) build augmenter + spectrogram feature mmaps ───────────────────────────
PERSONAL_CACHE_KEY="$(compute_personal_cache_key)"
REVIEWED_NEGATIVE_CACHE_KEY="$(compute_reviewed_negative_cache_key)"
GENERATED_NEGATIVE_CACHE_KEY="$(compute_generated_negative_cache_key)"
BOUNDARY_NEGATIVE_CACHE_KEY="$(compute_boundary_negative_cache_key)"
SAMPLE_CACHE_STAMP="$(read_cache_key "$SAMPLE_CACHE_STAMP_FILE")"
FEATURE_CACHE_KEY="$(compute_feature_cache_key "${SAMPLE_CACHE_KEY}:${SAMPLE_CACHE_STAMP}" "$PERSONAL_CACHE_KEY" "$REVIEWED_NEGATIVE_CACHE_KEY" "$GENERATED_NEGATIVE_CACHE_KEY" "$BOUNDARY_NEGATIVE_CACHE_KEY")"
feature_cache_hit=false
cached_feature_key="$(read_cache_key "$FEATURE_CACHE_KEY_FILE")"
cached_personal_feature_key="$(read_cache_key "$PERSONAL_FEATURE_CACHE_KEY_FILE")"
cached_reviewed_negative_feature_key="$(read_cache_key "$REVIEWED_NEGATIVE_FEATURE_CACHE_KEY_FILE")"
cached_generated_negative_feature_key="$(read_cache_key "$GENERATED_NEGATIVE_FEATURE_CACHE_KEY_FILE")"

if features_dir_ready "generated_augmented_features" && [[ -n "$cached_feature_key" && "$cached_feature_key" == "$FEATURE_CACHE_KEY" ]]; then
  personal_feature_cache_ok=false
  if [[ "$PERSONAL_CACHE_KEY" == "none" ]]; then
    personal_feature_cache_ok=true
    if [[ -d "personal_augmented_features" ]]; then
      echo "♻️ Removing stale personal feature cache (no personal samples present)."
      rm -rf personal_augmented_features
    fi
  elif features_dir_ready "personal_augmented_features" && [[ -n "$cached_personal_feature_key" && "$cached_personal_feature_key" == "$FEATURE_CACHE_KEY" ]]; then
    personal_feature_cache_ok=true
  fi

  reviewed_negative_feature_cache_ok=false
  if [[ "$REVIEWED_NEGATIVE_CACHE_KEY" == "none" ]]; then
    reviewed_negative_feature_cache_ok=true
    if [[ -d "reviewed_negative_features" ]]; then
      echo "♻️ Removing stale reviewed negative feature cache (no reviewed negative samples present)."
      rm -rf reviewed_negative_features
    fi
  elif features_dir_ready "reviewed_negative_features" && [[ -n "$cached_reviewed_negative_feature_key" && "$cached_reviewed_negative_feature_key" == "$FEATURE_CACHE_KEY" ]]; then
    reviewed_negative_feature_cache_ok=true
  fi

  generated_negative_feature_cache_ok=false
  if [[ "$GENERATED_NEGATIVE_CACHE_KEY" == "none" ]]; then
    generated_negative_feature_cache_ok=true
    if [[ -d "generated_negative_features" ]]; then
      echo "♻️ Removing stale generated hard-negative feature cache (no phrases selected)."
      rm -rf generated_negative_features
    fi
  elif features_dir_ready "generated_negative_features" && [[ -n "$cached_generated_negative_feature_key" && "$cached_generated_negative_feature_key" == "$FEATURE_CACHE_KEY" ]]; then
    generated_negative_feature_cache_ok=true
  fi

  if [[ "$personal_feature_cache_ok" == "true" && "$reviewed_negative_feature_cache_ok" == "true" && "$generated_negative_feature_cache_ok" == "true" ]] && features_dir_ready "boundary_negative_features"; then
    feature_cache_hit=true
  fi
fi

if [[ "$feature_cache_hit" == "true" ]]; then
  echo "✅ Reusing augmented feature caches for the current wake word, personal samples, and hard negatives."
else
  if [[ -d "generated_augmented_features" || -d "personal_augmented_features" || -d "reviewed_negative_features" || -d "generated_negative_features" || -d "boundary_negative_features" ]]; then
    echo "♻️ Feature cache changed; rebuilding augmented features."
    rm -rf generated_augmented_features personal_augmented_features reviewed_negative_features generated_negative_features boundary_negative_features
  fi
  echo "🧪 Building augmented feature sets…"
  "$PY" "$SOURCE_DIR/scripts_macos/make_features.py"
  write_cache_key "$FEATURE_CACHE_KEY_FILE" "$FEATURE_CACHE_KEY"
  if [[ "$PERSONAL_CACHE_KEY" != "none" && -d "personal_augmented_features" ]]; then
    write_cache_key "$PERSONAL_FEATURE_CACHE_KEY_FILE" "$FEATURE_CACHE_KEY"
  fi
  if [[ "$REVIEWED_NEGATIVE_CACHE_KEY" != "none" && -d "reviewed_negative_features" ]]; then
    write_cache_key "$REVIEWED_NEGATIVE_FEATURE_CACHE_KEY_FILE" "$FEATURE_CACHE_KEY"
  fi
  if [[ "$GENERATED_NEGATIVE_CACHE_KEY" != "none" && -d "generated_negative_features" ]]; then
    write_cache_key "$GENERATED_NEGATIVE_FEATURE_CACHE_KEY_FILE" "$FEATURE_CACHE_KEY"
  fi
fi

# ── (G) download precomputed negative spectrograms ────────────────────────────
echo "⬇️ Fetching negative datasets…"
"$PY" "$SOURCE_DIR/scripts_macos/fetch_negatives.py"

# ── (H) write training YAML (tuned for your notebook) ────────────────────────
echo "📝 Writing training config…"
"$PY" "$SOURCE_DIR/scripts_macos/write_training_yaml.py"

# Mined negatives have their own cache; positive TTS/features stay reusable.
mining_args=(
  "--cache-dir" "$WORK_DIR/mined_hard_negatives"
  "--phrase" "$TARGET_WORD" "--language" "$LANGUAGE"
  "--positive-dir" "$WORK_DIR/generated_samples"
  "--download-root" "$WORK_DIR/auto_train_models"
  "--source-dir" "$WORK_DIR/audioset_16k"
  "--source-dir" "$WORK_DIR/fma_16k"
  "--source-dir" "$WORK_DIR/chime_16k"
)
if [[ "$BOUNDARY_ONLY" != "1" ]]; then
  "$PY" "$SOURCE_DIR/mww_hard_negatives.py" prepare "${mining_args[@]}" \
    --training-config "$WORK_DIR/training_parameters.yaml"
fi

# ── (I) train + export (Metal TF) ────────────────────────────────────────────
if [[ "$BOUNDARY_ONLY" != "1" ]]; then
  echo "🏋️ Starting model training and TFLite export (this is the longest stage)…"
  echo "🧠 Model quality: high_accuracy_plus"
  "$PY" -m microwakeword.model_train_eval \
    --training_config=training_parameters.yaml \
    --train 1 \
    --restore_checkpoint 1 \
    --test_tf_nonstreaming 0 \
    --test_tflite_nonstreaming 0 \
    --test_tflite_nonstreaming_quantized 0 \
    --test_tflite_streaming 0 \
    --test_tflite_streaming_quantized 1 \
    --use_weights "best_weights" \
    mixednet \
    --pointwise_filters "128,128,128,128" \
    --repeat_in_block "1,1,1,1" \
    --mixconv_kernel_sizes "[5], [7,11], [9,15], [23]" \
    --residual_connection "0,0,0,0" \
    --first_conv_filters 64 \
    --first_conv_kernel_size 5 \
    --stride 2
  echo "🔎 Checking a bounded hard-negative refinement pass…"
  "$PY" "$SOURCE_DIR/mww_hard_negatives.py" refine "${mining_args[@]}" \
    --training-config "$WORK_DIR/trained_models/wakeword/training_config.yaml" \
    --model "$WORK_DIR/trained_models/wakeword/tflite_stream_state_internal_quant/stream_state_internal_quant.tflite"
fi

BOUNDARY_CONFIG="boundary_training_parameters.yaml"
BOUNDARY_MODEL="trained_models/wake_boundary/tflite_stream_state_internal_quant/stream_state_internal_quant.tflite"
BOUNDARY_CALIBRATION_JSON="trained_models/wake_boundary/tflite_stream_state_internal_quant/boundary_calibration.json"
echo "🧭 Training dedicated wake-end boundary model…"
rm -rf trained_models/wake_boundary
"$PY" "$SOURCE_DIR/scripts_macos/write_boundary_training_yaml.py" \
  --source "training_parameters.yaml" \
  --output "$BOUNDARY_CONFIG" \
  --train-dir "trained_models/wake_boundary" \
  --features-dir "boundary_negative_features" \
  --steps "${MWW_BOUNDARY_TRAINING_STEPS:-20000}"
"$PY" -m microwakeword.model_train_eval \
  --training_config="$BOUNDARY_CONFIG" \
  --train 1 \
  --restore_checkpoint 1 \
  --test_tf_nonstreaming 0 \
  --test_tflite_nonstreaming 0 \
  --test_tflite_nonstreaming_quantized 0 \
  --test_tflite_streaming 0 \
  --test_tflite_streaming_quantized 1 \
  --use_weights "best_weights" \
  mixednet \
  --pointwise_filters "128,128,128,128" \
  --repeat_in_block "1,1,1,1" \
  --mixconv_kernel_sizes "[5], [7,11], [9,15], [23]" \
  --residual_connection "0,0,0,0" \
  --first_conv_filters 64 \
  --first_conv_kernel_size 5 \
  --stride 2
if [[ ! -f "$BOUNDARY_MODEL" ]]; then
  echo "❌ Dedicated wake boundary model was not exported: $BOUNDARY_MODEL"
  exit 1
fi
if (( $(wc -c < "$BOUNDARY_MODEL") > 204800 )); then
  echo "❌ Dedicated wake boundary model exceeds the 200 KiB Echo contract: $BOUNDARY_MODEL" >&2
  exit 1
fi

echo "🎯 Calibrating the per-word wake boundary threshold…"
if "$PY" "$SOURCE_DIR/scripts_macos/calibrate_detector.py" \
  --training-config "trained_models/wakeword/training_config.yaml" \
  --model "$BOUNDARY_MODEL" \
  --output "$BOUNDARY_CALIBRATION_JSON" \
  --target-faph "${MWW_BOUNDARY_CALIBRATION_TARGET_FAPH:-1.0}" \
  --recall-margin "${MWW_BOUNDARY_CALIBRATION_RECALL_MARGIN:-0.01}" \
  --window-sizes "1" \
  --cutoff-min "${MWW_BOUNDARY_CALIBRATION_CUTOFF_MIN:-0.50}" \
  --cutoff-max "${MWW_BOUNDARY_CALIBRATION_CUTOFF_MAX:-0.99}"; then
  echo "✅ Wake boundary calibration complete."
else
  echo "⚠️ Wake boundary calibration failed; packaging with threshold 0.80."
  rm -f "$BOUNDARY_CALIBRATION_JSON"
fi

# ── (J) calibrate detector metadata ────────────────────────────────────────────
CALIBRATION_JSON="trained_models/wakeword/tflite_stream_state_internal_quant/detection_calibration.json"
if [[ "$BOUNDARY_ONLY" != "1" ]]; then
  echo "🎯 Calibrating detector settings for on-device use…"
  if "$PY" "$SOURCE_DIR/scripts_macos/calibrate_detector.py" \
    --training-config "trained_models/wakeword/training_config.yaml" \
    --model "trained_models/wakeword/tflite_stream_state_internal_quant/stream_state_internal_quant.tflite" \
    --output "$CALIBRATION_JSON" \
    --include-near-misses --reuse-matching \
    --target-faph "${MWW_CALIBRATION_TARGET_FAPH:-0.25}" \
    --recall-margin "${MWW_CALIBRATION_RECALL_MARGIN:-0.005}" \
    --window-sizes "${MWW_CALIBRATION_WINDOW_SIZES:-3,4,5,6,7}" \
    --cutoff-min "${MWW_CALIBRATION_CUTOFF_MIN:-0.95}" \
    --cutoff-max "${MWW_CALIBRATION_CUTOFF_MAX:-1.00}"; then
    echo "✅ Detector calibration complete."
  else
    echo "⚠️ Detector calibration failed; packaging with default detector settings."
    rm -f "$CALIBRATION_JSON"
  fi
fi

# ── (J) package artifacts (name by wake word) ─────────────────────────────────
echo "📦 Packaging final model artifacts…"
if [[ "$BOUNDARY_ONLY" == "1" ]]; then
  "$PY" "$SOURCE_DIR/scripts_macos/package_boundary_model.py" \
    "$TARGET_WORD" \
    --safe-word "$BOUNDARY_SAFE_WORD" \
    --output-dir "${TRAINED_WAKE_WORDS_DIR:-trained_wake_words}" \
    --model "$BOUNDARY_MODEL" \
    --calibration "$BOUNDARY_CALIBRATION_JSON"
else
  "$PY" "$SOURCE_DIR/scripts_macos/package_model.py" \
    "$TARGET_WORD" \
    "$LANGUAGE" \
    "$CALIBRATION_JSON" \
    --output-dir "${TRAINED_WAKE_WORDS_DIR:-trained_wake_words}" \
    --artifact-slug "$ARTIFACT_SLUG" \
    --boundary-model "$BOUNDARY_MODEL" \
    --boundary-calibration "$BOUNDARY_CALIBRATION_JSON" \
    --name-by-wake-word

  verifier_slug="$("$PY" -c 'import sys; sys.path.insert(0, sys.argv[1]); from package_model import safe_slug; print(safe_slug(sys.argv[2]))' "$SOURCE_DIR/scripts_macos" "${ARTIFACT_SLUG:-$TARGET_WORD}")"
  verifier_dir="${TRAINED_WAKE_WORDS_DIR:-trained_wake_words}"
  verifier_args=(
    --phrase "$TARGET_WORD" --language "$LANGUAGE"
    --detector "$verifier_dir/$verifier_slug.tflite"
    --detector-metadata "$CALIBRATION_JSON"
    --generated "$WORK_DIR/generated_samples"
    --personal "${PERSONAL_DIR:-$WORK_DIR/personal_samples}"
    --negatives "${NEGATIVE_DIR:-$WORK_DIR/negative_samples}"
    --mined-negatives "$WORK_DIR/mined_hard_negatives"
    --generated-negatives "$WORK_DIR/generated_negative_samples/combined"
    --background "$WORK_DIR/audioset_16k" --background "$WORK_DIR/fma_16k"
    --background "$WORK_DIR/chime_16k" --room-ir "$WORK_DIR/mit_rirs/16khz"
    --negative-generator "$SOURCE_DIR/scripts_macos/generate_negative_tts.py"
    --tts-generator "$SOURCE_DIR/scripts_macos/tts_generate_samples.py"
    --data-dir "$WORK_DIR" --tts-mode "$TTS_MODE" --accent "$ENGLISH_ACCENT"
    --output "$verifier_dir/$verifier_slug.verifier.json"
    --bundle-dir "$verifier_dir" --safe-word "$verifier_slug"
  )
  for model_path in "${PIPER_MODELS[@]}"; do
    verifier_args+=(--piper-model "$model_path")
  done
  if ! "$PY" -u "$SOURCE_DIR/train_room_verifier.py" "${verifier_args[@]}"; then
    echo "⚠️ On-device verifier was not published. The trained wake detector is available."
  fi
fi

echo "🎉 Done."
