# scripts_macos/get_piper_generator.sh
#!/usr/bin/env bash
set -euo pipefail

PIPER_REPO_URL="https://github.com/TaterTotterson/piper-sample-generator.git"
PYTHON="${PY:-python}"
TORCH_VERSION="${TORCH_VERSION:-2.9.0}"
TORCHAUDIO_VERSION="${TORCHAUDIO_VERSION:-${TORCH_VERSION}}"

download_file() {
  local url="$1"
  local out="$2"

  if command -v curl >/dev/null 2>&1; then
    curl -fsSL "$url" -o "$out"
  elif command -v wget >/dev/null 2>&1; then
    wget -q -O "$out" "$url"
  else
    echo "❌ Need curl or wget to download voice models."
    exit 1
  fi
}

configure_piper_origin() {
  local current_origin

  current_origin="$(git -C piper-sample-generator remote get-url origin 2>/dev/null || true)"
  if [[ -z "$current_origin" ]]; then
    git -C piper-sample-generator remote add origin "$PIPER_REPO_URL"
  elif [[ "$current_origin" != "$PIPER_REPO_URL" ]]; then
    echo "🔁 Updating piper-sample-generator origin to TaterTotterson fork…"
    git -C piper-sample-generator remote set-url origin "$PIPER_REPO_URL"
  fi
}

checkout_piper_generator() {
  echo "⬇️ Setting up TaterTotterson/piper-sample-generator…"
  git init piper-sample-generator >/dev/null
  configure_piper_origin
  git -C piper-sample-generator fetch --depth=1 origin HEAD >/dev/null
  git -C piper-sample-generator checkout -f FETCH_HEAD >/dev/null
}

piper_generator_project_ready() {
  [[ -f "piper-sample-generator/pyproject.toml" || -f "piper-sample-generator/setup.py" ]]
}

# venv assumed active outside
if [[ ! -d "piper-sample-generator/.git" ]] || ! git -C piper-sample-generator rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  checkout_piper_generator
else
  configure_piper_origin
  if ! piper_generator_project_ready; then
    echo "♻️ piper-sample-generator checkout is incomplete; repairing it…"
    checkout_piper_generator
  fi
fi

if ! piper_generator_project_ready; then
  echo "❌ piper-sample-generator is missing setup.py or pyproject.toml after setup."
  exit 1
fi

echo "📦 Installing piper-sample-generator in editable mode…"
"$PYTHON" -m pip install -q -e "$(cd piper-sample-generator && pwd -P)"

# Torch/torchaudio for Mac (MPS works out of the box on Apple Silicon wheels)
"$PYTHON" -m pip install -q "torch==${TORCH_VERSION}" "torchaudio==${TORCHAUDIO_VERSION}"

# (Kept for phonemization parity with your notebook)
"$PYTHON" -m pip install -q piper-phonemize-cross==1.2.1

MODELS_DIR="piper-sample-generator/models"
VOICES_DIR="piper-sample-generator/voices"
mkdir -p "$MODELS_DIR" "$VOICES_DIR"

# English multi-speaker model (used by --language=en)
EN_MODEL_NAME="en_US-libritts_r-medium.pt"
EN_MODEL_URL="https://github.com/TaterTotterson/piper-sample-generator/releases/download/models/${EN_MODEL_NAME}"
if [[ ! -f "${MODELS_DIR}/${EN_MODEL_NAME}" ]]; then
  echo "⬇️ Downloading ${EN_MODEL_NAME}…"
  download_file "${EN_MODEL_URL}" "${MODELS_DIR}/${EN_MODEL_NAME}"
fi
if [[ ! -f "${MODELS_DIR}/${EN_MODEL_NAME}.json" ]]; then
  echo "⬇️ Downloading ${EN_MODEL_NAME}.json…"
  download_file "${EN_MODEL_URL}.json" "${MODELS_DIR}/${EN_MODEL_NAME}.json"
fi

echo "ℹ️ Non-English Piper voices are downloaded on demand for the selected language."

echo "✅ piper-sample-generator ready."
