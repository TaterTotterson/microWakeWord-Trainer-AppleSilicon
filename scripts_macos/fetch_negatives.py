"""Fetch negative training features without trusting interrupted downloads."""

from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from dataset_download import ensure_download


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True, write_through=True)
    out_dir = Path("negative_datasets")
    out_dir.mkdir(exist_ok=True)
    link_root = "https://huggingface.co/datasets/kahrendt/microwakeword/resolve/main/"
    files = ["dinner_party.zip", "dinner_party_eval.zip", "no_speech.zip", "speech.zip"]
    for name in files:
        archive = out_dir / name
        extract_dir = out_dir / name.removesuffix(".zip")
        preparing = out_dir / f".{extract_dir.name}.preparing"
        if not preparing.exists() and any(extract_dir.rglob("*.ninja")):
            print(f"✅ {extract_dir.name} already extracted; skipping.")
            continue
        preparing.touch()
        ensure_download(link_root + name, archive, kind="zip")
        print(f"📦 Extracting {name}…")
        with zipfile.ZipFile(archive, "r") as zf:
            zf.extractall(out_dir)
        if not any(extract_dir.rglob("*.ninja")):
            raise RuntimeError(f"No usable features found in {name}; retry training to recover automatically")
        preparing.unlink()
    print("✅ Negative datasets ready.")


if __name__ == "__main__":
    main()
