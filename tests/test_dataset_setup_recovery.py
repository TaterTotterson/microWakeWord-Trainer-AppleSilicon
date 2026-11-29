"""Exercise fresh Mac preparation with real audio and interrupted HTTP transfers."""

from __future__ import annotations

import importlib.util
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
import wave

from test_dataset_download import server, zipped


ROOT = Path(__file__).resolve().parents[1]
HAS_AUDIO = all(importlib.util.find_spec(name) for name in ("numpy", "scipy", "soundfile", "librosa", "tqdm"))


def audio():
    output = io.BytesIO()
    with wave.open(output, "wb") as stream:
        stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        stream.writeframes(b"\x01\0" * 1600)
    return output.getvalue()


def archive(name, payload, compressed=False):
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode="w:gz" if compressed else "w") as tar:
        member = tarfile.TarInfo(name)
        member.size = len(payload)
        tar.addfile(member, io.BytesIO(payload))
    return output.getvalue()


class DatasetSetupRecoveryTests(unittest.TestCase):
    def test_negative_features_recover_partial_download_and_empty_extraction(self):
        names = ("dinner_party", "dinner_party_eval", "no_speech", "speech")
        routes = {f"/{name}.zip": [(200, zipped(name=f"{name}/one.ninja"), None)] for name in names}
        with tempfile.TemporaryDirectory() as temporary, server(routes) as (base, calls):
            root = Path(temporary)
            scripts = root / "scripts_macos"
            scripts.mkdir()
            shutil.copy2(ROOT / "dataset_download.py", root / "dataset_download.py")
            source = (ROOT / "scripts_macos/fetch_negatives.py").read_text()
            source = source.replace("https://huggingface.co/datasets/kahrendt/microwakeword/resolve/main/", base + "/")
            script = scripts / "fetch_negatives.py"
            script.write_text(source)
            data = root / "data"
            (data / "negative_datasets/dinner_party").mkdir(parents=True)
            (data / "negative_datasets/dinner_party.zip").write_bytes(b"old partial download")
            command = [sys.executable, str(script)]
            first = subprocess.run(command, cwd=data, text=True, capture_output=True, timeout=20)
            self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
            self.assertIn("clean copy automatically", first.stdout)
            self.assertEqual(sum(calls.values()), 4)
            second = subprocess.run(command, cwd=data, text=True, capture_output=True, timeout=20)
            self.assertEqual(second.returncode, 0, second.stdout + second.stderr)
            self.assertEqual(sum(calls.values()), 4)
            self.assertEqual(second.stdout.count("already extracted"), 4)

    @unittest.skipUnless(HAS_AUDIO, "Fresh audio conversion needs the training environment's audio libraries")
    def test_fresh_preparation_repairs_archives_retries_and_keeps_completed_audio(self):
        wav = audio()
        fma = zipped(wav, "fma_small/one.mp3")
        chime = archive("chime/one.48kHz.wav", wav, compressed=True)
        revision = "6762f044d1c88619c7f2006486036192128fb07e"
        routes = {
            "/api/datasets/TaterTotterson/MIT_environmental_impulse_responses": [(200, b'{"siblings": [{"rfilename": "16khz/rir.wav"}]}', None)],
            "/datasets/TaterTotterson/MIT_environmental_impulse_responses/resolve/main/16khz/rir.wav": [(200, wav, None)],
            "/fma/fma_small.zip": [(200, b"temporary bad response", None), (200, fma, None)],
            "/download/chime-home/chime_home.tar.gz": [(200, chime[:18], len(chime)), (200, chime, None)],
        }
        for i in range(10):
            routes[f"/datasets/agkphysics/AudioSet/resolve/{revision}/data/bal_train0{i}.tar"] = [
                (200, archive(f"clip{i}.flac", wav), None)
            ]
        with tempfile.TemporaryDirectory() as temporary, server(routes) as (base, calls):
            root = Path(temporary)
            scripts = root / "scripts_macos"
            scripts.mkdir()
            shutil.copy2(ROOT / "dataset_download.py", root / "dataset_download.py")
            source = (ROOT / "scripts_macos/prepare_datasets.py").read_text()
            for hostname in ("https://huggingface.co", "https://os.unil.cloud.switch.ch", "https://archive.org"):
                source = source.replace(hostname, base)
            script = scripts / "prepare_datasets.py"
            script.write_text(source)
            # The revision probe succeeds locally; every actual download still
            # goes through the real HTTP transport and full file validation.
            bin_dir = root / "bin"
            bin_dir.mkdir()
            probe = bin_dir / "curl"
            probe.write_text("#!/bin/sh\nexit 0\n")
            probe.chmod(0o755)
            data = root / "data"
            (data / "audioset").mkdir(parents=True)
            (data / "audioset/bal_train00.tar").write_bytes(b"old truncated TAR")
            env = {**os.environ, "PATH": str(bin_dir) + os.pathsep + os.environ["PATH"], "PYTHONDONTWRITEBYTECODE": "1"}
            command = [sys.executable, str(script)]
            first = subprocess.run(command, cwd=data, env=env, text=True, capture_output=True, timeout=60)
            self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
            self.assertIn("clean copy automatically", first.stdout)
            self.assertEqual(calls["/fma/fma_small.zip"], 2)
            self.assertEqual(calls["/download/chime-home/chime_home.tar.gz"], 2)
            outputs = [data / "audioset_16k/clip0.wav", data / "fma_16k/one.wav", data / "chime_16k/one.48kHz.wav"]
            before = [path.stat().st_mtime_ns for path in outputs]
            self.assertFalse(list(data.rglob(".preparing")))
            self.assertFalse(list(data.rglob("*.partial")))
            second = subprocess.run(command, cwd=data, env=env, text=True, capture_output=True, timeout=60)
            self.assertEqual(second.returncode, 0, second.stdout + second.stderr)
            self.assertEqual([path.stat().st_mtime_ns for path in outputs], before)
            self.assertEqual(calls["/fma/fma_small.zip"], 2)
            self.assertEqual(calls["/download/chime-home/chime_home.tar.gz"], 2)


if __name__ == "__main__":
    unittest.main()
