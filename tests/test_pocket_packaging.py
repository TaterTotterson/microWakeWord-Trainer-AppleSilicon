from pathlib import Path
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class PocketPackagingTests(unittest.TestCase):
    def test_pocket_repairs_only_the_tokenizer_and_reuses_it_offline(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            uname = root / "uname"
            uname.write_text("#!/bin/sh\necho Darwin\n")
            uname.chmod(0o755)
            venv = root / "tts-envs/pocket"
            binary = venv / "bin/python"
            binary.parent.mkdir(parents=True)
            (venv / ".stack-version").write_text("modern-tts-apple-v1:pocket-tts-4.0.1:torch-2.9.1:cpu")
            (root / "tokenizers.py").write_text("class Tokenizer: pass")
            binary.write_text(f"#!{sys.executable}\n" + r'''
import os, sys
from pathlib import Path
root = Path(os.environ["PYTHONPATH"])
if sys.argv[1:3] == ["-m", "pip"]:
    with (root / "installs.log").open("a") as stream:
        print(*sys.argv[2:], file=stream)
    if os.environ.get("FAKE_PIP_FAILURE"):
        raise SystemExit(1)
    (root / "tokenizers.py").write_text("class Tokenizer: get_vocab_size = lambda self: 1")
elif sys.argv[1] == "-c":
    if "platform.machine" in sys.argv[2]:
        print("arm64")
    else:
        exec(sys.argv[2])
elif sys.argv[1] != "-":
    raise SystemExit("Unexpected rebuild")
''')
            binary.chmod(0o755)
            env = dict(os.environ, PATH=f"{root}:{os.environ['PATH']}", PYTHONPATH=str(root),
                       MWW_TTS_PYTHON=str(binary))
            command = ["/bin/bash", str(ROOT / "scripts_macos/setup_modern_tts_envs"),
                       "--engine=pocket", f"--data-dir={root}"]
            failed = subprocess.run(command, env={**env, "FAKE_PIP_FAILURE": "1"}, capture_output=True)
            self.assertNotEqual(failed.returncode, 0)
            self.assertTrue(binary.exists())
            log = root / "installs.log"
            log.write_text("")
            for _ in range(2):
                subprocess.run(command, env=env, check=True, capture_output=True)
            self.assertEqual(log.read_text().splitlines(), ["pip install --no-deps --force-reinstall tokenizers==0.23.3"])

    @unittest.skipUnless(shutil.which("rsync"), "App updates require rsync")
    def test_native_source_updates_preserve_existing_private_login_files(self):
        launcher = (ROOT / "macos/WakeWordTrainer/Sources/WakeWordTrainer/main.swift").read_text()
        implementation = launcher[launcher.index("private func sourceSyncArguments"):]
        exclusions = re.search(r"let excludes = \[(.*?)\]", implementation, re.S)
        self.assertIsNotNone(exclusions)
        names = re.findall(r'"([^"]+)"', exclusions.group(1))
        with tempfile.TemporaryDirectory() as temporary:
            source, target = Path(temporary) / "source", Path(temporary) / "installed"
            source.mkdir(); target.mkdir()
            private = ["community-training/auth/gh/hosts.yml", "community-training/state.json", ".env", ".env.local", ".netrc", "token", "stored_tokens"]
            for name in private:
                (target / name).parent.mkdir(parents=True, exist_ok=True)
                (target / name).write_text("user-owned fixture")
            (source / "pocket_setup.py").write_text("updated source")
            (target / "obsolete.py").write_text("old source")
            subprocess.run(["rsync", "-a", "--delete", *["--exclude=" + name for name in names], str(source) + "/", str(target) + "/"], check=True, capture_output=True)
            self.assertTrue(all((target / name).read_text() == "user-owned fixture" for name in private))
            self.assertEqual((target / "pocket_setup.py").read_text(), "updated source")
            self.assertFalse((target / "obsolete.py").exists())

    @unittest.skipUnless(shutil.which("rsync"), "App packaging requires rsync")
    def test_app_includes_setup_code_but_excludes_accounts_and_downloaded_models(self):
        source = (ROOT / "macos/WakeWordTrainer/scripts/build_app.sh").read_text()
        start = source.index("rsync -a --delete")
        end = source.index('"${SOURCE_SNAPSHOT_DIR}/"', start) + len('"${SOURCE_SNAPSHOT_DIR}/"')
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            repo, output = root / "repo", root / "app-source"
            repo.mkdir(); output.mkdir()
            retained = ["community_api.py", "community_job.py", "community_storage.py", "community_worker.py", "watcher.sh", "watcher_claims.sh", "dataset_download.py", "trainer_server.py", "pocket_setup.py", "watcher_process.py", "scripts_macos/pocket_setup_worker.py", "tts_resume.py", "scripts_macos/tts_piper_worker.py"]
            private = ["community-training/auth/gh/hosts.yml", "community-training/state.json", ".env", ".env.local", ".netrc", "token", "stored_tokens", ".cache/huggingface/token", ".cache/huggingface/pocket-setup/.cloning-ready-en.json", "tts-envs/pocket/model.safetensors"]
            for name in retained + private:
                item = repo / name
                item.parent.mkdir(parents=True, exist_ok=True)
                item.write_text("fixture")
            subprocess.run(["/bin/sh", "-c", source[start:end]], check=True,
                           env={**os.environ, "REPO_ROOT": str(repo), "SOURCE_SNAPSHOT_DIR": str(output)},
                           capture_output=True, text=True)
            self.assertTrue(all((output / name).is_file() for name in retained))
            self.assertTrue(all(not (output / name).exists() for name in private))


if __name__ == "__main__":
    unittest.main()
