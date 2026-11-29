from __future__ import annotations

import json
import os
import plistlib
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def alive(pid: int) -> bool:
    state = subprocess.run(
        ["ps", "-p", str(pid), "-o", "stat="], capture_output=True, text=True,
    ).stdout.strip()
    return bool(state) and not state.startswith("Z")


class WatcherShutdownTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.watchers: list[subprocess.Popen] = []
        self.job_pids: set[int] = set()
        self.addCleanup(self.stop_fixtures)
        self.trainer = self.directory / "trainer"
        self.trainer.mkdir()
        for name in ("watcher.sh", "watcher_process.py", "watcher_claims.sh"):
            shutil.copyfile(ROOT / name, self.trainer / name)
        self.catalog = self.directory / "catalog"
        self.origin = self.directory / "origin.git"
        self.git(self.directory, "init", "--bare", str(self.origin))
        self.git(self.directory, "init", str(self.catalog))
        self.git(self.catalog, "checkout", "-b", "main")
        self.git(self.catalog, "config", "user.name", "Shutdown test")
        self.git(self.catalog, "config", "user.email", "test@example.invalid")
        (self.catalog / "scripts").mkdir()
        (self.catalog / "scripts/train_issue_wake_word.sh").write_text(
            '#!/bin/bash\nexec "$FAKE_PYTHON" "$FAKE_JOB"\n'
        )
        self.git(self.catalog, "add", ".")
        self.git(self.catalog, "commit", "-m", "Fixture")
        self.git(self.catalog, "remote", "add", "origin", str(self.origin))
        self.git(self.catalog, "push", "-u", "origin", "main")
        self.bin = self.directory / "bin"
        self.bin.mkdir()
        gh = self.bin / "gh"
        gh.write_text(
            '#!/bin/sh\n'
            'if [ "$1" = auth ]; then exit 0; fi\n'
            'if [ "$1" = issue ] && [ "$2" = list ]; then\n'
            ' echo \'[{"number":447,"title":"mww: shutdown test","labels":[],"createdAt":"2026-01-01"}]\'\n'
            ' exit 0\nfi\nexit 2\n'
        )
        gh.chmod(0o755)
        model = self.directory / "model.py"
        model.write_text('''import json, os, signal, subprocess, sys, time
from pathlib import Path
signal.signal(signal.SIGTERM, signal.SIG_IGN)
data = {'pid': os.getpid()}
if len(sys.argv) > 2:
    ready = Path(sys.argv[1] + '.nested')
    nested = subprocess.Popen([sys.executable, __file__, str(ready)], start_new_session=True)
    while not ready.exists(): time.sleep(.01)
    data['nested'] = nested.pid
Path(sys.argv[1]).write_text(json.dumps(data))
while True: time.sleep(1)
''')
        self.job = self.directory / "job.py"
        self.job.write_text('''import json, os, subprocess, sys, time
from pathlib import Path
directory = Path(__file__).parent
normal = subprocess.Popen([sys.executable, str(directory / 'model.py'), str(directory / 'normal')])
detached = subprocess.Popen([sys.executable, str(directory / 'model.py'), str(directory / 'detached'), 'nested'], start_new_session=True)
while not (directory / 'normal').exists() or not (directory / 'detached').exists(): time.sleep(.01)
data = {'root': os.getpid(), 'supervisor': os.getppid(), 'normal': normal.pid, 'detached': detached.pid}
data.update(json.loads((directory / 'detached').read_text()))
data.pop('pid')
(directory / 'pids.json').write_text(json.dumps(data))
while True: time.sleep(1)
''')
        self.env = {
            key: value for key, value in os.environ.items()
            if not key.startswith(("MW_", "MWW_", "TATER_WAKE_"))
        }
        self.env.update({
            "PATH": str(self.bin) + os.pathsep + self.env["PATH"],
            "FAKE_PYTHON": sys.executable, "FAKE_JOB": str(self.job),
            "MW_WATCHER_ID": "shutdown-test", "MW_POLL_SECONDS": "1",
            "MW_CLEANUP_AFTER_PUBLISH": "0", "MW_STOP_GRACE_SECONDS": "0.2",
            "MW_WATCHER_STATE_DIR": str(self.directory / "state"),
            "MW_CATALOG_REPO_DIR": str(self.catalog),
            "TATER_WAKE_TMP_ROOT": str(self.directory / "runtime"),
        })
        self.unrelated = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(600)"], start_new_session=True,
        )
        self.job_pids.add(self.unrelated.pid)

    @staticmethod
    def git(directory: Path, *args: str) -> str:
        return subprocess.check_output(
            ["git", "-C", str(directory), *args], stderr=subprocess.PIPE, text=True,
        )

    def stop_fixtures(self) -> None:
        pidfile = self.directory / "pids.json"
        if pidfile.exists():
            self.job_pids.update(json.loads(pidfile.read_text()).values())
        for proc in self.watchers:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        for pid in self.job_pids:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        for proc in [*self.watchers, self.unrelated]:
            proc.wait(timeout=5)

    def start_watcher(self) -> tuple[subprocess.Popen, dict[str, int]]:
        output = (self.directory / "watcher.log").open("ab")
        self.addCleanup(output.close)
        proc = subprocess.Popen(
            ["/bin/bash", str(self.trainer / "watcher.sh")], cwd=self.trainer,
            env=self.env, stdin=subprocess.DEVNULL, stdout=output, stderr=output,
            start_new_session=True,
        )
        self.watchers.append(proc)
        deadline = time.monotonic() + 12
        while time.monotonic() < deadline:
            pidfile = self.directory / "pids.json"
            if pidfile.exists():
                try:
                    pids = json.loads(pidfile.read_text())
                    self.job_pids.update(pids.values())
                    return proc, pids
                except json.JSONDecodeError:
                    pass
            if proc.poll() is not None:
                break
            time.sleep(.05)
        self.fail((self.directory / "watcher.log").read_text()[-4000:])

    def assert_stopped(self, signum: int, *, whole_group: bool = False) -> None:
        proc, pids = self.start_watcher()
        children = subprocess.check_output(
            ["ps", "-axo", "pid=,ppid="], text=True,
        ).splitlines()
        heartbeat = [int(row.split()[0]) for row in children
                     if int(row.split()[1]) == proc.pid and int(row.split()[0]) != pids["supervisor"]]
        self.job_pids.update(heartbeat)
        if whole_group:
            os.killpg(proc.pid, signum)
        else:
            proc.send_signal(signum)
        code = proc.wait(timeout=10)
        deadline = time.monotonic() + 5
        owned = set(pids.values()) | set(heartbeat)
        while time.monotonic() < deadline and any(alive(pid) for pid in owned):
            time.sleep(.05)
        self.assertEqual([pid for pid in owned if alive(pid)], [])
        self.assertIsNone(self.unrelated.poll(), "Unrelated process was terminated")
        if signum != signal.SIGKILL:
            self.assertEqual(code, 0)
            self.assertFalse((self.directory / "state/lock").exists())
            self.assertEqual(self.git(self.origin, "tag", "--list", "mww-watcher-claim-447"), "")

    def test_ctrl_c_stops_detached_and_stubborn_workers(self) -> None:
        self.assert_stopped(signal.SIGINT)

    def test_termination_stops_detached_and_stubborn_workers(self) -> None:
        self.assert_stopped(signal.SIGTERM)

    def test_terminal_close_stops_detached_and_stubborn_workers(self) -> None:
        self.assert_stopped(signal.SIGHUP)

    def test_workers_stop_when_watcher_is_force_killed(self) -> None:
        self.assert_stopped(signal.SIGKILL)

    def test_workers_stop_when_watchers_entire_group_is_force_killed(self) -> None:
        self.assert_stopped(signal.SIGKILL, whole_group=True)

    def test_duplicate_watcher_preserves_active_watcher_lock(self) -> None:
        proc, _ = self.start_watcher()
        second = subprocess.run(
            ["/bin/bash", str(self.trainer / "watcher.sh")], cwd=self.trainer,
            env=self.env, capture_output=True, text=True, timeout=5,
        )
        self.assertNotEqual(second.returncode, 0)
        self.assertEqual((self.directory / "state/lock/pid").read_text().strip(), str(proc.pid))
        proc.terminate()
        self.assertEqual(proc.wait(timeout=10), 0)

    def test_supervisor_preserves_deferred_publish_exit_code(self) -> None:
        result = subprocess.run(
            [sys.executable, str(ROOT / "watcher_process.py"), "--parent-pid", str(os.getpid()),
             "--", sys.executable, "-c", "raise SystemExit(75)"],
            capture_output=True, text=True, timeout=5,
        )
        self.assertEqual(result.returncode, 75, result.stderr)

    def test_service_restarts_crashes_but_not_clean_stops(self) -> None:
        source = (ROOT / "install_watcher_launchd.sh").read_text()
        plist = source.split('cat > "$PLIST" <<EOF\n', 1)[1].split("\nEOF", 1)[0]
        for name in ("LABEL", "ROOT_DIR", "LOG_DIR"):
            plist = plist.replace("${" + name + "}", "fixture")
        parsed = plistlib.loads(plist.encode())
        self.assertEqual(parsed["KeepAlive"], {"SuccessfulExit": False})


if __name__ == "__main__":
    unittest.main()
