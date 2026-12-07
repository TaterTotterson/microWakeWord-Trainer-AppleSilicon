import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER_SOURCE = (
    ROOT
    / "macos"
    / "WakeWordTrainer"
    / "Sources"
    / "WakeWordTrainer"
    / "main.swift"
)
RUN_SCRIPT = ROOT / "run.sh"
TRAIN_SCRIPT = ROOT / "train_microwakeword_macos.sh"
TRAINER_SOURCE = ROOT / "trainer_server.py"


class MacOSLauncherRuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.launcher = LAUNCHER_SOURCE.read_text(encoding="utf-8")
        cls.run_script = RUN_SCRIPT.read_text(encoding="utf-8")
        cls.train_script = TRAIN_SCRIPT.read_text(encoding="utf-8")

    def test_output_handlers_detach_at_eof(self):
        eof_guards = re.findall(
            r"guard !data\.isEmpty else \{\s*"
            r"reader\.readabilityHandler = nil\s*"
            r"return\s*"
            r"\}",
            self.launcher,
            re.MULTILINE,
        )
        self.assertGreaterEqual(len(eof_guards), 2)

    def test_managed_process_detaches_pipe_before_final_wait(self):
        start = self.launcher.index("private func waitForManagedProcessExit")
        end = self.launcher.index("private func terminateBackendProcessNow", start)
        implementation = self.launcher[start:end]

        self.assertLess(
            implementation.index("detachOutputPipe()"),
            implementation.index("process.waitUntilExit()"),
        )

    def test_detach_helper_clears_handler_and_reference(self):
        start = self.launcher.index("private func detachOutputPipe")
        end = self.launcher.index("private func appendLog", start)
        implementation = self.launcher[start:end]

        self.assertIn(
            "outputPipe?.fileHandleForReading.readabilityHandler = nil",
            implementation,
        )
        self.assertIn("outputPipe = nil", implementation)

    def test_dependency_list_drives_install_and_fingerprint(self):
        self.assertIn("UI_DEPENDENCIES=(", self.run_script)
        self.assertIn('export REC_VENV_DIR="$VENV_DIR"', self.run_script)
        self.assertIn('$PIP install "${UI_DEPENDENCIES[@]}"', self.run_script)
        self.assertIn(
            "printf '%s\\n' \"${UI_DEPENDENCIES[@]}\" | /usr/bin/shasum -a 256",
            self.run_script,
        )
        self.assertIn(
            'INSTALLED_DEPENDENCY_FINGERPRINT" != "$EXPECTED_DEPENDENCY_FINGERPRINT',
            self.run_script,
        )
        self.assertIn('dependency_fingerprint > "$PIN_FILE"', self.run_script)
        self.assertNotIn('touch "$PIN_FILE"', self.run_script)

    def test_virtual_environments_support_paths_with_spaces(self):
        for script in (self.run_script, self.train_script):
            self.assertNotRegex(script, r"(?m)^\s*source\s+.*bin/activate")
            self.assertIn("export VIRTUAL_ENV", script)
            self.assertIn('export PATH="$VIRTUAL_ENV/bin:$PATH"', script)

    def test_training_script_supports_stock_macos_bash(self):
        self.assertNotRegex(self.train_script, r"\$\{[^}]+,,\}")
        self.assertIn(
            "printf '%s' \"$BOUNDARY_ONLY\" | tr '[:upper:]' '[:lower:]'",
            self.train_script,
        )

    def test_trainer_source_compiles(self):
        source = TRAINER_SOURCE.read_text(encoding="utf-8")
        compile(source, str(TRAINER_SOURCE), "exec")

    def test_app_updates_preserve_modern_tts_caches(self):
        self.assertIn('"tts-envs/"', self.launcher)
        self.assertIn('"voice-bank/"', self.launcher)
        self.assertIn('"child-voices/"', self.launcher)

    def test_app_updates_preserve_nanowakeword_cache_and_training_data(self):
        self.assertIn('"nanowakeword/"', self.launcher)
        self.assertIn('"tools/nanowakeword-trainer/"', self.launcher)

    def test_native_data_folder_picker_persists_and_migrates_data_safely(self):
        self.assertIn('private let trainerDataDirectoryDefaultsKey = "TrainerDataDirectory"', self.launcher)
        self.assertIn("let panel = NSOpenPanel()", self.launcher)
        self.assertIn('body["action"] as? String == "choose"', self.launcher)
        self.assertIn("migrationProgressIndicator.style = .bar", self.launcher)
        self.assertIn("try verifyMigrationEntries(entries)", self.launcher)
        self.assertIn("try rewriteMovedVirtualEnvironmentReferences(", self.launcher)

        start = self.launcher.index("private func migrateData(")
        end = self.launcher.index("private func validateMigrationPaths", start)
        implementation = self.launcher[start:end]
        verify_index = implementation.index("try verifyMigrationEntries(entries)")
        switch_index = implementation.index(
            "UserDefaults.standard.set(destination.path, forKey: trainerDataDirectoryDefaultsKey)"
        )
        remove_index = implementation.index("try fileManager.removeItem(at: item)")
        self.assertLess(verify_index, switch_index)
        self.assertLess(switch_index, remove_index)

    def test_custom_data_folder_does_not_move_bundled_source(self):
        self.assertIn("sourceRoot = defaultDataRoot", self.launcher)
        self.assertIn('environment["WAKEWORD_TRAINER_DATA_DIR"] = dataRoot.path', self.launcher)
        self.assertIn('"shared_feature_banks/"', self.launcher)
        self.assertIn('"generated_negative_samples/"', self.launcher)

    def test_data_migration_copies_read_only_files_before_restoring_permissions(self):
        start = self.launcher.index("private func copyRegularFile(")
        end = self.launcher.index(
            "private func rewriteMovedVirtualEnvironmentReferences", start
        )
        implementation = self.launcher[start:end]

        writable_index = implementation.index(
            "let writablePermissions = (originalPermissions ?? 0o600) | 0o200"
        )
        open_index = implementation.index(
            "let outputDescriptor = Darwin.open(destination.path, O_WRONLY | O_TRUNC)"
        )
        restore_index = implementation.index(
            "[.posixPermissions: originalPermissions]", open_index
        )
        self.assertLess(writable_index, open_index)
        self.assertLess(open_index, restore_index)

    def test_data_migration_uses_a_fixed_size_native_copy_buffer(self):
        start = self.launcher.index("private func copyRegularFile(")
        end = self.launcher.index(
            "private func rewriteMovedVirtualEnvironmentReferences", start
        )
        implementation = self.launcher[start:end]

        self.assertIn("let bufferSize = 8 * 1024 * 1024", implementation)
        self.assertIn("UnsafeMutableRawPointer.allocate(", implementation)
        self.assertIn("Darwin.read(inputDescriptor, buffer, bufferSize)", implementation)
        self.assertIn("Darwin.write(", implementation)
        self.assertNotIn("input.read(upToCount:", implementation)

    def test_termination_reply_runs_in_appkit_modal_run_loop(self):
        start = self.launcher.index("func applicationShouldTerminate(")
        end = self.launcher.index("private func startRecoveryWatchdog", start)
        implementation = self.launcher[start:end]

        self.assertIn("CFRunLoopPerformBlock(", implementation)
        self.assertIn(
            "RunLoop.Mode.modalPanel.rawValue as CFString",
            implementation,
        )
        self.assertIn("CFRunLoopWakeUp(mainRunLoop)", implementation)
        self.assertNotIn("DispatchQueue.main.async {", implementation)

    def test_installer_forces_stuck_old_app_to_exit_before_replacing_it(self):
        start = self.launcher.index("private func writeInstallerScript()")
        end = self.launcher.index("private func safePathComponent", start)
        implementation = self.launcher[start:end]

        term_index = implementation.index('kill -TERM "$APP_PID"')
        kill_index = implementation.index('kill -KILL "$APP_PID"')
        target_index = implementation.index(
            'TARGET_PARENT="$(dirname "$TARGET_APP")"'
        )
        self.assertLess(term_index, kill_index)
        self.assertLess(kill_index, target_index)


@unittest.skipUnless(sys.platform == "darwin" and shutil.which("swiftc"), "Requires the macOS Swift compiler")
class MacOSMigrationSpaceTests(unittest.TestCase):
    """Execute the launcher's actual space check without starting AppKit."""

    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory(prefix="mww-migration-space-")
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name)
        launcher = LAUNCHER_SOURCE.read_text(encoding="utf-8")
        capacity = launcher[
            launcher.index("private enum DataMigrationSpace"):
            launcher.index("private final class BackendManager")
        ]
        check = launcher[
            launcher.index("    private func verifyAvailableSpace("):
            launcher.index("    private func migrationSourceItems(")
        ]
        formatter = launcher[
            launcher.index("    private func formattedBytes("):
            launcher.index("    private func prepareSource(")
        ]
        harness = cls.root / "main.swift"
        harness.write_text(
            "import Foundation\n" + capacity +
            "private struct LauncherError: LocalizedError {\n"
            "    let errorDescription: String?\n"
            "    init(_ message: String) { errorDescription = message }\n"
            "}\nprivate final class MigrationProbe {\n" + check + formatter +
            '    func appendLauncherLog(_ message: String) { print("LOG: " + message) }\n' +
            "    func run(at destination: URL, requiredBytes: Int64) throws {\n"
            "        try verifyAvailableSpace(at: destination, requiredBytes: requiredBytes)\n"
            "    }\n}\n" + r'''
if CommandLine.arguments[1] == "capacity" {
    let inputs = CommandLine.arguments.dropFirst(2).map { Int64($0) }
    let available = DataMigrationSpace.availableBytes(
        importantUsage: inputs[0], volumeAvailable: inputs[1], filesystemFree: inputs[2]
    )
    print(available.map(String.init) ?? "unknown")
} else {
    do {
        try MigrationProbe().run(
            at: URL(fileURLWithPath: CommandLine.arguments[2], isDirectory: true),
            requiredBytes: Int64(CommandLine.arguments[3])!
        )
        print("OK")
    } catch {
        print("ERROR: \(error.localizedDescription)")
    }
}
''', encoding="utf-8")
        cls.binary = cls.root / "migration-space-probe"
        result = subprocess.run(
            [shutil.which("swiftc"), "-module-cache-path", str(cls.root / "module-cache"),
             str(harness), "-o", str(cls.binary)],
            env={**os.environ, "CLANG_MODULE_CACHE_PATH": str(cls.root / "module-cache")},
            text=True, capture_output=True, timeout=90,
        )
        if result.returncode:
            raise AssertionError(result.stdout + result.stderr)

    def probe(self, *arguments):
        result = subprocess.run(
            [str(self.binary), *map(str, arguments)],
            check=True, text=True, capture_output=True, timeout=15,
        )
        return result.stdout.strip()

    def test_capacity_estimates_do_not_hide_available_space(self):
        cases = [
            # Regression: important-usage returns zero on a drive with 700 GB free.
            ((0, 700_000_000_000, 700_000_000_000), "700000000000"),
            ((0, None, 700_000_000_000), "700000000000"),
            ((None, 700_000_000_000, None), "700000000000"),
            # Keep the larger important-usage estimate when it includes purgeable space.
            ((800_000_000_000, 700_000_000_000, 700_000_000_000), "800000000000"),
            ((100, 200, 300), "300"),
            ((0, 0, 0), "0"),
            ((None, None, 0), "0"),
            ((None, None, None), "unknown"),
            ((-1, None, 700_000_000_000), "700000000000"),
        ]
        for inputs, expected in cases:
            with self.subTest(inputs=inputs):
                actual = self.probe("capacity", *(value if value is not None else "unknown" for value in inputs))
                self.assertEqual(actual, expected)

    def test_real_destination_with_free_space_passes_and_logs_capacity(self):
        destination = self.root / "destination with spaces"
        destination.mkdir(exist_ok=True)
        result = self.probe("check", destination, 1)
        self.assertTrue(result.endswith("OK"), result)
        self.assertIn(f"destination={destination}", result)
        self.assertIn("reserve=536870912;", result)
        self.assertRegex(result, r"filesystemFree=\d+;")
        self.assertNotIn("ERROR:", result)

    def test_insufficient_space_reports_destination_available_needed_and_shortfall(self):
        result = self.probe("check", self.root, 4_000_000_000_000_000_000)
        self.assertIn("ERROR: The selected drive does not have enough free space.", result)
        self.assertIn(f"Destination: {self.root}", result)
        self.assertIn("Available:", result)
        self.assertIn("Needed:", result)
        self.assertIn("safety margin", result)
        self.assertIn("more, or choose another drive.", result)
        self.assertIn("reserve=200000000000000000;", result)


if __name__ == "__main__":
    unittest.main()
