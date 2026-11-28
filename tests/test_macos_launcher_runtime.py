import re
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


if __name__ == "__main__":
    unittest.main()
