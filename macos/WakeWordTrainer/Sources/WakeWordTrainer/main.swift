import AppKit
import CryptoKit
import Darwin
import Foundation
@preconcurrency import WebKit

private let trainerPort = 8789
private let appDisplayName = "WakeWord Trainer"
private let appExecutableName = "WakeWordTrainer"
private let appBundleName = "WakeWord Trainer.app"
private let trainerDataDirectoryDefaultsKey = "TrainerDataDirectory"
private let trainerDataFolderName = "WakeWord Trainer Data"

private enum BackendState: Equatable {
    case stopped
    case bootstrapping
    case starting
    case running
    case movingData
    case failed(String)

    var label: String {
        switch self {
        case .stopped:
            return "Stopped"
        case .bootstrapping:
            return "Setting up"
        case .starting:
            return "Starting"
        case .running:
            return "Running"
        case .movingData:
            return "Moving trainer data"
        case .failed(let message):
            return "Failed: \(message)"
        }
    }
}

private struct DataMigrationProgress {
    let fraction: Double
    let detail: String
}

private struct DataMigrationEntry {
    let source: URL
    let destination: URL
    let relativePath: String
    let isDirectory: Bool
    let isSymbolicLink: Bool
    let byteCount: Int64
}

private enum DataMigrationSpace {
    static func availableBytes(
        importantUsage: Int64?,
        volumeAvailable: Int64?,
        filesystemFree: Int64?
    ) -> Int64? {
        // The important-usage estimate can be zero even when the volume has
        // free space. Cross-check it against the destination's free bytes,
        // while retaining any larger estimate that includes purgeable space.
        [importantUsage, volumeAvailable, filesystemFree]
            .compactMap { $0 }
            .filter { $0 >= 0 }
            .max()
    }
}

private final class BackendManager {
    let supportRoot: URL
    let appRoot: URL
    let defaultDataRoot: URL
    private(set) var dataRoot: URL
    let sourceRoot: URL
    let venvDir: URL
    let pythonRoot: URL
    let managedPythonDir: URL
    let logsDir: URL
    let webURL = URL(string: "http://127.0.0.1:\(trainerPort)")!

    var onStateChange: ((BackendState) -> Void)?
    var onLogAppend: ((String) -> Void)?
    var onDataMigrationProgress: ((DataMigrationProgress) -> Void)?

    private let usesBundledSource: Bool
    private let dataRootComesFromEnvironment: Bool
    private let dataMigrationLock = NSLock()
    private var dataMigrationActive = false
    private var process: Process?
    private var logHandle: FileHandle?
    private var outputPipe: Pipe?
    private var selectedPythonPath: String?
    private let gracefulStopTimeout: TimeInterval = 35
    private let descendantExitGrace: TimeInterval = 3

    private(set) var state: BackendState = .stopped {
        didSet {
            DispatchQueue.main.async { [state, onStateChange] in
                onStateChange?(state)
            }
        }
    }

    init() {
        let home = FileManager.default.homeDirectoryForCurrentUser
        supportRoot = home.appendingPathComponent(".taterwakewordtrainer", isDirectory: true)
        appRoot = supportRoot.appendingPathComponent("app", isDirectory: true)
        defaultDataRoot = appRoot.appendingPathComponent("current", isDirectory: true)
        venvDir = supportRoot.appendingPathComponent("recorder-venv", isDirectory: true)
        pythonRoot = supportRoot.appendingPathComponent("python", isDirectory: true)
        managedPythonDir = pythonRoot.appendingPathComponent("cpython-3.11", isDirectory: true)
        logsDir = supportRoot.appendingPathComponent("logs", isDirectory: true)

        let environment = ProcessInfo.processInfo.environment
        if let raw = environment["WAKEWORD_TRAINER_DATA_DIR"]?.trimmingCharacters(in: .whitespacesAndNewlines),
           !raw.isEmpty {
            dataRoot = URL(fileURLWithPath: NSString(string: raw).expandingTildeInPath, isDirectory: true)
            dataRootComesFromEnvironment = true
        } else if let saved = UserDefaults.standard.string(forKey: trainerDataDirectoryDefaultsKey)?.trimmingCharacters(in: .whitespacesAndNewlines),
                  !saved.isEmpty {
            dataRoot = URL(fileURLWithPath: NSString(string: saved).expandingTildeInPath, isDirectory: true)
            dataRootComesFromEnvironment = false
        } else {
            dataRoot = defaultDataRoot
            dataRootComesFromEnvironment = false
        }
        if let raw = environment["WAKEWORD_TRAINER_SOURCE_DIR"]?.trimmingCharacters(in: .whitespacesAndNewlines),
           !raw.isEmpty {
            sourceRoot = URL(fileURLWithPath: NSString(string: raw).expandingTildeInPath, isDirectory: true)
            usesBundledSource = false
        } else {
            sourceRoot = defaultDataRoot
            usesBundledSource = true
        }
    }

    var canChangeDataRoot: Bool {
        !dataRootComesFromEnvironment
    }

    func normalizedDataDestination(selectedFolder: URL) -> URL {
        let selected = selectedFolder.resolvingSymlinksInPath().standardizedFileURL
        if selected.lastPathComponent.caseInsensitiveCompare(trainerDataFolderName) == .orderedSame {
            return selected
        }
        return selected.appendingPathComponent(trainerDataFolderName, isDirectory: true)
    }

    func moveData(to requestedDestination: URL, completion: @escaping (Result<URL, Error>) -> Void) {
        guard canChangeDataRoot else {
            completion(.failure(LauncherError(
                "The data folder is controlled by WAKEWORD_TRAINER_DATA_DIR for this launch."
            )))
            return
        }

        let destination = requestedDestination.resolvingSymlinksInPath().standardizedFileURL
        let current = dataRoot.resolvingSymlinksInPath().standardizedFileURL
        if destination == current {
            completion(.success(current))
            return
        }
        guard beginDataMigration() else {
            completion(.failure(LauncherError("A trainer data move is already in progress.")))
            return
        }
        state = .movingData

        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            guard let self else { return }
            self.stop(waitForExit: true)
            self.state = .movingData
            do {
                try self.migrateData(from: current, to: destination)
                self.dataRoot = destination
                UserDefaults.standard.set(destination.path, forKey: trainerDataDirectoryDefaultsKey)
                UserDefaults.standard.synchronize()
                self.appendLauncherLog("Trainer data moved to \(destination.path).\n")
                self.finishDataMigration()
                DispatchQueue.main.async {
                    completion(.success(destination))
                }
                self.start()
            } catch {
                self.appendLauncherLog("Trainer data move failed: \(error.localizedDescription)\n")
                self.finishDataMigration()
                DispatchQueue.main.async {
                    completion(.failure(error))
                }
                self.start()
            }
        }
    }

    private func beginDataMigration() -> Bool {
        dataMigrationLock.lock()
        defer { dataMigrationLock.unlock() }
        guard !dataMigrationActive else { return false }
        dataMigrationActive = true
        return true
    }

    private func finishDataMigration() {
        dataMigrationLock.lock()
        dataMigrationActive = false
        dataMigrationLock.unlock()
    }

    private func isDataMigrationActive() -> Bool {
        dataMigrationLock.lock()
        defer { dataMigrationLock.unlock() }
        return dataMigrationActive
    }

    func start() {
        if isManagedProcessRunning() {
            appendLauncherLog("Start requested; backend process is already running.\n")
            state = .running
            return
        }

        appendLauncherLog("Start requested.\n")
        state = .bootstrapping
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            guard let self else { return }
            do {
                self.appendLauncherLog("Ensuring private folders.\n")
                try self.ensurePrivateFolders()
                self.appendLauncherLog("Checking for an existing trainer backend.\n")
                try self.stopExistingManagedBackend()
                self.appendLauncherLog("Preparing bundled trainer source.\n")
                try self.prepareSource()
                self.appendLauncherLog("Ensuring Python runtime.\n")
                try self.ensurePythonRuntime()
                self.appendLauncherLog("Launching trainer backend.\n")
                try self.launchBackend()
            } catch {
                self.appendLauncherLog("Start failed: \(error.localizedDescription)\n")
                self.state = .failed(error.localizedDescription)
            }
        }
    }

    func restart() {
        appendLauncherLog("Restart requested.\n")
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            guard let self else { return }
            self.stop(waitForExit: true)
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) {
                self.start()
            }
        }
    }

    func stop(waitForExit: Bool = false) {
        if !waitForExit {
            DispatchQueue.global(qos: .utility).async { [weak self] in
                self?.stop(waitForExit: true)
            }
            return
        }

        if let process, process.isRunning {
            let pid = process.processIdentifier
            let descendants = descendantProcessIDs(of: pid)
            appendLauncherLog("Stop requested for managed backend pid \(pid).\n")
            if Darwin.kill(pid, SIGTERM) != 0 {
                appendLauncherLog(
                    "Failed to send SIGTERM to managed backend pid \(pid): errno \(errno).\n"
                )
            }
            waitForManagedProcessExit(
                process,
                descendants: descendants,
                timeout: gracefulStopTimeout
            )
            closeLogHandle()
            self.process = nil
            state = isDataMigrationActive() ? .movingData : .stopped
            return
        }

        let listenerPIDs = (try? trainerListenerPIDs()) ?? []
        let backendPIDs = (try? trainerBackendPIDs()) ?? []
        let discoveredPIDs = Array(Set(listenerPIDs + backendPIDs))
            .filter { isWakeWordTrainerBackend(pid: $0) }
            .sorted()
        for pid in discoveredPIDs {
            appendLauncherLog("Stop requested for discovered backend pid \(pid).\n")
            terminateBackendProcessNow(pid: pid)
        }

        detachOutputPipe()
        if let process, !process.isRunning {
            process.waitUntilExit()
        }
        closeLogHandle()
        self.process = nil
        state = isDataMigrationActive() ? .movingData : .stopped
    }

    private func waitForManagedProcessExit(
        _ process: Process,
        descendants: [pid_t],
        timeout: TimeInterval
    ) {
        let deadline = Date().addingTimeInterval(timeout)
        while process.isRunning && Date() < deadline {
            Thread.sleep(forTimeInterval: 0.1)
        }
        if process.isRunning {
            appendLauncherLog("Managed backend pid \(process.processIdentifier) did not exit; sending SIGKILL.\n")
            Darwin.kill(process.processIdentifier, SIGKILL)
        }
        detachOutputPipe()
        process.waitUntilExit()
        terminateCapturedDescendants(descendants, naturalExitGrace: descendantExitGrace)
    }

    private func terminateBackendProcessNow(pid: pid_t) {
        let descendants = descendantProcessIDs(of: pid)
        if processExists(pid: pid) {
            Darwin.kill(pid, SIGTERM)
        }
        if !waitForProcessExit(pid, timeout: gracefulStopTimeout) {
            appendLauncherLog("Discovered backend pid \(pid) did not exit; sending SIGKILL.\n")
            Darwin.kill(pid, SIGKILL)
            _ = waitForProcessExit(pid, timeout: 2)
        }
        terminateCapturedDescendants(descendants, naturalExitGrace: descendantExitGrace)
    }

    private func terminateCapturedDescendants(
        _ pids: [pid_t],
        naturalExitGrace: TimeInterval = 0
    ) {
        var remaining = pids.filter { processExists(pid: $0) }
        if !remaining.isEmpty && naturalExitGrace > 0 {
            let deadline = Date().addingTimeInterval(naturalExitGrace)
            while !remaining.isEmpty && Date() < deadline {
                Thread.sleep(forTimeInterval: 0.1)
                remaining = remaining.filter { processExists(pid: $0) }
            }
        }
        guard !remaining.isEmpty else { return }
        appendLauncherLog(
            "Cleaning up \(remaining.count) trainer descendant process(es): "
                + remaining.map(String.init).joined(separator: ", ")
                + ".\n"
        )
        for pid in remaining {
            Darwin.kill(pid, SIGTERM)
        }
        let termDeadline = Date().addingTimeInterval(3)
        while remaining.contains(where: { processExists(pid: $0) }) && Date() < termDeadline {
            Thread.sleep(forTimeInterval: 0.1)
        }
        let stubborn = remaining.filter { processExists(pid: $0) }
        for pid in stubborn {
            Darwin.kill(pid, SIGKILL)
        }
        if !stubborn.isEmpty {
            appendLauncherLog(
                "Forced \(stubborn.count) trainer descendant process(es) to exit: "
                    + stubborn.map(String.init).joined(separator: ", ")
                    + ".\n"
            )
        }
    }

    private func waitForProcessExit(_ pid: pid_t, timeout: TimeInterval) -> Bool {
        let deadline = Date().addingTimeInterval(timeout)
        while processExists(pid: pid) && Date() < deadline {
            Thread.sleep(forTimeInterval: 0.1)
        }
        return !processExists(pid: pid)
    }

    private func descendantProcessIDs(of rootPID: pid_t) -> [pid_t] {
        guard
            let result = try? capturedProcessOutput(
                executable: "/bin/ps",
                arguments: ["-axo", "pid=,ppid="]
            ),
            result.status == 0
        else {
            return []
        }

        var childrenByParent: [pid_t: [pid_t]] = [:]
        for line in result.output.split(whereSeparator: \.isNewline) {
            let parts = line.split(whereSeparator: \.isWhitespace)
            guard
                parts.count >= 2,
                let pid = pid_t(parts[0]),
                let parent = pid_t(parts[1]),
                pid != getpid()
            else {
                continue
            }
            childrenByParent[parent, default: []].append(pid)
        }

        var descendants: [pid_t] = []
        var stack = childrenByParent[rootPID] ?? []
        while let pid = stack.popLast() {
            descendants.append(pid)
            stack.append(contentsOf: childrenByParent[pid] ?? [])
        }
        return descendants
    }

    func openLogsFolder() {
        NSWorkspace.shared.activateFileViewerSelecting([logsDir])
    }

    func recoverIfBackendMissing() {
        DispatchQueue.global(qos: .utility).async { [weak self] in
            guard let self else { return }
            if self.isManagedProcessRunning(), self.isWebReady() {
                if self.state != .running {
                    self.appendLauncherLog("Recovery found web UI ready; marking running.\n")
                    self.state = .running
                }
                return
            }
            if self.isWebReady() {
                // A backend not owned by this app instance is handled by the
                // normal startup path, which validates its PID and working
                // directory before replacing it.
                return
            }
            guard self.process == nil else {
                return
            }
            switch self.state {
            case .starting:
                guard FileManager.default.fileExists(atPath: self.sourceRoot.appendingPathComponent("run.sh").path) else {
                    return
                }
                self.appendLauncherLog("Recovery detected source with no backend; launching backend.\n")
                do {
                    try self.launchBackend()
                } catch {
                    self.appendLauncherLog("Recovery launch failed: \(error.localizedDescription)\n")
                    self.state = .failed(error.localizedDescription)
                }
            case .stopped, .bootstrapping, .running, .movingData, .failed:
                return
            }
        }
    }

    func recentLogText(maxBytes: Int = 180_000) -> String {
        let urls = [
            logsDir.appendingPathComponent("launcher.log"),
            logsDir.appendingPathComponent("trainer.log")
        ]
        var chunks: [String] = []
        for url in urls where FileManager.default.fileExists(atPath: url.path) {
            if let text = tailText(from: url, maxBytes: maxBytes / max(1, urls.count)), !text.isEmpty {
                chunks.append("== \(url.lastPathComponent) ==\n\(text)")
            }
        }
        return chunks.joined(separator: "\n\n")
    }

    private func tailText(from url: URL, maxBytes: Int) -> String? {
        guard
            let handle = try? FileHandle(forReadingFrom: url),
            let size = try? handle.seekToEnd()
        else {
            return nil
        }
        let readSize = UInt64(max(1, maxBytes))
        let start = size > readSize ? size - readSize : 0
        do {
            try handle.seek(toOffset: start)
            let data = try handle.readToEnd() ?? Data()
            try handle.close()
            return String(decoding: data, as: UTF8.self)
        } catch {
            try? handle.close()
            return nil
        }
    }

    private func ensurePrivateFolders() throws {
        if dataRoot.standardizedFileURL != defaultDataRoot.standardizedFileURL {
            let parent = dataRoot.deletingLastPathComponent()
            var isDirectory: ObjCBool = false
            guard FileManager.default.fileExists(atPath: parent.path, isDirectory: &isDirectory), isDirectory.boolValue else {
                throw LauncherError(
                    "The selected trainer data drive is not available: \(parent.path). Reconnect it and start again."
                )
            }
        }

        let folders = [
            supportRoot,
            appRoot,
            dataRoot,
            sourceRoot,
            venvDir,
            pythonRoot,
            managedPythonDir,
            logsDir
        ]

        for folder in folders {
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        }
    }

    private func migrateData(from source: URL, to destination: URL) throws {
        let fileManager = FileManager.default
        try validateMigrationPaths(source: source, destination: destination)

        let destinationExisted = fileManager.fileExists(atPath: destination.path)
        var preexistingDestinationPaths: Set<String> = []
        if destinationExisted {
            let existing = try fileManager.contentsOfDirectory(
                at: destination,
                includingPropertiesForKeys: nil,
                options: []
            )
            preexistingDestinationPaths = Set(existing.map { $0.standardizedFileURL.path })
            guard existing.allSatisfy({ $0.lastPathComponent == ".DS_Store" }) else {
                throw LauncherError(
                    "\(destination.path) already contains files. Choose another folder so existing data is never overwritten."
                )
            }
        } else {
            try fileManager.createDirectory(at: destination, withIntermediateDirectories: true)
        }

        do {
            try verifyDestinationCapabilities(destination)
            reportMigrationProgress(0.01, "Scanning the current trainer data…")
            let sourceItems = try migrationSourceItems(at: source)
            let entries = try migrationEntries(
                sourceItems: sourceItems,
                destinationRoot: destination
            )
            let totalBytes = entries.reduce(Int64(0)) { $0 + $1.byteCount }
            try verifyAvailableSpace(at: destination, requiredBytes: totalBytes)

            reportMigrationProgress(0.02, "Preparing \(entries.count) item\(entries.count == 1 ? "" : "s")…")
            var copiedBytes: Int64 = 0
            var copiedFiles = 0
            let fileCount = entries.filter { !$0.isDirectory }.count

            for entry in entries {
                if entry.isDirectory {
                    try fileManager.createDirectory(at: entry.destination, withIntermediateDirectories: true)
                    continue
                }

                try fileManager.createDirectory(
                    at: entry.destination.deletingLastPathComponent(),
                    withIntermediateDirectories: true
                )
                let topLevel = entry.relativePath.split(separator: "/").first.map(String.init) ?? entry.relativePath
                if entry.isSymbolicLink {
                    try fileManager.copyItem(at: entry.source, to: entry.destination)
                    copiedBytes += entry.byteCount
                } else {
                    try copyRegularFile(from: entry.source, to: entry.destination) { bytesWritten in
                        copiedBytes += bytesWritten
                        let byteFraction = totalBytes > 0 ? Double(copiedBytes) / Double(totalBytes) : 1
                        let fileFraction = fileCount > 0 ? Double(copiedFiles) / Double(fileCount) : 1
                        let fraction = 0.03 + (0.82 * max(byteFraction, fileFraction * 0.08))
                        reportMigrationProgress(fraction, "Copying \(topLevel)…")
                    }
                }
                copiedFiles += 1
                let byteFraction = totalBytes > 0 ? Double(copiedBytes) / Double(totalBytes) : 1
                let fileFraction = fileCount > 0 ? Double(copiedFiles) / Double(fileCount) : 1
                let fraction = 0.03 + (0.82 * max(byteFraction, fileFraction * 0.08))
                reportMigrationProgress(fraction, "Copying \(topLevel)…")
            }

            reportMigrationProgress(0.88, "Verifying the copied data…")
            try verifyMigrationEntries(entries)
            try rewriteMovedVirtualEnvironmentReferences(
                entries: entries,
                oldRoot: source.path,
                newRoot: destination.path
            )

            // Switch the saved location before removing the old copy. If the app
            // exits earlier than this point, the complete original remains active.
            reportMigrationProgress(0.94, "Switching to the new data folder…")
            UserDefaults.standard.set(destination.path, forKey: trainerDataDirectoryDefaultsKey)
            UserDefaults.standard.synchronize()

            for item in sourceItems {
                do {
                    try fileManager.removeItem(at: item)
                } catch {
                    appendLauncherLog(
                        "Copied data successfully but could not remove old item \(item.path): \(error.localizedDescription)\n"
                    )
                }
            }
            reportMigrationProgress(1, "Data move complete. Restarting the trainer…")
        } catch {
            if !destinationExisted {
                try? fileManager.removeItem(at: destination)
            } else if let children = try? fileManager.contentsOfDirectory(
                at: destination,
                includingPropertiesForKeys: nil
            ) {
                for child in children where !preexistingDestinationPaths.contains(child.standardizedFileURL.path) {
                    try? fileManager.removeItem(at: child)
                }
            }
            throw error
        }
    }

    private func validateMigrationPaths(source: URL, destination: URL) throws {
        let sourcePath = source.resolvingSymlinksInPath().standardizedFileURL.path
        let destinationPath = destination.resolvingSymlinksInPath().standardizedFileURL.path
        guard destinationPath != "/", destinationPath != FileManager.default.homeDirectoryForCurrentUser.path else {
            throw LauncherError("Choose a dedicated folder or drive for trainer data.")
        }
        guard !destinationPath.hasPrefix(sourcePath + "/"), !sourcePath.hasPrefix(destinationPath + "/") else {
            throw LauncherError("The new data folder cannot be inside the current data folder, or contain it.")
        }
        guard destination.standardizedFileURL != sourceRoot.standardizedFileURL else {
            throw LauncherError("The trainer application folder cannot also be used as the new data folder.")
        }
    }

    private func verifyDestinationCapabilities(_ destination: URL) throws {
        let fileManager = FileManager.default
        let probe = destination.appendingPathComponent(".wakeword-trainer-write-test-\(UUID().uuidString)")
        let link = destination.appendingPathComponent(".wakeword-trainer-link-test-\(UUID().uuidString)")
        defer {
            try? fileManager.removeItem(at: link)
            try? fileManager.removeItem(at: probe)
        }
        do {
            try Data("WakeWord Trainer".utf8).write(to: probe, options: .atomic)
            try fileManager.setAttributes([.posixPermissions: 0o700], ofItemAtPath: probe.path)
            try fileManager.createSymbolicLink(at: link, withDestinationURL: probe)
        } catch {
            throw LauncherError(
                "The selected drive must be writable and support macOS file permissions and symbolic links. APFS is recommended."
            )
        }
    }

    private func verifyAvailableSpace(at destination: URL, requiredBytes: Int64) throws {
        guard requiredBytes > 0 else { return }
        var freshDestination = URL(fileURLWithPath: destination.path, isDirectory: true)
        freshDestination.removeAllCachedResourceValues()
        let values = try? freshDestination.resourceValues(forKeys: [
            .volumeAvailableCapacityForImportantUsageKey, .volumeAvailableCapacityKey
        ])
        let attributes = try? FileManager.default.attributesOfFileSystem(forPath: freshDestination.path)
        let importantUsage = values?.volumeAvailableCapacityForImportantUsage
        let volumeAvailable = values?.volumeAvailableCapacity.map { Int64($0) }
        let filesystemFree = (attributes?[.systemFreeSize] as? NSNumber)?.int64Value
        let available = DataMigrationSpace.availableBytes(
            importantUsage: importantUsage,
            volumeAvailable: volumeAvailable,
            filesystemFree: filesystemFree
        )
        let reserve = max(Int64(512 * 1024 * 1024), requiredBytes / 20)
        let needed = requiredBytes + reserve
        appendLauncherLog(
            "Trainer data space check: destination=\(destination.path); data=\(requiredBytes); reserve=\(reserve); " +
            "importantUsage=\(importantUsage.map(String.init) ?? "unknown"); " +
            "volumeAvailable=\(volumeAvailable.map(String.init) ?? "unknown"); " +
            "filesystemFree=\(filesystemFree.map(String.init) ?? "unknown"); " +
            "available=\(available.map(String.init) ?? "unknown").\n"
        )
        // An unavailable estimate must not prevent a safe copy. Copy failures
        // still leave the original data and saved location intact.
        guard let available else { return }
        guard available >= needed else {
            throw LauncherError(
                "The selected drive does not have enough free space.\n\n" +
                "Destination: \(destination.path)\n" +
                "Available: \(formattedBytes(available))\n" +
                "Needed: \(formattedBytes(needed)) (including \(formattedBytes(reserve)) of safety margin).\n\n" +
                "Free at least \(formattedBytes(needed - available)) more, or choose another drive."
            )
        }
    }

    private func migrationSourceItems(at source: URL) throws -> [URL] {
        let fileManager = FileManager.default
        guard fileManager.fileExists(atPath: source.path) else { return [] }
        let allItems = try fileManager.contentsOfDirectory(
            at: source,
            includingPropertiesForKeys: [.isDirectoryKey, .isSymbolicLinkKey],
            options: []
        )

        guard source.standardizedFileURL == sourceRoot.standardizedFileURL, usesBundledSource else {
            return allItems.filter { $0.lastPathComponent != ".DS_Store" }
        }

        var applicationNames: Set<String> = []
        if let bundledSource = Bundle.main.resourceURL?.appendingPathComponent("TrainerSource", isDirectory: true),
           let bundledItems = try? fileManager.contentsOfDirectory(
               at: bundledSource,
               includingPropertiesForKeys: nil,
               options: []
           ) {
            applicationNames = Set(bundledItems.map(\.lastPathComponent))
        }

        let knownDataNames: Set<String> = [
            "community-training", ".cache", ".venv", ".wake_word_samples.build",
            "audioset", "audioset_16k", "auto_train_config.json", "auto_train_models",
            "auto_train_state.json", "boundary_negative_features", "boundary_negative_samples",
            "boundary_training_parameters.yaml", "captured_audio", "mined_hard_negatives", "mined_hard_negatives.building", "child-voices", "chime", "chime_16k",
            "chime_corrupted_files.log", "fma", "fma_16k", "fma_corrupted_files.log",
            "generated_augmented_features", "generated_negative_features", "generated_negative_samples",
            "generated_samples", "micro-wake-word", "mit_rirs", "nanowakeword",
            "negative_datasets", "negative_samples", "openwakeword", "output",
            "personal_augmented_features", "personal_samples", "piper-sample-generator",
            "recorder_training.log", "reviewed_negative_features", "shared_feature_banks",
            "tools", "trained_models", "trained_wake_words", "training_parameters.yaml",
            "trim_history", "tts-envs", "voice-bank", "wake_word_library", "wham", "wham_16k",
            "wham_corrupted_files.log"
        ]

        return allItems.filter { item in
            let name = item.lastPathComponent
            if name == ".DS_Store" { return false }
            if knownDataNames.contains(name) { return true }
            if !applicationNames.isEmpty && !applicationNames.contains(name) { return true }
            // Legacy root-level packaged models were written as matching JSON/TFLite pairs.
            if ["json", "tflite"].contains(item.pathExtension.lowercased()) {
                let siblingExtension = item.pathExtension.lowercased() == "json" ? "tflite" : "json"
                return fileManager.fileExists(atPath: item.deletingPathExtension().appendingPathExtension(siblingExtension).path)
            }
            return false
        }
    }

    private func migrationEntries(
        sourceItems: [URL],
        destinationRoot: URL
    ) throws -> [DataMigrationEntry] {
        var entries: [DataMigrationEntry] = []
        for item in sourceItems {
            try appendMigrationEntries(
                source: item,
                relativePath: item.lastPathComponent,
                destinationRoot: destinationRoot,
                entries: &entries
            )
        }
        return entries.sorted { lhs, rhs in
            if lhs.isDirectory != rhs.isDirectory { return lhs.isDirectory }
            return lhs.relativePath.localizedStandardCompare(rhs.relativePath) == .orderedAscending
        }
    }

    private func appendMigrationEntries(
        source: URL,
        relativePath: String,
        destinationRoot: URL,
        entries: inout [DataMigrationEntry]
    ) throws {
        let fileManager = FileManager.default
        let attributes = try fileManager.attributesOfItem(atPath: source.path)
        let fileType = attributes[.type] as? FileAttributeType
        let isSymbolicLink = fileType == .typeSymbolicLink
        let isDirectory = fileType == .typeDirectory && !isSymbolicLink
        let byteCount = isDirectory ? 0 : (attributes[.size] as? NSNumber)?.int64Value ?? 0
        entries.append(DataMigrationEntry(
            source: source,
            destination: destinationRoot.appendingPathComponent(relativePath, isDirectory: isDirectory),
            relativePath: relativePath,
            isDirectory: isDirectory,
            isSymbolicLink: isSymbolicLink,
            byteCount: byteCount
        ))
        guard isDirectory else { return }
        for child in try fileManager.contentsOfDirectory(
            at: source,
            includingPropertiesForKeys: nil,
            options: []
        ) {
            try appendMigrationEntries(
                source: child,
                relativePath: relativePath + "/" + child.lastPathComponent,
                destinationRoot: destinationRoot,
                entries: &entries
            )
        }
    }

    private func verifyMigrationEntries(_ entries: [DataMigrationEntry]) throws {
        let fileManager = FileManager.default
        for entry in entries {
            let attributes = try fileManager.attributesOfItem(atPath: entry.destination.path)
            let type = attributes[.type] as? FileAttributeType
            if entry.isDirectory {
                guard type == .typeDirectory else {
                    throw LauncherError("A copied data folder could not be verified: \(entry.relativePath)")
                }
            } else if entry.isSymbolicLink {
                guard type == .typeSymbolicLink else {
                    throw LauncherError("A copied data link could not be verified: \(entry.relativePath)")
                }
            } else {
                let copiedSize = (attributes[.size] as? NSNumber)?.int64Value ?? -1
                guard copiedSize == entry.byteCount else {
                    throw LauncherError("A copied data file could not be verified: \(entry.relativePath)")
                }
            }
        }
    }

    private func copyRegularFile(
        from source: URL,
        to destination: URL,
        onProgress: (Int64) -> Void
    ) throws {
        let fileManager = FileManager.default
        let attributes = try fileManager.attributesOfItem(atPath: source.path)
        let originalPermissions = (attributes[.posixPermissions] as? NSNumber)?.intValue
        // Some caches, especially Git pack files, are intentionally read-only.
        // Keep the destination writable until its contents have been copied, then
        // restore the source permissions below.
        let writablePermissions = (originalPermissions ?? 0o600) | 0o200
        let creationAttributes: [FileAttributeKey: Any] = [
            .posixPermissions: writablePermissions
        ]
        guard fileManager.createFile(
            atPath: destination.path,
            contents: nil,
            attributes: creationAttributes
        ) else {
            throw LauncherError("Could not create copied data file: \(destination.lastPathComponent)")
        }

        let inputDescriptor = Darwin.open(source.path, O_RDONLY)
        guard inputDescriptor >= 0 else {
            let errorCode = errno
            throw LauncherError(
                "Could not read \(source.lastPathComponent): \(String(cString: strerror(errorCode)))"
            )
        }
        defer { _ = Darwin.close(inputDescriptor) }

        let outputDescriptor = Darwin.open(destination.path, O_WRONLY | O_TRUNC)
        guard outputDescriptor >= 0 else {
            let errorCode = errno
            throw LauncherError(
                "Could not write \(destination.lastPathComponent): \(String(cString: strerror(errorCode)))"
            )
        }
        defer { _ = Darwin.close(outputDescriptor) }

        // A fixed native buffer keeps memory usage flat even when the trainer data
        // folder contains hundreds of gigabytes. Foundation Data chunks can remain
        // in a long-lived background thread's autorelease pool until copying ends.
        let bufferSize = 8 * 1024 * 1024
        let buffer = UnsafeMutableRawPointer.allocate(
            byteCount: bufferSize,
            alignment: MemoryLayout<UInt8>.alignment
        )
        defer { buffer.deallocate() }

        while true {
            var bytesRead: Int
            repeat {
                bytesRead = Darwin.read(inputDescriptor, buffer, bufferSize)
            } while bytesRead < 0 && errno == EINTR

            if bytesRead == 0 { break }
            guard bytesRead > 0 else {
                let errorCode = errno
                throw LauncherError(
                    "Could not read \(source.lastPathComponent): \(String(cString: strerror(errorCode)))"
                )
            }

            var bytesWritten = 0
            while bytesWritten < bytesRead {
                let result = Darwin.write(
                    outputDescriptor,
                    buffer.advanced(by: bytesWritten),
                    bytesRead - bytesWritten
                )
                if result < 0 && errno == EINTR { continue }
                guard result > 0 else {
                    let errorCode = errno
                    throw LauncherError(
                        "Could not write \(destination.lastPathComponent): \(String(cString: strerror(errorCode)))"
                    )
                }
                bytesWritten += result
            }
            onProgress(Int64(bytesRead))
        }

        var syncResult: Int32
        repeat {
            syncResult = Darwin.fsync(outputDescriptor)
        } while syncResult != 0 && errno == EINTR
        guard syncResult == 0 else {
            let errorCode = errno
            throw LauncherError(
                "Could not finish writing \(destination.lastPathComponent): \(String(cString: strerror(errorCode)))"
            )
        }

        if let originalPermissions {
            try fileManager.setAttributes(
                [.posixPermissions: originalPermissions],
                ofItemAtPath: destination.path
            )
        }
        var dates: [FileAttributeKey: Any] = [:]
        if let modified = attributes[.modificationDate] { dates[.modificationDate] = modified }
        if let created = attributes[.creationDate] { dates[.creationDate] = created }
        try? fileManager.setAttributes(dates, ofItemAtPath: destination.path)
    }

    private func rewriteMovedVirtualEnvironmentReferences(
        entries: [DataMigrationEntry],
        oldRoot: String,
        newRoot: String
    ) throws {
        guard oldRoot != newRoot else { return }
        let fileManager = FileManager.default
        let oldBytes = Data(oldRoot.utf8)
        for entry in entries where entry.relativePath == ".venv" || entry.relativePath.hasPrefix(".venv/") {
            if entry.isSymbolicLink {
                let target = try fileManager.destinationOfSymbolicLink(atPath: entry.destination.path)
                guard target.contains(oldRoot) else { continue }
                try fileManager.removeItem(at: entry.destination)
                try fileManager.createSymbolicLink(
                    atPath: entry.destination.path,
                    withDestinationPath: target.replacingOccurrences(of: oldRoot, with: newRoot)
                )
                continue
            }
            guard !entry.isDirectory, entry.byteCount <= 2 * 1024 * 1024 else { continue }
            let data = try Data(contentsOf: entry.destination)
            guard data.range(of: oldBytes) != nil, !data.contains(0) else { continue }
            guard var text = String(data: data, encoding: .utf8) else { continue }
            let attributes = try fileManager.attributesOfItem(atPath: entry.destination.path)
            text = text.replacingOccurrences(of: oldRoot, with: newRoot)
            try text.write(to: entry.destination, atomically: true, encoding: .utf8)
            if let permissions = attributes[.posixPermissions] {
                try fileManager.setAttributes(
                    [.posixPermissions: permissions],
                    ofItemAtPath: entry.destination.path
                )
            }
            var dates: [FileAttributeKey: Any] = [:]
            if let modified = attributes[.modificationDate] { dates[.modificationDate] = modified }
            if let created = attributes[.creationDate] { dates[.creationDate] = created }
            try? fileManager.setAttributes(dates, ofItemAtPath: entry.destination.path)
        }
    }

    private func reportMigrationProgress(_ fraction: Double, _ detail: String) {
        let progress = DataMigrationProgress(
            fraction: min(1, max(0, fraction)),
            detail: detail
        )
        DispatchQueue.main.async { [weak self] in
            self?.onDataMigrationProgress?(progress)
        }
    }

    private func formattedBytes(_ bytes: Int64) -> String {
        let formatter = ByteCountFormatter()
        formatter.countStyle = .file
        return formatter.string(fromByteCount: bytes)
    }

    private func prepareSource() throws {
        guard usesBundledSource else {
            appendLog("Using external trainer source: \(sourceRoot.path)\n")
            return
        }

        guard let bundledSource = Bundle.main.resourceURL?.appendingPathComponent("TrainerSource", isDirectory: true),
              FileManager.default.fileExists(atPath: bundledSource.appendingPathComponent("run.sh").path)
        else {
            throw LauncherError("Bundled trainer source is missing from the app resources.")
        }

        try FileManager.default.createDirectory(at: sourceRoot, withIntermediateDirectories: true)
        try runCheckedProcess(
            executable: "/usr/bin/rsync",
            arguments: sourceSyncArguments(from: bundledSource, to: sourceRoot),
            currentDirectory: nil
        )
        try? FileManager.default.setAttributes(
            [.posixPermissions: 0o755],
            ofItemAtPath: sourceRoot.appendingPathComponent("run.sh").path
        )
        try? FileManager.default.setAttributes(
            [.posixPermissions: 0o755],
            ofItemAtPath: sourceRoot.appendingPathComponent("train_microwakeword_macos.sh").path
        )
        appendLog("Trainer source ready at \(sourceRoot.path)\n")
    }

    private func sourceSyncArguments(from source: URL, to destination: URL) -> [String] {
        var arguments = ["-a", "--delete"]
        let excludes = [
            ".DS_Store",
            ".git/",
            ".github/",
            ".agents/",
            ".codex/",
            ".cache/",
            "community-training/",
            ".env",
            ".env.*",
            ".netrc",
            "token",
            "stored_tokens",
            ".recorder-venv/",
            ".venv/",
            ".wake_word_samples.build/",
            "__pycache__/",
            "*.pyc",
            "macos/",
            "personal_samples/",
            "negative_samples/",
            "captured_audio/",
            "trim_history/",
            "auto_train_config.json",
            "auto_train_state.json",
            "auto_train_models/",
            "recorder_training.log",
            "training_parameters.yaml",
            "boundary_training_parameters.yaml",
            "fma_corrupted_files.log",
            "trained_wake_words/",
            "trained_models/",
            "wake_word_library/",
            "output/",
            "openwakeword/",
            "tools/openwakeword-trainer/",
            "nanowakeword/",
            "tools/nanowakeword-trainer/",
            "generated_samples/",
            "generated_negative_samples/",
            "generated_negative_features/",
            "boundary_negative_samples/",
            "boundary_negative_features/",
            "generated_augmented_features/",
            "personal_augmented_features/",
            "reviewed_negative_features/",
            "micro-wake-word/",
            "piper-sample-generator/",
            "tts-envs/",
            "voice-bank/",
            "child-voices/",
            "mined_hard_negatives/",
            "mined_hard_negatives.building/",
            "mit_rirs/",
            "negative_datasets/",
            "shared_feature_banks/",
            "audioset/",
            "audioset_16k/",
            "fma/",
            "fma_16k/",
            "wham/",
            "wham_16k/",
            "chime/",
            "chime_16k/"
        ]
        for value in excludes {
            arguments.append("--exclude=\(value)")
        }
        arguments.append(source.path + "/")
        arguments.append(destination.path + "/")
        return arguments
    }

    private func ensurePythonRuntime() throws {
        let managedPython = managedPythonDir.appendingPathComponent("bin/python3.11").path
        if isUsablePython(managedPython) {
            selectedPythonPath = managedPython
            appendLog("Using managed Python: \(managedPython)\n")
            return
        }

        for candidate in systemPythonCandidates() {
            if isUsablePython(candidate) {
                selectedPythonPath = candidate
                appendLog("Using local Python: \(candidate)\n")
                return
            }
        }

        try installManagedPython()
    }

    private func systemPythonCandidates() -> [String] {
        [
            "/opt/homebrew/opt/python@3.11/bin/python3.11",
            "/opt/homebrew/bin/python3.11",
            "/usr/local/opt/python@3.11/bin/python3.11",
            "/usr/local/bin/python3.11",
            "/Library/Frameworks/Python.framework/Versions/3.11/bin/python3.11"
        ]
    }

    private func isUsablePython(_ path: String) -> Bool {
        guard FileManager.default.isExecutableFile(atPath: path) else {
            return false
        }

        let process = Process()
        process.executableURL = URL(fileURLWithPath: path)
        process.arguments = ["-c", "import sys; raise SystemExit(0 if sys.version_info[:2] == (3, 11) else 1)"]
        process.standardOutput = Pipe()
        process.standardError = Pipe()
        do {
            try process.run()
            process.waitUntilExit()
            return process.terminationStatus == 0
        } catch {
            return false
        }
    }

    private func installManagedPython() throws {
        appendLog("No local Python 3.11 found. Installing managed Python under \(pythonRoot.path)\n")
        try FileManager.default.createDirectory(at: pythonRoot, withIntermediateDirectories: true)

        let assetURL = try findStandalonePythonAssetURL()
        appendLog("Downloading \(assetURL.absoluteString)\n")

        let archiveURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("wakeword-python-\(UUID().uuidString).tar.gz")
        let extractDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("wakeword-python-\(UUID().uuidString)", isDirectory: true)
        defer {
            try? FileManager.default.removeItem(at: archiveURL)
            try? FileManager.default.removeItem(at: extractDir)
        }

        try downloadFile(from: assetURL, to: archiveURL)
        try FileManager.default.createDirectory(at: extractDir, withIntermediateDirectories: true)
        try runCheckedProcess(
            executable: "/usr/bin/tar",
            arguments: ["-xzf", archiveURL.path, "-C", extractDir.path],
            currentDirectory: nil
        )

        let extractedRoot = try findExtractedPythonRoot(in: extractDir)
        if FileManager.default.fileExists(atPath: managedPythonDir.path) {
            try FileManager.default.removeItem(at: managedPythonDir)
        }
        try FileManager.default.moveItem(at: extractedRoot, to: managedPythonDir)

        let python = managedPythonDir.appendingPathComponent("bin/python3.11").path
        guard isUsablePython(python) else {
            throw LauncherError("Managed Python installed, but \(python) did not run as Python 3.11.")
        }
        selectedPythonPath = python
        appendLog("Managed Python ready: \(python)\n")
    }

    private func findStandalonePythonAssetURL() throws -> URL {
        let releasesURL = URL(string: "https://api.github.com/repos/astral-sh/python-build-standalone/releases?per_page=20")!
        var request = URLRequest(url: releasesURL)
        request.setValue("application/vnd.github+json", forHTTPHeaderField: "Accept")
        request.setValue(appExecutableName, forHTTPHeaderField: "User-Agent")
        request.timeoutInterval = 60

        let data = try loadData(from: request)
        guard let releases = try JSONSerialization.jsonObject(with: data) as? [[String: Any]] else {
            throw LauncherError("Could not read python-build-standalone releases.")
        }

        let targetArch = standalonePythonArch()
        for release in releases {
            guard let assets = release["assets"] as? [[String: Any]] else {
                continue
            }
            for asset in assets {
                guard
                    let name = asset["name"] as? String,
                    let rawURL = asset["browser_download_url"] as? String,
                    name.hasPrefix("cpython-3.11."),
                    name.contains("-\(targetArch)-apple-darwin-install_only.tar.gz"),
                    !name.contains("stripped"),
                    let url = URL(string: rawURL)
                else {
                    continue
                }
                return url
            }
        }

        throw LauncherError("Could not find a standalone Python 3.11 build for \(targetArch)-apple-darwin.")
    }

    private func standalonePythonArch() -> String {
        #if arch(arm64)
        return "aarch64"
        #else
        return "x86_64"
        #endif
    }

    private func findExtractedPythonRoot(in directory: URL) throws -> URL {
        guard let enumerator = FileManager.default.enumerator(
            at: directory,
            includingPropertiesForKeys: [.isRegularFileKey],
            options: [.skipsHiddenFiles]
        ) else {
            throw LauncherError("Could not inspect extracted Python archive.")
        }

        for case let url as URL in enumerator {
            if url.lastPathComponent == "python3.11",
               url.deletingLastPathComponent().lastPathComponent == "bin" {
                return url.deletingLastPathComponent().deletingLastPathComponent()
            }
        }
        throw LauncherError("Downloaded Python archive did not contain bin/python3.11.")
    }

    private func launchBackend() throws {
        state = .starting

        guard FileManager.default.fileExists(atPath: sourceRoot.appendingPathComponent("run.sh").path) else {
            throw LauncherError("Could not find run.sh in \(sourceRoot.path)")
        }

        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/bin/sh")
        process.arguments = ["run.sh"]
        process.currentDirectoryURL = sourceRoot
        process.environment = backendEnvironment()

        appendLog("Starting WakeWord Trainer on \(webURL.absoluteString)\n")
        appendLauncherLog("Opening backend log and starting run.sh.\n")

        let handle = try openLog(named: "trainer.log", append: true)
        logHandle = handle
        outputPipe = streamProcessOutput(process, to: handle)
        process.terminationHandler = { [weak self] proc in
            DispatchQueue.main.async {
                guard let self else { return }
                if let currentProcess = self.process, currentProcess !== proc {
                    return
                }
                if self.process == nil, self.state == .bootstrapping || self.state == .starting {
                    return
                }
                self.detachOutputPipe()
                self.closeLogHandle()
                self.process = nil
                if self.isDataMigrationActive() {
                    self.state = .movingData
                } else if proc.terminationStatus == 0 {
                    self.state = .stopped
                } else {
                    self.state = .failed("Trainer exited with status \(proc.terminationStatus)")
                }
            }
        }

        try process.run()
        self.process = process
        appendLauncherLog("Backend process started with pid \(process.processIdentifier).\n")

        if waitForWebReady(timeout: 90) {
            appendLauncherLog("Trainer web UI is ready.\n")
            state = .running
        } else if process.isRunning {
            appendLauncherLog("Trainer is still starting after readiness timeout.\n")
            state = .starting
        } else {
            throw LauncherError("Trainer exited before the web UI became ready.")
        }
    }

    private func backendEnvironment() -> [String: String] {
        var environment = ProcessInfo.processInfo.environment
        let pathPrefix = [
            "/opt/homebrew/opt/python@3.11/bin",
            "/opt/homebrew/bin",
            "/usr/local/opt/python@3.11/bin",
            "/usr/local/bin",
            "/usr/bin",
            "/bin"
        ]
        let existingPath = environment["PATH"] ?? ""

        environment["PATH"] = (pathPrefix + [existingPath]).filter { !$0.isEmpty }.joined(separator: ":")
        if let selectedPythonPath {
            environment["REC_PYTHON_BIN"] = selectedPythonPath
            environment["PYTHON_BIN"] = selectedPythonPath
        }
        environment["PYTHONUNBUFFERED"] = "1"
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        environment["REC_VENV_DIR"] = venvDir.path
        environment["REC_HOST"] = "0.0.0.0"
        environment["REC_PORT"] = "\(trainerPort)"
        environment["WAKEWORD_TRAINER_SUPPORT_DIR"] = supportRoot.path
        environment["WAKEWORD_TRAINER_DATA_DIR"] = dataRoot.path
        environment["WAKEWORD_TRAINER_TRAINING_LOCK_FILE"] = supportRoot
            .appendingPathComponent("training.lock")
            .path
        environment["TRAIN_SCRIPT"] = sourceRoot
            .appendingPathComponent("train_microwakeword_macos.sh")
            .path
        return environment
    }

    private func openLog(named name: String, append: Bool) throws -> FileHandle {
        try FileManager.default.createDirectory(at: logsDir, withIntermediateDirectories: true)
        let url = logsDir.appendingPathComponent(name)
        if !FileManager.default.fileExists(atPath: url.path) {
            FileManager.default.createFile(atPath: url.path, contents: nil)
        }
        let handle = try FileHandle(forWritingTo: url)
        if append {
            try handle.seekToEnd()
            let header = "\n\n=== \(Date()) ===\n".data(using: .utf8) ?? Data()
            try handle.write(contentsOf: header)
        } else {
            try handle.truncate(atOffset: 0)
        }
        return handle
    }

    private func streamProcessOutput(_ process: Process, to handle: FileHandle) -> Pipe {
        let pipe = Pipe()
        process.standardOutput = pipe
        process.standardError = pipe
        pipe.fileHandleForReading.readabilityHandler = { [weak self] reader in
            let data = reader.availableData
            guard !data.isEmpty else {
                reader.readabilityHandler = nil
                return
            }
            try? handle.write(contentsOf: data)
            if let text = String(data: data, encoding: .utf8) {
                self?.appendLog(text)
            } else {
                self?.appendLog(String(decoding: data, as: UTF8.self))
            }
        }
        return pipe
    }

    private func detachOutputPipe() {
        outputPipe?.fileHandleForReading.readabilityHandler = nil
        outputPipe = nil
    }

    private func appendLog(_ text: String) {
        guard !text.isEmpty else { return }
        DispatchQueue.main.async { [onLogAppend] in
            onLogAppend?(text)
        }
    }

    private func appendLauncherLog(_ text: String) {
        guard !text.isEmpty else { return }
        do {
            try FileManager.default.createDirectory(at: logsDir, withIntermediateDirectories: true)
            let url = logsDir.appendingPathComponent("launcher.log")
            if !FileManager.default.fileExists(atPath: url.path) {
                FileManager.default.createFile(atPath: url.path, contents: nil)
            }
            let handle = try FileHandle(forWritingTo: url)
            try handle.seekToEnd()
            let stamp = ISO8601DateFormatter().string(from: Date())
            let data = "[\(stamp)] \(text)".data(using: .utf8) ?? Data()
            try handle.write(contentsOf: data)
            try handle.close()
        } catch {
            appendLog("Launcher log write failed: \(error.localizedDescription)\n")
        }
    }

    private func closeLogHandle() {
        try? logHandle?.close()
        logHandle = nil
    }

    private func isManagedProcessRunning() -> Bool {
        guard let process else { return false }
        return process.isRunning
    }

    private func stopExistingManagedBackend() throws {
        let listenerPIDs = try trainerListenerPIDs()
        let managedPIDs = try trainerBackendPIDs()
        let managedPIDSet = Set(managedPIDs)
        let unmanagedPIDs = listenerPIDs.filter { !managedPIDSet.contains($0) }
        if !unmanagedPIDs.isEmpty {
            let values = unmanagedPIDs.map(String.init).joined(separator: ", ")
            throw LauncherError(
                "Port \(trainerPort) is already in use by another process (PID \(values)). "
                + "Stop that process or change the trainer port."
            )
        }

        let backendPIDs = Array(managedPIDSet.union(listenerPIDs)).sorted()
        guard !backendPIDs.isEmpty else {
            return
        }
        let capturedDescendants = Array(
            Set(backendPIDs.flatMap { descendantProcessIDs(of: $0) })
        ).sorted()

        for pid in backendPIDs {
            guard isWakeWordTrainerBackend(pid: pid) else {
                if processExists(pid: pid) {
                    throw LauncherError(
                        "A trainer process changed while preparing to restart it (PID \(pid))."
                    )
                }
                continue
            }
            appendLog("Stopping previous WakeWord Trainer backend (PID \(pid))...\n")
            appendLauncherLog("Stopping validated existing backend pid \(pid).\n")
            if Darwin.kill(pid, SIGTERM) != 0 && errno != ESRCH {
                throw LauncherError("Could not stop previous WakeWord Trainer backend (PID \(pid)).")
            }
        }

        let deadline = Date().addingTimeInterval(10)
        var remaining = Set(backendPIDs.filter { processExists(pid: $0) })
        while Date() < deadline {
            remaining = Set(backendPIDs.filter { processExists(pid: $0) })
            if remaining.isEmpty {
                appendLauncherLog("Previous backend stopped cleanly.\n")
                terminateCapturedDescendants(
                    capturedDescendants,
                    naturalExitGrace: descendantExitGrace
                )
                return
            }
            Thread.sleep(forTimeInterval: 0.2)
        }

        for pid in remaining {
            guard isWakeWordTrainerBackend(pid: pid) else {
                throw LauncherError(
                    "The process using port \(trainerPort) changed while restarting the trainer."
                )
            }
            appendLauncherLog("Previous backend pid \(pid) did not exit; sending SIGKILL.\n")
            if Darwin.kill(pid, SIGKILL) != 0 && errno != ESRCH {
                throw LauncherError("Could not terminate previous WakeWord Trainer backend (PID \(pid)).")
            }
        }

        let forceDeadline = Date().addingTimeInterval(3)
        while Date() < forceDeadline {
            let active = Set(backendPIDs.filter { processExists(pid: $0) })
            if active.isEmpty {
                terminateCapturedDescendants(
                    capturedDescendants,
                    naturalExitGrace: descendantExitGrace
                )
                return
            }
            Thread.sleep(forTimeInterval: 0.1)
        }
        terminateCapturedDescendants(capturedDescendants, naturalExitGrace: descendantExitGrace)
        throw LauncherError("Previous WakeWord Trainer backend did not exit.")
    }

    private func trainerBackendPIDs() throws -> [pid_t] {
        let result = try capturedProcessOutput(
            executable: "/bin/ps",
            arguments: ["-axo", "pid=,command="]
        )
        guard result.status == 0 else {
            throw LauncherError("Could not inspect existing trainer processes.")
        }

        var matches: Set<pid_t> = []
        for rawLine in result.output.split(whereSeparator: \.isNewline) {
            let fields = rawLine.split(
                maxSplits: 1,
                omittingEmptySubsequences: true,
                whereSeparator: \.isWhitespace
            )
            guard
                fields.count == 2,
                let pid = pid_t(fields[0]),
                pid > 0
            else {
                continue
            }
            let command = String(fields[1])
            guard command.contains("uvicorn"), command.contains("trainer_server:app") else {
                continue
            }
            if isWakeWordTrainerBackend(pid: pid) {
                matches.insert(pid)
            }
        }
        return matches.sorted()
    }

    private func trainerListenerPIDs() throws -> [pid_t] {
        let result = try capturedProcessOutput(
            executable: "/usr/sbin/lsof",
            arguments: ["-nP", "-tiTCP:\(trainerPort)", "-sTCP:LISTEN"]
        )
        guard result.status == 0 else {
            return []
        }
        return Array(
            Set(
                result.output
                    .split(whereSeparator: \.isNewline)
                    .compactMap { pid_t($0.trimmingCharacters(in: .whitespacesAndNewlines)) }
                    .filter { $0 > 0 }
            )
        ).sorted()
    }

    private func processExists(pid: pid_t) -> Bool {
        if Darwin.kill(pid, 0) == 0 {
            return true
        }
        return errno == EPERM
    }

    private func isWakeWordTrainerBackend(pid: pid_t) -> Bool {
        guard
            let command = try? capturedProcessOutput(
                executable: "/bin/ps",
                arguments: ["-p", "\(pid)", "-o", "command="]
            ),
            command.status == 0,
            command.output.contains("uvicorn"),
            command.output.contains("trainer_server:app"),
            let workingDirectory = processWorkingDirectory(pid: pid)
        else {
            return false
        }

        let actual = URL(fileURLWithPath: workingDirectory)
            .resolvingSymlinksInPath()
            .standardizedFileURL
            .path
        let expected = sourceRoot
            .resolvingSymlinksInPath()
            .standardizedFileURL
            .path
        return actual == expected
    }

    private func processWorkingDirectory(pid: pid_t) -> String? {
        guard
            let result = try? capturedProcessOutput(
                executable: "/usr/sbin/lsof",
                arguments: ["-a", "-p", "\(pid)", "-d", "cwd", "-Fn"]
            ),
            result.status == 0
        else {
            return nil
        }
        return result.output
            .split(whereSeparator: \.isNewline)
            .map(String.init)
            .first(where: { $0.hasPrefix("n") })?
            .dropFirst()
            .description
    }

    private func capturedProcessOutput(
        executable: String,
        arguments: [String]
    ) throws -> (status: Int32, output: String) {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: executable)
        process.arguments = arguments
        let pipe = Pipe()
        process.standardOutput = pipe
        process.standardError = pipe
        try process.run()
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        process.waitUntilExit()
        return (process.terminationStatus, String(decoding: data, as: UTF8.self))
    }

    private func waitForWebReady(timeout: TimeInterval) -> Bool {
        let deadline = Date().addingTimeInterval(timeout)
        while Date() < deadline {
            if isWebReady() {
                return true
            }
            Thread.sleep(forTimeInterval: 0.75)
        }
        return false
    }

    private func isWebReady() -> Bool {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/curl")
        process.arguments = [
            "--fail",
            "--silent",
            "--show-error",
            "--max-time",
            "1.5",
            "--output",
            "/dev/null",
            webURL.absoluteString
        ]
        process.standardOutput = Pipe()
        process.standardError = Pipe()
        do {
            try process.run()
            process.waitUntilExit()
            return process.terminationStatus == 0
        } catch {
            return false
        }
    }

    private func runCheckedProcess(executable: String, arguments: [String], currentDirectory: URL?) throws {
        appendLog("$ \(executable) \(arguments.joined(separator: " "))\n")
        let process = Process()
        process.executableURL = URL(fileURLWithPath: executable)
        process.arguments = arguments
        process.currentDirectoryURL = currentDirectory

        let pipe = Pipe()
        process.standardOutput = pipe
        process.standardError = pipe
        pipe.fileHandleForReading.readabilityHandler = { [weak self] reader in
            let data = reader.availableData
            guard !data.isEmpty else {
                reader.readabilityHandler = nil
                return
            }
            self?.appendLog(String(decoding: data, as: UTF8.self))
        }

        try process.run()
        process.waitUntilExit()
        pipe.fileHandleForReading.readabilityHandler = nil
        guard process.terminationStatus == 0 else {
            throw LauncherError("\(executable) exited with status \(process.terminationStatus).")
        }
    }

    private func loadData(from request: URLRequest) throws -> Data {
        let semaphore = DispatchSemaphore(value: 0)
        var result: Result<Data, Error>?
        let task = URLSession.shared.dataTask(with: request) { data, response, error in
            if let error {
                result = .failure(error)
            } else if let http = response as? HTTPURLResponse, !(200..<300).contains(http.statusCode) {
                result = .failure(LauncherError("Request failed with HTTP \(http.statusCode)."))
            } else {
                result = .success(data ?? Data())
            }
            semaphore.signal()
        }
        task.resume()
        semaphore.wait()

        guard let result else {
            throw LauncherError("Request did not complete.")
        }
        return try result.get()
    }

    private func downloadFile(from url: URL, to destination: URL) throws {
        let semaphore = DispatchSemaphore(value: 0)
        var result: Result<URL, Error>?
        let task = URLSession.shared.downloadTask(with: url) { location, _, error in
            if let error {
                result = .failure(error)
            } else if let location {
                result = .success(location)
            } else {
                result = .failure(LauncherError("Download finished without a file."))
            }
            semaphore.signal()
        }
        task.resume()
        semaphore.wait()

        guard let result else {
            throw LauncherError("Download did not complete.")
        }
        let tempURL = try result.get()
        if FileManager.default.fileExists(atPath: destination.path) {
            try FileManager.default.removeItem(at: destination)
        }
        try FileManager.default.copyItem(at: tempURL, to: destination)
    }
}

private struct UpdateManifest: Decodable, Equatable {
    let version: String
    let build: Int
    let url: URL
    let sha256: String
    let notes: String?
}

private enum UpdateState: Equatable {
    case idle
    case checking
    case current
    case available(UpdateManifest)
    case downloading(UpdateManifest)
    case installing(UpdateManifest)
    case failed(String)

    var isBusy: Bool {
        switch self {
        case .checking, .downloading, .installing:
            return true
        case .idle, .current, .available, .failed:
            return false
        }
    }
}

private final class UpdateManager {
    var onStateChange: ((UpdateState) -> Void)?

    private let updatesRoot: URL
    private var availableManifest: UpdateManifest?

    private(set) var state: UpdateState = .idle {
        didSet {
            DispatchQueue.main.async { [state, onStateChange] in
                onStateChange?(state)
            }
        }
    }

    init() {
        updatesRoot = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".taterwakewordtrainer", isDirectory: true)
            .appendingPathComponent("updates", isDirectory: true)
    }

    func checkForUpdates(manual: Bool) {
        guard !state.isBusy else { return }
        state = .checking

        DispatchQueue.global(qos: .utility).async { [weak self] in
            guard let self else { return }
            do {
                let manifest = try self.fetchManifest()
                if self.isNewerThanCurrent(manifest) {
                    self.availableManifest = manifest
                    self.state = .available(manifest)
                } else {
                    self.availableManifest = nil
                    self.state = manual ? .current : .idle
                }
            } catch {
                self.state = manual ? .failed(error.localizedDescription) : .idle
            }
        }
    }

    func installAvailableUpdate() {
        let manifest: UpdateManifest?
        switch state {
        case .available(let current):
            manifest = current
        case .failed, .current, .idle, .checking, .downloading, .installing:
            manifest = availableManifest
        }

        guard let manifest else { return }
        state = .downloading(manifest)

        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            guard let self else { return }
            do {
                let newApp = try self.prepareUpdate(manifest)
                self.state = .installing(manifest)
                try self.launchInstaller(newApp: newApp)
                DispatchQueue.main.async {
                    NSApp.terminate(nil)
                }
            } catch {
                self.state = .failed(error.localizedDescription)
            }
        }
    }

    private func fetchManifest() throws -> UpdateManifest {
        guard let url = manifestURL() else {
            throw LauncherError("No update manifest URL is configured.")
        }

        var request = URLRequest(url: url)
        request.cachePolicy = .reloadIgnoringLocalAndRemoteCacheData
        request.timeoutInterval = 30
        request.setValue("application/json", forHTTPHeaderField: "Accept")
        request.setValue(appExecutableName, forHTTPHeaderField: "User-Agent")

        let data = try loadData(from: request)
        return try JSONDecoder().decode(UpdateManifest.self, from: data)
    }

    private func manifestURL() -> URL? {
        let environment = ProcessInfo.processInfo.environment
        for key in ["WAKEWORD_TRAINER_UPDATE_MANIFEST_URL", "MICROWAKEWORD_TRAINER_UPDATE_MANIFEST_URL"] {
            if let raw = environment[key]?.trimmingCharacters(in: .whitespacesAndNewlines),
               !raw.isEmpty,
               let url = URL(string: raw) {
                return url
            }
        }

        if let raw = Bundle.main.object(forInfoDictionaryKey: "WakeWordTrainerUpdateManifestURL") as? String {
            return URL(string: raw.trimmingCharacters(in: .whitespacesAndNewlines))
        }
        return nil
    }

    private func isNewerThanCurrent(_ manifest: UpdateManifest) -> Bool {
        let currentVersion = Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String ?? "0"
        let versionComparison = compareVersion(manifest.version, to: currentVersion)
        if versionComparison != .orderedSame {
            return versionComparison == .orderedDescending
        }

        let currentBuild = buildNumber(from: Bundle.main.object(forInfoDictionaryKey: "CFBundleVersion") as? String)
        return manifest.build > currentBuild
    }

    private func compareVersion(_ lhs: String, to rhs: String) -> ComparisonResult {
        let left = versionParts(lhs)
        let right = versionParts(rhs)
        for index in 0..<max(left.count, right.count) {
            let leftPart = index < left.count ? left[index] : 0
            let rightPart = index < right.count ? right[index] : 0
            if leftPart > rightPart {
                return .orderedDescending
            }
            if leftPart < rightPart {
                return .orderedAscending
            }
        }
        return .orderedSame
    }

    private func versionParts(_ raw: String) -> [Int] {
        raw.split { !$0.isNumber }.compactMap { Int($0) }
    }

    private func buildNumber(from raw: String?) -> Int {
        let value = raw ?? "0"
        return versionParts(value).first ?? 0
    }

    private func prepareUpdate(_ manifest: UpdateManifest) throws -> URL {
        try FileManager.default.createDirectory(at: updatesRoot, withIntermediateDirectories: true)

        let archiveName = "WakeWordTrainer-\(safePathComponent(versionLabel(manifest.version))).zip"
        let archiveURL = updatesRoot.appendingPathComponent(archiveName)
        let extractDir = updatesRoot.appendingPathComponent("staging-\(UUID().uuidString)", isDirectory: true)

        try downloadFile(from: manifest.url, to: archiveURL)
        try verifySHA256(of: archiveURL, expected: manifest.sha256)
        try FileManager.default.createDirectory(at: extractDir, withIntermediateDirectories: true)
        try runCheckedProcess(
            executable: "/usr/bin/ditto",
            arguments: ["-x", "-k", archiveURL.path, extractDir.path]
        )

        let newApp = try findExtractedApp(in: extractDir)
        guard FileManager.default.fileExists(
            atPath: newApp.appendingPathComponent("Contents/MacOS/\(appExecutableName)").path
        ) else {
            throw LauncherError("Downloaded update did not contain the WakeWord Trainer executable.")
        }
        return newApp
    }

    private func verifySHA256(of url: URL, expected rawExpected: String) throws {
        let expected = rawExpected.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let hex = CharacterSet(charactersIn: "0123456789abcdef")
        guard expected.count == 64, expected.unicodeScalars.allSatisfy({ hex.contains($0) }) else {
            throw LauncherError("Update manifest is missing a valid SHA-256 hash.")
        }

        let actual = try sha256Hex(of: url)
        guard actual == expected else {
            throw LauncherError("Downloaded update did not match the manifest SHA-256.")
        }
    }

    private func sha256Hex(of url: URL) throws -> String {
        let handle = try FileHandle(forReadingFrom: url)
        defer {
            try? handle.close()
        }

        var hasher = SHA256()
        while true {
            let chunk = try handle.read(upToCount: 1024 * 1024) ?? Data()
            if chunk.isEmpty {
                break
            }
            hasher.update(data: chunk)
        }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }

    private func findExtractedApp(in directory: URL) throws -> URL {
        let preferred = directory.appendingPathComponent(appBundleName, isDirectory: true)
        if FileManager.default.fileExists(atPath: preferred.path) {
            return preferred
        }

        guard let enumerator = FileManager.default.enumerator(
            at: directory,
            includingPropertiesForKeys: [.isDirectoryKey],
            options: [.skipsHiddenFiles]
        ) else {
            throw LauncherError("Could not inspect extracted update.")
        }

        for case let url as URL in enumerator where url.pathExtension == "app" {
            return url
        }
        throw LauncherError("Downloaded update did not contain a macOS app.")
    }

    private func launchInstaller(newApp: URL) throws {
        let targetApp = try currentAppURL()
        let scriptURL = try writeInstallerScript()

        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/bin/sh")
        process.arguments = [scriptURL.path, "\(getpid())", newApp.path, targetApp.path]
        try process.run()
    }

    private func currentAppURL() throws -> URL {
        let bundleURL = Bundle.main.bundleURL.standardizedFileURL
        guard bundleURL.pathExtension == "app" else {
            throw LauncherError("WakeWord Trainer is not running from an app bundle.")
        }
        return bundleURL
    }

    private func writeInstallerScript() throws -> URL {
        try FileManager.default.createDirectory(at: updatesRoot, withIntermediateDirectories: true)
        let scriptURL = updatesRoot.appendingPathComponent("install-update-\(UUID().uuidString).sh")
        let script = """
        #!/bin/sh
        set -eu

        APP_PID="$1"
        NEW_APP="$2"
        TARGET_APP="$3"
        SCRIPT_PATH="$0"
        WAIT_COUNT=0

        while kill -0 "$APP_PID" 2>/dev/null && [ "$WAIT_COUNT" -lt 225 ]; do
          sleep 0.2
          WAIT_COUNT=$((WAIT_COUNT + 1))
        done

        if kill -0 "$APP_PID" 2>/dev/null; then
          kill -TERM "$APP_PID" 2>/dev/null || true
          WAIT_COUNT=0
          while kill -0 "$APP_PID" 2>/dev/null && [ "$WAIT_COUNT" -lt 25 ]; do
            sleep 0.2
            WAIT_COUNT=$((WAIT_COUNT + 1))
          done
        fi

        if kill -0 "$APP_PID" 2>/dev/null; then
          kill -KILL "$APP_PID" 2>/dev/null || true
          WAIT_COUNT=0
          while kill -0 "$APP_PID" 2>/dev/null && [ "$WAIT_COUNT" -lt 25 ]; do
            sleep 0.2
            WAIT_COUNT=$((WAIT_COUNT + 1))
          done
        fi

        if kill -0 "$APP_PID" 2>/dev/null; then
          exit 1
        fi

        TARGET_PARENT="$(dirname "$TARGET_APP")"
        TARGET_NAME="$(basename "$TARGET_APP")"
        STAGED="${TARGET_PARENT}/.${TARGET_NAME}.updating"
        BACKUP="${TARGET_PARENT}/.${TARGET_NAME}.previous"
        NEW_PARENT="$(dirname "$NEW_APP")"

        rm -rf "$STAGED"
        ditto "$NEW_APP" "$STAGED"
        rm -rf "$BACKUP"
        if [ -d "$TARGET_APP" ]; then
          mv "$TARGET_APP" "$BACKUP"
        fi
        mv "$STAGED" "$TARGET_APP"
        xattr -dr com.apple.quarantine "$TARGET_APP" 2>/dev/null || true
        open "$TARGET_APP"
        rm -rf "$NEW_PARENT"
        rm -f "$SCRIPT_PATH"
        """

        try script.write(to: scriptURL, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: scriptURL.path)
        return scriptURL
    }

    private func safePathComponent(_ raw: String) -> String {
        let allowed = CharacterSet.alphanumerics.union(CharacterSet(charactersIn: "._-"))
        let value = raw.unicodeScalars.map { allowed.contains($0) ? String($0) : "-" }.joined()
        return value.isEmpty ? "update" : value
    }

    private func versionLabel(_ raw: String) -> String {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.lowercased().hasPrefix("v") {
            return trimmed
        }
        return "v\(trimmed)"
    }

    private func loadData(from request: URLRequest) throws -> Data {
        let semaphore = DispatchSemaphore(value: 0)
        var result: Result<Data, Error>?
        let task = URLSession.shared.dataTask(with: request) { data, response, error in
            if let error {
                result = .failure(error)
            } else if let http = response as? HTTPURLResponse, !(200..<300).contains(http.statusCode) {
                result = .failure(LauncherError("Update request failed with HTTP \(http.statusCode)."))
            } else {
                result = .success(data ?? Data())
            }
            semaphore.signal()
        }
        task.resume()
        semaphore.wait()

        guard let result else {
            throw LauncherError("Update request did not complete.")
        }
        return try result.get()
    }

    private func downloadFile(from url: URL, to destination: URL) throws {
        let semaphore = DispatchSemaphore(value: 0)
        var result: Result<URL, Error>?
        let task = URLSession.shared.downloadTask(with: url) { location, response, error in
            if let error {
                result = .failure(error)
            } else if let http = response as? HTTPURLResponse, !(200..<300).contains(http.statusCode) {
                result = .failure(LauncherError("Update download failed with HTTP \(http.statusCode)."))
            } else if let location {
                result = .success(location)
            } else {
                result = .failure(LauncherError("Update download finished without a file."))
            }
            semaphore.signal()
        }
        task.resume()
        semaphore.wait()

        guard let result else {
            throw LauncherError("Update download did not complete.")
        }

        let tempURL = try result.get()
        if FileManager.default.fileExists(atPath: destination.path) {
            try FileManager.default.removeItem(at: destination)
        }
        try FileManager.default.copyItem(at: tempURL, to: destination)
    }

    private func runCheckedProcess(executable: String, arguments: [String]) throws {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: executable)
        process.arguments = arguments
        process.standardOutput = Pipe()
        process.standardError = Pipe()
        try process.run()
        process.waitUntilExit()
        guard process.terminationStatus == 0 else {
            throw LauncherError("\(executable) exited with status \(process.terminationStatus).")
        }
    }
}

private final class TrainerWindowController: NSWindowController, WKNavigationDelegate, WKUIDelegate, WKScriptMessageHandler {
    private let webView: WKWebView
    private let setupView: NSVisualEffectView
    private let setupLogoView: NSImageView
    private let progressIndicator: NSProgressIndicator
    private let migrationProgressIndicator: NSProgressIndicator
    private let statusTitleLabel: NSTextField
    private let statusDetailLabel: NSTextField
    private var outputBuffer = ""
    var onChangeDataFolderRequested: (() -> Void)?

    init() {
        let webConfiguration = WKWebViewConfiguration()
        webConfiguration.userContentController.addUserScript(WKUserScript(
            source: "window.__wakeWordTrainerMac = { dataFolderPicker: true };",
            injectionTime: .atDocumentStart,
            forMainFrameOnly: true
        ))
        webView = WKWebView(frame: .zero, configuration: webConfiguration)
        setupView = NSVisualEffectView(frame: .zero)
        setupLogoView = NSImageView(frame: .zero)
        progressIndicator = NSProgressIndicator(frame: .zero)
        migrationProgressIndicator = NSProgressIndicator(frame: .zero)
        statusTitleLabel = NSTextField(labelWithString: "Starting WakeWord Trainer")
        statusDetailLabel = NSTextField(labelWithString: "Preparing the local capture server...")

        let window = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 1420, height: 920),
            styleMask: [.titled, .closable, .miniaturizable, .resizable],
            backing: .buffered,
            defer: false
        )
        window.title = appDisplayName
        window.minSize = NSSize(width: 1050, height: 700)
        window.center()
        window.backgroundColor = .clear

        super.init(window: window)

        webConfiguration.userContentController.add(self, name: "wakeWordTrainerStorage")
        webView.navigationDelegate = self
        webView.uiDelegate = self

        let contentView = NSView()
        contentView.translatesAutoresizingMaskIntoConstraints = false
        webView.translatesAutoresizingMaskIntoConstraints = false
        setupView.translatesAutoresizingMaskIntoConstraints = false
        setupLogoView.translatesAutoresizingMaskIntoConstraints = false
        progressIndicator.translatesAutoresizingMaskIntoConstraints = false
        migrationProgressIndicator.translatesAutoresizingMaskIntoConstraints = false
        statusTitleLabel.translatesAutoresizingMaskIntoConstraints = false
        statusDetailLabel.translatesAutoresizingMaskIntoConstraints = false

        setupView.material = .hudWindow
        setupView.blendingMode = .withinWindow
        setupView.state = .active
        setupView.wantsLayer = true

        setupLogoView.image = bundledImage(named: "TaterRepoLogo", withExtension: "png")
        setupLogoView.imageScaling = .scaleProportionallyUpOrDown
        setupLogoView.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        setupLogoView.setContentCompressionResistancePriority(.defaultLow, for: .vertical)

        progressIndicator.style = .spinning
        progressIndicator.controlSize = .regular
        progressIndicator.startAnimation(nil)
        migrationProgressIndicator.style = .bar
        migrationProgressIndicator.isIndeterminate = false
        migrationProgressIndicator.minValue = 0
        migrationProgressIndicator.maxValue = 100
        migrationProgressIndicator.doubleValue = 0
        migrationProgressIndicator.isHidden = true

        statusTitleLabel.font = NSFont.systemFont(ofSize: 22, weight: .semibold)
        statusTitleLabel.textColor = .labelColor
        statusTitleLabel.alignment = .center
        statusDetailLabel.font = NSFont.systemFont(ofSize: 14, weight: .regular)
        statusDetailLabel.textColor = .secondaryLabelColor
        statusDetailLabel.alignment = .center
        statusDetailLabel.lineBreakMode = .byTruncatingMiddle

        setupView.addSubview(setupLogoView)
        setupView.addSubview(progressIndicator)
        setupView.addSubview(migrationProgressIndicator)
        setupView.addSubview(statusTitleLabel)
        setupView.addSubview(statusDetailLabel)
        contentView.addSubview(webView)
        contentView.addSubview(setupView)
        window.contentView = contentView

        NSLayoutConstraint.activate([
            webView.leadingAnchor.constraint(equalTo: contentView.leadingAnchor),
            webView.trailingAnchor.constraint(equalTo: contentView.trailingAnchor),
            webView.topAnchor.constraint(equalTo: contentView.topAnchor),
            webView.bottomAnchor.constraint(equalTo: contentView.bottomAnchor),
            setupView.leadingAnchor.constraint(equalTo: contentView.leadingAnchor),
            setupView.trailingAnchor.constraint(equalTo: contentView.trailingAnchor),
            setupView.topAnchor.constraint(equalTo: contentView.topAnchor),
            setupView.bottomAnchor.constraint(equalTo: contentView.bottomAnchor),
            setupLogoView.centerXAnchor.constraint(equalTo: setupView.centerXAnchor),
            setupLogoView.centerYAnchor.constraint(equalTo: setupView.centerYAnchor, constant: -70),
            setupLogoView.widthAnchor.constraint(lessThanOrEqualTo: setupView.widthAnchor, multiplier: 0.68),
            setupLogoView.heightAnchor.constraint(lessThanOrEqualTo: setupView.heightAnchor, multiplier: 0.32),
            setupLogoView.widthAnchor.constraint(lessThanOrEqualToConstant: 760),
            progressIndicator.centerXAnchor.constraint(equalTo: setupView.centerXAnchor),
            progressIndicator.topAnchor.constraint(equalTo: setupLogoView.bottomAnchor, constant: 30),
            migrationProgressIndicator.centerXAnchor.constraint(equalTo: setupView.centerXAnchor),
            migrationProgressIndicator.centerYAnchor.constraint(equalTo: progressIndicator.centerYAnchor),
            migrationProgressIndicator.widthAnchor.constraint(equalToConstant: 440),
            statusTitleLabel.leadingAnchor.constraint(equalTo: setupView.leadingAnchor, constant: 56),
            statusTitleLabel.trailingAnchor.constraint(equalTo: setupView.trailingAnchor, constant: -56),
            statusTitleLabel.topAnchor.constraint(equalTo: progressIndicator.bottomAnchor, constant: 20),
            statusDetailLabel.leadingAnchor.constraint(equalTo: setupView.leadingAnchor, constant: 72),
            statusDetailLabel.trailingAnchor.constraint(equalTo: setupView.trailingAnchor, constant: -72),
            statusDetailLabel.topAnchor.constraint(equalTo: statusTitleLabel.bottomAnchor, constant: 10)
        ])

        setStatus("Starting WakeWord Trainer", detail: "Preparing the local capture server...", webVisible: false)
    }

    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    deinit {
        webView.configuration.userContentController.removeScriptMessageHandler(forName: "wakeWordTrainerStorage")
    }

    func load(url: URL) {
        webView.load(URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData))
    }

    func userContentController(_ userContentController: WKUserContentController, didReceive message: WKScriptMessage) {
        guard message.name == "wakeWordTrainerStorage" else { return }
        if let body = message.body as? [String: Any], body["action"] as? String == "choose" {
            onChangeDataFolderRequested?()
        }
    }

    func webView(
        _ webView: WKWebView,
        decidePolicyFor navigationAction: WKNavigationAction,
        decisionHandler: @escaping (WKNavigationActionPolicy) -> Void
    ) {
        guard let url = navigationAction.request.url else {
            decisionHandler(.allow)
            return
        }
        if shouldOpenExternally(url) {
            NSWorkspace.shared.open(url)
            decisionHandler(.cancel)
            return
        }
        decisionHandler(.allow)
    }

    func webView(
        _ webView: WKWebView,
        createWebViewWith configuration: WKWebViewConfiguration,
        for navigationAction: WKNavigationAction,
        windowFeatures: WKWindowFeatures
    ) -> WKWebView? {
        if let url = navigationAction.request.url {
            NSWorkspace.shared.open(url)
        }
        return nil
    }

    func webView(
        _ webView: WKWebView,
        runJavaScriptAlertPanelWithMessage message: String,
        initiatedByFrame frame: WKFrameInfo,
        completionHandler: @escaping () -> Void
    ) {
        let alert = NSAlert()
        alert.messageText = appDisplayName
        alert.informativeText = message
        alert.alertStyle = .informational
        alert.addButton(withTitle: "OK")

        if let window {
            alert.beginSheetModal(for: window) { _ in
                completionHandler()
            }
        } else {
            alert.runModal()
            completionHandler()
        }
    }

    func webView(
        _ webView: WKWebView,
        runJavaScriptConfirmPanelWithMessage message: String,
        initiatedByFrame frame: WKFrameInfo,
        completionHandler: @escaping (Bool) -> Void
    ) {
        let alert = NSAlert()
        alert.messageText = appDisplayName
        alert.informativeText = message
        alert.alertStyle = .warning
        alert.addButton(withTitle: "Continue")
        alert.addButton(withTitle: "Cancel")

        if let window {
            alert.beginSheetModal(for: window) { response in
                completionHandler(response == .alertFirstButtonReturn)
            }
        } else {
            completionHandler(alert.runModal() == .alertFirstButtonReturn)
        }
    }

    func webView(
        _ webView: WKWebView,
        runJavaScriptTextInputPanelWithPrompt prompt: String,
        defaultText: String?,
        initiatedByFrame frame: WKFrameInfo,
        completionHandler: @escaping (String?) -> Void
    ) {
        let alert = NSAlert()
        alert.messageText = appDisplayName
        alert.informativeText = prompt
        alert.alertStyle = .informational
        alert.addButton(withTitle: "OK")
        alert.addButton(withTitle: "Cancel")

        let input = NSTextField(string: defaultText ?? "")
        input.frame = NSRect(x: 0, y: 0, width: 320, height: 24)
        alert.accessoryView = input

        let finish: (NSApplication.ModalResponse) -> Void = { response in
            completionHandler(response == .alertFirstButtonReturn ? input.stringValue : nil)
        }

        if let window {
            alert.beginSheetModal(for: window, completionHandler: finish)
        } else {
            finish(alert.runModal())
        }
    }

    private func shouldOpenExternally(_ url: URL) -> Bool {
        guard let scheme = url.scheme?.lowercased() else {
            return false
        }
        if scheme != "http" && scheme != "https" {
            return !["about", "data", "blob"].contains(scheme)
        }
        let host = url.host?.lowercased() ?? ""
        let localHosts: Set<String> = ["127.0.0.1", "localhost", "::1"]
        if localHosts.contains(host), (url.port == trainerPort || url.port == nil) {
            return false
        }
        return true
    }

    func setStatus(_ title: String, detail: String = "", webVisible: Bool) {
        statusTitleLabel.stringValue = title
        if !detail.isEmpty {
            statusDetailLabel.stringValue = detail
        }
        setupView.isHidden = webVisible
        webView.isHidden = !webVisible
        migrationProgressIndicator.isHidden = true
        progressIndicator.isHidden = false
        if webVisible {
            progressIndicator.stopAnimation(nil)
        } else {
            progressIndicator.startAnimation(nil)
        }
    }

    func setMigrationProgress(_ progress: DataMigrationProgress) {
        setupView.isHidden = false
        webView.isHidden = true
        progressIndicator.stopAnimation(nil)
        progressIndicator.isHidden = true
        migrationProgressIndicator.isHidden = false
        migrationProgressIndicator.doubleValue = progress.fraction * 100
        statusTitleLabel.stringValue = "Moving trainer data"
        statusDetailLabel.stringValue = progress.detail
    }

    func updateSetupProgress(from text: String) {
        guard !text.isEmpty else { return }
        outputBuffer += text
        let lines = outputBuffer.components(separatedBy: .newlines)
        outputBuffer = lines.last ?? ""
        for line in lines.dropLast() {
            if let status = setupStatus(from: line) {
                statusDetailLabel.stringValue = status
            }
        }
    }

    private func setupStatus(from rawLine: String) -> String? {
        let line = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !line.isEmpty else { return nil }
        if line.contains("Trainer source ready") {
            return "Preparing the trainer files..."
        }
        if line.contains("Using local Python") || line.contains("Using managed Python") {
            return "Checking Python 3.11..."
        }
        if line.contains("Fresh trainer UI venv") {
            return "Installing the local web UI..."
        }
        if line.hasPrefix("Collecting ") {
            return "Installing \(packageName(from: line.dropFirst(11)))"
        }
        if line.hasPrefix("Using cached ") {
            return "Preparing cached package \(packageName(from: line.dropFirst(13)))"
        }
        if line.hasPrefix("Downloading ") {
            return "Downloading \(packageName(from: line.dropFirst(12)))"
        }
        if line.hasPrefix("Installing collected packages:") {
            return "Installing Python packages..."
        }
        if line.hasPrefix("Successfully installed") {
            return "Python packages installed"
        }
        if line.contains("Launching:") {
            return "Starting the local capture server..."
        }
        if line.contains("Uvicorn running on") {
            return "Opening WakeWord Trainer..."
        }
        return nil
    }

    private func packageName<S: StringProtocol>(from value: S) -> String {
        let token = value
            .split(separator: " ", maxSplits: 1)
            .first?
            .split(separator: "=", maxSplits: 1)
            .first?
            .trimmingCharacters(in: CharacterSet(charactersIn: ",;:()"))
        return token.flatMap { $0.isEmpty ? nil : String($0) } ?? "dependency"
    }

    private func bundledImage(named name: String, withExtension ext: String) -> NSImage? {
        guard let url = Bundle.main.url(forResource: name, withExtension: ext) else {
            return nil
        }
        return NSImage(contentsOf: url)
    }
}

private final class AppDelegate: NSObject, NSApplicationDelegate {
    private let backend = BackendManager()
    private let updater = UpdateManager()
    private var statusItem: NSStatusItem?
    private var statusMenuItem: NSMenuItem?
    private var startMenuItem: NSMenuItem?
    private var stopMenuItem: NSMenuItem?
    private var dataFolderMenuItem: NSMenuItem?
    private var updateMenuItem: NSMenuItem?
    private var checkUpdatesMenuItem: NSMenuItem?
    private var windowController: TrainerWindowController?
    private var usesMenuBarImage = false
    private var recoveryTimer: Timer?
    private var updateMenuResetTimer: Timer?
    private var updateCheckTimer: Timer?
    private var terminationInProgress = false
    private let automaticUpdateInterval: TimeInterval = 12 * 60 * 60
    private let lastAutomaticUpdateCheckKey = "LastAutomaticUpdateCheck"

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.regular)
        configureStatusItem()

        backend.onStateChange = { [weak self] state in
            self?.refreshMenu(for: state)
            self?.refreshWindow(for: state)
        }
        backend.onLogAppend = { [weak self] text in
            self?.windowController?.updateSetupProgress(from: text)
        }
        backend.onDataMigrationProgress = { [weak self] progress in
            self?.windowController?.setMigrationProgress(progress)
        }
        updater.onStateChange = { [weak self] state in
            self?.refreshUpdateMenu(for: state)
        }

        showWindow()
        backend.start()
        startRecoveryWatchdog()
        startAutomaticUpdateChecks()
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        false
    }

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        if backend.state == .movingData {
            let alert = NSAlert()
            alert.messageText = "Trainer data is still moving"
            alert.informativeText = "Keep WakeWord Trainer open until the move completes so the original data remains safe."
            alert.alertStyle = .warning
            alert.addButton(withTitle: "Keep Open")
            alert.runModal()
            return .terminateCancel
        }
        if terminationInProgress {
            return .terminateLater
        }
        terminationInProgress = true
        recoveryTimer?.invalidate()
        updateCheckTimer?.invalidate()
        updateMenuResetTimer?.invalidate()
        DispatchQueue.global(qos: .userInitiated).async { [weak self, weak sender] in
            self?.backend.stop(waitForExit: true)
            guard let sender else { return }
            let mainRunLoop = CFRunLoopGetMain()
            CFRunLoopPerformBlock(
                mainRunLoop,
                RunLoop.Mode.modalPanel.rawValue as CFString
            ) {
                sender.reply(toApplicationShouldTerminate: true)
            }
            CFRunLoopWakeUp(mainRunLoop)
        }
        return .terminateLater
    }

    private func startRecoveryWatchdog() {
        recoveryTimer?.invalidate()
        recoveryTimer = Timer.scheduledTimer(withTimeInterval: 2.0, repeats: true) { [weak self] _ in
            self?.backend.recoverIfBackendMissing()
        }
    }

    private func startAutomaticUpdateChecks() {
        updateCheckTimer?.invalidate()
        scheduleAutomaticUpdateCheck(after: automaticUpdateCheckDelay())
    }

    private func automaticUpdateCheckDelay() -> TimeInterval {
        let lastCheck = UserDefaults.standard.double(forKey: lastAutomaticUpdateCheckKey)
        guard lastCheck > 0 else {
            return 6
        }

        let elapsed = Date().timeIntervalSince1970 - lastCheck
        guard elapsed >= 0 else {
            return automaticUpdateInterval
        }

        if elapsed >= automaticUpdateInterval {
            return 6
        }
        return max(6, automaticUpdateInterval - elapsed)
    }

    private func scheduleAutomaticUpdateCheck(after delay: TimeInterval) {
        updateCheckTimer?.invalidate()
        updateCheckTimer = Timer.scheduledTimer(withTimeInterval: delay, repeats: false) { [weak self] _ in
            self?.runAutomaticUpdateCheck()
        }
    }

    private func runAutomaticUpdateCheck() {
        if updater.state.isBusy {
            scheduleAutomaticUpdateCheck(after: 60)
            return
        }

        UserDefaults.standard.set(Date().timeIntervalSince1970, forKey: lastAutomaticUpdateCheckKey)
        updater.checkForUpdates(manual: false)
        scheduleAutomaticUpdateCheck(after: automaticUpdateInterval)
    }

    private func configureStatusItem() {
        let item = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
        if let image = resourceImage(named: "WakeWordMenuBarTemplate", withExtension: "png") {
            image.isTemplate = true
            image.size = NSSize(width: 18, height: 18)
            item.button?.image = image
            item.button?.imagePosition = .imageOnly
            item.button?.title = ""
            usesMenuBarImage = true
        } else {
            item.button?.title = "W"
            usesMenuBarImage = false
        }
        item.button?.toolTip = appDisplayName

        let menu = NSMenu()
        let status = NSMenuItem(title: "Status: \(backend.state.label)", action: nil, keyEquivalent: "")
        status.isEnabled = false
        menu.addItem(status)
        let update = NSMenuItem(title: "Update Available", action: #selector(installUpdate), keyEquivalent: "")
        update.target = self
        update.isHidden = true
        menu.addItem(update)
        menu.addItem(NSMenuItem.separator())
        menu.addItem(NSMenuItem(title: "Open WakeWord Trainer", action: #selector(openTrainer), keyEquivalent: "o"))
        menu.addItem(NSMenuItem(title: "Open in Browser", action: #selector(openBrowser), keyEquivalent: "b"))
        menu.addItem(NSMenuItem.separator())
        let start = NSMenuItem(title: "Start", action: #selector(startTrainer), keyEquivalent: "s")
        let stop = NSMenuItem(title: "Stop", action: #selector(stopTrainer), keyEquivalent: "")
        menu.addItem(start)
        menu.addItem(NSMenuItem(title: "Restart", action: #selector(restartTrainer), keyEquivalent: "r"))
        menu.addItem(stop)
        menu.addItem(NSMenuItem.separator())
        let dataFolder = NSMenuItem(title: "Change Data Folder...", action: #selector(chooseDataFolder), keyEquivalent: "")
        dataFolder.target = self
        menu.addItem(dataFolder)
        menu.addItem(NSMenuItem(title: "Show Logs", action: #selector(showLogs), keyEquivalent: "l"))
        let checkUpdates = NSMenuItem(title: "Check for Updates...", action: #selector(checkForUpdates), keyEquivalent: "")
        checkUpdates.target = self
        menu.addItem(checkUpdates)
        menu.addItem(NSMenuItem.separator())
        menu.addItem(NSMenuItem(title: "Quit WakeWord Trainer", action: #selector(quit), keyEquivalent: "q"))

        item.menu = menu
        statusItem = item
        statusMenuItem = status
        startMenuItem = start
        stopMenuItem = stop
        dataFolderMenuItem = dataFolder
        updateMenuItem = update
        checkUpdatesMenuItem = checkUpdates
        refreshMenu(for: backend.state)
        refreshUpdateMenu(for: updater.state)
    }

    private func refreshMenu(for state: BackendState) {
        statusMenuItem?.title = "Status: \(state.label)"
        switch state {
        case .running, .starting, .bootstrapping:
            dataFolderMenuItem?.isEnabled = backend.canChangeDataRoot
            startMenuItem?.isEnabled = false
            stopMenuItem?.isEnabled = true
            if !usesMenuBarImage {
                statusItem?.button?.title = "W"
            }
        case .movingData:
            dataFolderMenuItem?.isEnabled = false
            startMenuItem?.isEnabled = false
            stopMenuItem?.isEnabled = false
            if !usesMenuBarImage {
                statusItem?.button?.title = "W"
            }
        case .stopped, .failed:
            dataFolderMenuItem?.isEnabled = backend.canChangeDataRoot
            startMenuItem?.isEnabled = true
            stopMenuItem?.isEnabled = false
            if !usesMenuBarImage {
                statusItem?.button?.title = "W"
            }
        }
    }

    private func refreshUpdateMenu(for state: UpdateState) {
        updateMenuResetTimer?.invalidate()
        checkUpdatesMenuItem?.isEnabled = true
        checkUpdatesMenuItem?.title = "Check for Updates..."

        switch state {
        case .idle:
            hideUpdateItem()
        case .checking:
            hideUpdateItem()
            checkUpdatesMenuItem?.title = "Checking for Updates..."
            checkUpdatesMenuItem?.isEnabled = false
        case .current:
            hideUpdateItem()
            checkUpdatesMenuItem?.title = "WakeWord Trainer is Up to Date"
            resetCheckUpdateTitleSoon()
        case .available(let manifest):
            showOrangeUpdateItem("Update Available: \(manifest.version)", enabled: true)
        case .downloading(let manifest):
            showOrangeUpdateItem("Downloading WakeWord Trainer \(manifest.version)...", enabled: false)
            checkUpdatesMenuItem?.isEnabled = false
        case .installing(let manifest):
            showOrangeUpdateItem("Installing WakeWord Trainer \(manifest.version)...", enabled: false)
            checkUpdatesMenuItem?.isEnabled = false
        case .failed:
            hideUpdateItem()
            checkUpdatesMenuItem?.title = "Update Check Failed"
            resetCheckUpdateTitleSoon()
        }
    }

    private func showOrangeUpdateItem(_ title: String, enabled: Bool) {
        guard let updateMenuItem else { return }
        updateMenuItem.isHidden = false
        updateMenuItem.isEnabled = enabled
        updateMenuItem.attributedTitle = NSAttributedString(
            string: title,
            attributes: [
                .foregroundColor: NSColor.systemOrange,
                .font: NSFont.menuFont(ofSize: NSFont.systemFontSize)
            ]
        )
    }

    private func hideUpdateItem() {
        updateMenuItem?.isHidden = true
        updateMenuItem?.isEnabled = false
        updateMenuItem?.attributedTitle = nil
        updateMenuItem?.title = "Update Available"
    }

    private func resetCheckUpdateTitleSoon() {
        updateMenuResetTimer = Timer.scheduledTimer(withTimeInterval: 4.0, repeats: false) { [weak self] _ in
            self?.checkUpdatesMenuItem?.title = "Check for Updates..."
        }
    }

    private func resourceImage(named name: String, withExtension ext: String) -> NSImage? {
        guard let url = Bundle.main.url(forResource: name, withExtension: ext) else {
            return nil
        }
        return NSImage(contentsOf: url)
    }

    private func refreshWindow(for state: BackendState) {
        switch state {
        case .running:
            windowController?.setStatus("", webVisible: true)
            windowController?.load(url: backend.webURL)
        case .bootstrapping:
            windowController?.setStatus(
                "Setting up WakeWord Trainer",
                detail: "Preparing files and Python under \(backend.supportRoot.path)",
                webVisible: false
            )
        case .starting:
            windowController?.setStatus(
                "Starting WakeWord Trainer",
                detail: "Launching the local capture server on \(backend.webURL.absoluteString)",
                webVisible: false
            )
        case .movingData:
            windowController?.setMigrationProgress(DataMigrationProgress(
                fraction: 0,
                detail: "Preparing the data transfer…"
            ))
        case .stopped:
            windowController?.setStatus(
                "WakeWord Trainer is stopped",
                detail: "Use the menu bar item to start it again.",
                webVisible: false
            )
        case .failed(let message):
            windowController?.setStatus("WakeWord Trainer needs attention", detail: message, webVisible: false)
        }
    }

    @objc private func openTrainer() {
        showWindow()
    }

    @objc private func openBrowser() {
        NSWorkspace.shared.open(backend.webURL)
    }

    @objc private func chooseDataFolder() {
        guard backend.canChangeDataRoot else {
            presentStorageAlert(
                title: "Data folder is managed externally",
                message: "WAKEWORD_TRAINER_DATA_DIR controls this launch, so the folder cannot be changed from the app."
            )
            return
        }
        guard backend.state != .movingData else { return }

        let panel = NSOpenPanel()
        panel.title = "Choose a location for trainer data"
        panel.message = "Choose a drive or folder. WakeWord Trainer Data will be created inside it."
        panel.prompt = "Choose Location"
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.canCreateDirectories = true
        panel.allowsMultipleSelection = false
        panel.directoryURL = backend.dataRoot.deletingLastPathComponent()

        let handleSelection: (NSApplication.ModalResponse) -> Void = { [weak self] response in
            guard let self, response == .OK, let selected = panel.url else { return }
            let destination = self.backend.normalizedDataDestination(selectedFolder: selected)
            if destination.standardizedFileURL == self.backend.dataRoot.standardizedFileURL {
                self.presentStorageAlert(
                    title: "This folder is already in use",
                    message: destination.path
                )
                return
            }
            self.confirmDataMove(to: destination)
        }

        if let window = windowController?.window {
            panel.beginSheetModal(for: window, completionHandler: handleSelection)
        } else {
            handleSelection(panel.runModal())
        }
    }

    private func confirmDataMove(to destination: URL) {
        let alert = NSAlert()
        alert.messageText = "Move all trainer data?"
        alert.informativeText = "Recordings, datasets, model downloads, training environments, caches, and results will move to:\n\n\(destination.path)\n\nAny active training will stop. This can take a while, so keep WakeWord Trainer open and the drive connected until it finishes. The original data stays in place if copying or verification fails."
        alert.alertStyle = .warning
        alert.addButton(withTitle: "Move Data")
        alert.addButton(withTitle: "Cancel")

        let beginMove: (NSApplication.ModalResponse) -> Void = { [weak self] response in
            guard let self, response == .alertFirstButtonReturn else { return }
            self.windowController?.setMigrationProgress(DataMigrationProgress(
                fraction: 0,
                detail: "Stopping the local trainer safely…"
            ))
            self.backend.moveData(to: destination) { [weak self] result in
                guard let self else { return }
                switch result {
                case .success(let location):
                    self.presentStorageAlert(
                        title: "Trainer data moved",
                        message: "WakeWord Trainer will now use \(location.path). Keep this drive connected while using the trainer."
                    )
                case .failure(let error):
                    self.presentStorageAlert(
                        title: "Data could not be moved",
                        message: "\(error.localizedDescription)\n\nThe previous data folder is still active."
                    )
                }
            }
        }

        if let window = windowController?.window {
            alert.beginSheetModal(for: window, completionHandler: beginMove)
        } else {
            beginMove(alert.runModal())
        }
    }

    private func presentStorageAlert(title: String, message: String) {
        let alert = NSAlert()
        alert.messageText = title
        alert.informativeText = message
        alert.alertStyle = .informational
        alert.addButton(withTitle: "OK")
        if let window = windowController?.window {
            alert.beginSheetModal(for: window)
        } else {
            alert.runModal()
        }
    }

    @objc private func startTrainer() {
        backend.start()
    }

    @objc private func stopTrainer() {
        backend.stop()
    }

    @objc private func restartTrainer() {
        backend.restart()
    }

    @objc private func showLogs() {
        backend.openLogsFolder()
    }

    @objc private func checkForUpdates() {
        updater.checkForUpdates(manual: true)
    }

    @objc private func installUpdate() {
        updater.installAvailableUpdate()
    }

    @objc private func quit() {
        NSApp.terminate(nil)
    }

    private func showWindow() {
        if windowController == nil {
            windowController = TrainerWindowController()
            windowController?.onChangeDataFolderRequested = { [weak self] in
                self?.chooseDataFolder()
            }
            windowController?.updateSetupProgress(from: backend.recentLogText())
        }
        windowController?.showWindow(nil)
        NSApp.activate(ignoringOtherApps: true)
        refreshWindow(for: backend.state)
    }
}

private struct LauncherError: LocalizedError {
    let message: String

    init(_ message: String) {
        self.message = message
    }

    var errorDescription: String? {
        message
    }
}

private let app = NSApplication.shared
private let delegate = AppDelegate()
app.delegate = delegate
app.run()
