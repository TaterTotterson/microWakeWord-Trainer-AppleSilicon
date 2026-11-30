# GitHub issue watcher

[Back to the README](../README.md)

Run the commands below from the trainer repository root.

`watcher.sh` is the headless automation path for the dedicated training Mac. It
polls open `mww:` issues in
[`TaterTotterson/Tater-Wake-Words`](https://github.com/TaterTotterson/Tater-Wake-Words),
trains MWW, OWW, NanoWakeWord CNN, NanoWakeWord GRU, and the wake-boundary
model, commits the seven V10 artifacts plus the catalog manifest, comments on
the issue, and closes it. V10 uses one schema-v4 `.wake-bundle.json` in Tater,
including the boundary-model metadata, and keeps a separate `.esphome.json`
for ESPHome microWakeWord. New packages go into `microWakeWordsV10`, which is
created automatically by the issue worker. This catalog generation uses the
trainer's balanced English voice mix: 50% children, 10% teenagers, and 40% adults
in Piper + Pocket or hybrid mode. The watcher defaults to lightweight Piper +
Pocket TTS; Pocket clones the child/teen reference voices, with no Qwen load or
fallback. Hybrid mode remains available for all three providers. The catalog
worker honors these settings instead of forcing Piper-only generation. Existing
V8 and V9 packages remain in their original folders.

Restart an updated watcher after its current job finishes to load the new TTS
and V10 defaults.
An explicit `MW_CATALOG_DIR` override still selects the requested folder.

On each training Mac, open the trainer's **Start** page and choose **Open Pocket
agreement**. Accept the conditions for
[`kyutai/pocket-tts`](https://huggingface.co/kyutai/pocket-tts), then use
**Connect Hugging Face** in the setup dialog. Approve the browser sign-in and
the trainer downloads and verifies the cloning model. **Check and download**
works with an existing login. Wait for **Ready on this Mac** before starting
Pocket training; the headless watcher reuses the same Hugging Face login.

For a headless Mac without the application, this command remains available
once the Pocket environment is prepared:

```bash
"${TATER_WAKE_DATA_DIR:-.}/tts-envs/pocket/bin/hf" auth login
```

The issue runner preserves the login location before redirecting its model
caches to external storage. `HF_TOKEN` or `HF_TOKEN_PATH` can also be supplied
through the watcher's environment or `.env`. Without cloning access, Pocket's
attempts fail and the other providers refill missing samples within the same
age group; this can substantially increase generation time.

The watcher does not depend on a continuously connected GitHub Actions runner.
Local training continues through a temporary network outage. Failed pushes are
kept in its dedicated catalog checkout and retried after the connection returns.
If GitHub advances meanwhile, the watcher merges both additions and regenerates
the derived catalog manifest. If duplicate requests produce conflicting models
for the same word, recovery keeps the complete, hash-validated package already
published in the catalog. It restores all seven matching artifacts together;
the local alternative remains recoverable in the merge's parent history.
Incomplete or invalid published packages and conflicts outside the known word
artifacts still stop recovery without discarding local work.
Issues left with `mww-processing`, or labeled
`mww-failed` despite having a complete local package, are reclaimed after a
restart without retraining.

Multiple Macs can run the watcher against the same issue queue. Before training,
each watcher atomically creates a temporary `mww-watcher-claim-*` Git tag in the
catalog repository. A Mac that loses the claim skips that issue and continues to
the next one. The claim is renewed while training and deleted when the job exits;
the same Mac immediately renews its claim after a restart. An abandoned claim
expires after 24 hours by default so another Mac can recover it. These
coordination tags are not release/version tags and do not trigger a workflow or
trainer release build.

Authenticate once with GitHub CLI:

```bash
gh auth login
```

Alternatively, create a local `.env` file containing a token with issue and
repository-content write access. `.env` is ignored by Git:

```bash
MW_GITHUB_TOKEN=github_pat_replace_me
```

Confirm the pending queue without changing anything:

```bash
MW_ONCE=1 MW_DRY_RUN=1 ./watcher.sh
```

Run it continuously in the current terminal:

```bash
./watcher.sh
```

Press **Ctrl+C** to stop it. Closing that terminal also stops the watcher.
Shutdown stops the complete training job, including TTS workers in separate
process groups. Workers receive a termination request, followed by a forced
stop after five seconds if needed. The watcher waits for them before releasing
its claim and lock, and keeps unfinished training data for recovery. A job
supervisor also stops workers if the watcher is killed unexpectedly.

For the training Mac, install it as a launchd service so it starts at login,
survives terminal disconnects, and restarts if the watcher crashes:

```bash
./install_watcher_launchd.sh
```

This is an independent background service; quitting the desktop trainer does
not stop it. Use `./install_watcher_launchd.sh --uninstall` to stop and remove it.

The service writes to `~/Library/Logs/TaterWakeWordWatcher.log`. Check it with:

```bash
tail -f ~/Library/Logs/TaterWakeWordWatcher.log
```

Each request also keeps its complete training output in
`$TATER_WAKE_TMP_ROOT/watcher/logs/issue-<number>-<wake-word>.log` (normally
beside the trainer in `tater-wake-tmp`). If two watchers finish together, a
rejected catalog push is recovered by merging both additions and regenerating
the catalog manifest; it is not reported as failed model training.

After each successful job, the watcher fetches the catalog branch and checks
that all seven local package files match a complete, hash-validated package on
GitHub. Only then does it remove that word's OWW/NWW generated audio, features,
checkpoints, and redundant publication staging. Generated MWW audio, augmented
features, boundary examples/features, and checkpoints are removed only when
the watcher recorded that this word owns the shared training workspace.
Failed training, unpushed packages, mismatched files, and unverifiable GitHub
access keep their scratch data for recovery. Cleanup also respects the desktop
trainer's active training lock.

On startup, the watcher also checks old per-word workspaces against GitHub to
reclaim completed jobs left by older versions. Words with unfinished open
requests (including failed and processing requests) are skipped. Shared
datasets, the OWW/NWW feature bank, environments, personal recordings, reviewed
negatives, captured audio, saved library versions, the catalog checkout, and
final exports in `tater-wake-tmp/outputs/` are retained. Compact configs and
quality/calibration reports are archived beneath
`$MW_WATCHER_LOG_DIR/completed/<word>/<catalog-commit>/`; the complete issue logs
remain in the usual logs folder. This cleanup applies to the headless watcher;
desktop training continues to retain its per-word library and caches.

Remove the service with `./install_watcher_launchd.sh --uninstall`.

Useful overrides include:

- `MW_POLL_SECONDS=60` — issue polling interval.
- `MW_CATALOG_REPO_DIR=/path/to/checkout` — dedicated catalog checkout.
- `MW_CATALOG_DIR=microWakeWordsV10` — destination schema-v4 catalog folder.
- `MWW_TTS_MODE=hybrid` — Qwen + Pocket + Piper (default);
  `piper_pocket` selects lightweight Piper + Pocket cloning, and `piper` selects Piper only. The old
  `modern` value migrates to `piper_pocket`. Restart an updated watcher after its
  current job finishes to use the new default; an explicit environment override
  keeps the selected mode.
- `MWW_CHILD_VOICE_MIX=balanced` — balanced English child/teen/adult voices
  (default); `off` disables age quotas.
- `MW_STOP_GRACE_SECONDS=5` — seconds allowed for workers to exit before
  forcing them to stop (0–60).
- `TATER_WAKE_TMP_ROOT=/path/to/temp` — temp files, caches, and watcher state.
- `TATER_WAKE_DATA_DIR=/path/to/data` — persistent trainer datasets.
- `MW_WATCHER_ID=mac-studio` — optional readable identity; each Mac receives a
  stable generated identity automatically when this is omitted.
- `MW_CLAIM_TTL_SECONDS=86400` — abandoned cross-Mac claim expiry (24 hours by
  default; active training renews it continuously).
- `MW_CLAIM_REFRESH_SECONDS=300` — active-claim renewal interval.
- `MW_RETRY_FAILED=1` — include issues labeled `mww-failed`; leave this disabled
  for the continuous service to avoid repeatedly training a permanently broken
  request.
- `MW_CLEANUP_AFTER_PUBLISH=0` — keep watcher training scratch for debugging;
  cleanup is enabled by default.
- `MW_CLEANUP_PUBLISHED_BACKLOG=0` — disable the startup pass over old published
  words while retaining cleanup after each new successful job.

Run only one watcher per training Mac. Disable any competing automatic
self-hosted Actions training trigger on that Mac before starting the watcher.
Other Macs can run their own watchers using the shared claim mechanism above.
