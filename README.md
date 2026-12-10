<div align="center">
  <a href="https://taterassistant.com">
    <img src="images/tater-repo-logo.png" alt="Tater Wake Word Trainer" width="460"/>
  </a>
</div>
<p align="center">
  <strong>Apple Silicon</strong> · <a href="https://github.com/TaterTotterson/microWakeWord-Trainer-Nvidia-Docker">NVIDIA Docker</a> · <a href="https://github.com/TaterTotterson/microWakeWord-Trainer-AMD-Docker">AMD Docker</a>
</p>

# Wake Word Trainer for Apple Silicon

Train custom **MicroWakeWord**, **openWakeWord**, and **NanoWakeWord CNN/GRU**
models on an Apple Silicon Mac. Use the web UI to train a phrase,
compare versions, and copy the wake bundle for your satellites.

## Wake boundary and on-device verification

A full **MicroWakeWord (MWW)** training run also trains the **wake boundary**
model. For English phrases, it also fits an **on-device wake verifier**.
The Tater wake bundle includes these models when available.

- **Wake boundary** finds the end of the wake phrase. In “Hey Tater, turn on
  the lights,” it helps preserve “turn on the lights” for speech recognition.
- **On-device wake verifier** checks a detected wake before a compatible
  satellite opens a voice session. It helps reject sound-alikes and background
  audio that trigger the wake detector.

**False-wake recordings can improve both MWW and its verifier.** Mark a
confirmed false wake as negative and train a new version. The Trainer uses
those clips to help both models reject similar sounds. You can also train
a new phrase entirely from generated speech. Personal recordings are optional.

## Get started

1. [Download the macOS app](https://github.com/TaterTotterson/microWakeWord-Trainer-AppleSilicon/releases/latest).
2. Install and open **WakeWord Trainer**. The menu bar app keeps the Trainer
   available for your browser and satellite uploads.
3. Open [the Trainer](http://127.0.0.1:8789) if it doesn't open automatically.

The first training run downloads models and datasets. Later runs reuse those
files. To use an external drive, choose **Data & storage → Change Folder…**
or **Change Data Folder…** from the menu bar. The app copies and verifies
your data before switching. [Run from source](docs/advanced.md#run-from-source)

## Train your first word

1. Choose **Create a wake word**, then enter the phrase and language.
2. Select the detectors you want and add any optional recordings or
   **Phrases to reject**. Follow **More → Pocket setup** if you want Pocket
   voice cloning.
3. Start training and follow its progress in the web UI.
4. Open **Results & JSON** to review the quality report and copy your links.

Use **Train a new version** to refine a saved word. Version-specific links
stay tied to their training run. The live links follow whichever saved
version you make live. If you only need to update the boundary model and
have the saved training data, choose **Retrain boundary only**.

## Use your models with Tater or Home Assistant

Manage your satellites and their wake words in
[Tater](https://github.com/TaterTotterson/Tater). The
[Home Assistant Satellites bridge](https://github.com/TaterTotterson/Tater-Home-Assistant-Satellites)
connects compatible satellites to Home Assistant Assist and lets you manage
their wake words there.

| Satellite firmware | Hardware | Wake detectors |
| --- | --- | --- |
| [Tater Native Firmware](https://github.com/TaterTotterson/Tater-Native-Firmware) | Voice PE, Satellite1, ReSpeaker XVF3800, S3-BOX-3, and original M5Stack Atom Echo (experimental) | MicroWakeWord |
| [Tater Echo Firmware](https://github.com/TaterTotterson/Tater-Echo-Firmware) | Supported Echo, Dot, Show, and Spot devices | MicroWakeWord, openWakeWord, NanoWakeWord, and dual modes |
| [Tater Linux Satellite](https://github.com/TaterTotterson/Tater-Linux-Satellite) | Linux hosts | MicroWakeWord, openWakeWord, NanoWakeWord, and dual modes |
| [Tater SAT1 RPi](https://github.com/TaterTotterson/Tater-SAT1-RPi) | Satellite1 HAT with Raspberry Pi | MicroWakeWord, openWakeWord, NanoWakeWord, and dual modes |
| [Tater ThirdReality Voice Firmware](https://github.com/TaterTotterson/Tater-ThirdReality-Voice-Firmware) | ThirdReality Voice & Music Assistant (S420) | MicroWakeWord, openWakeWord, NanoWakeWord, and dual modes |

Check your firmware's hardware list for boundary and verifier support. For
dual mode, train MWW and either openWakeWord (OWW) or NanoWakeWord (NWW).
NanoWakeWord offers CNN and GRU models. Both selected detectors must agree
before the satellite wakes.

### Which JSON link to use

| Link | Where it goes |
| --- | --- |
| **Tater bundle JSON** (`.wake-bundle.json`) | Tater or the Home Assistant bridge. It contains the available detectors, boundary, and verifier for the word. |
| **ESPHome JSON** (`.esphome.json`) | ESPHome's `micro_wake_word` configuration. Train MWW to export this link. |

Set **Trainer public URL** to an address your satellites can reach, such as
`http://192.168.1.50:8789`. Keep the Trainer reachable while using its links,
or host the JSON and its referenced model files at reachable URLs.
See the [bridge's wake-word setup guide](https://github.com/TaterTotterson/Tater-Home-Assistant-Satellites/blob/main/docs/user-guide.md#configure-wake-words).

If your satellite reports an active on-device verifier and it's working well,
you can turn off the offloaded speech-to-text (STT) wake check in Tater or
the bridge to avoid running two checks.

## Improve a word with recordings

Enable wake and close-miss capture in Tater or the bridge and set **Trainer
App URL** to the Trainer's LAN address. In **Captures**, play the clips and
check which word they belong to.

- **Add positive** keeps a genuine recording of the wake phrase.
- **Mark negative** keeps a false wake caused by a different phrase or sound.
- **Discard** removes a clip from the capture list.

Use **Samples** to import or trim recordings. Uploading clips works without
pairing. Pair the optional **Auto-training link** if you want new models
published back to Tater or the bridge automatically.
[Trainer-link guide](https://github.com/TaterTotterson/Tater-Home-Assistant-Satellites/blob/main/docs/user-guide.md#link-the-wake-word-trainer)

## Data and advanced setup

The default data folder is `~/.taterwakewordtrainer/app/current`. App updates
retain your recordings and saved words. Use **Data & storage** to see what's
taking up space and clear rebuildable caches.

Dataset setup reuses completed files after an interruption. If download
retries run out, check the connection and start training again.

- [Advanced guide](docs/advanced.md) for source setup, recording formats, Auto
  training, and development.
- [Issue watcher guide](docs/watcher.md) for dedicated training Macs and
  multi-worker setup.
- [What's New](WHATS_NEW.md) and
  [releases](https://github.com/TaterTotterson/microWakeWord-Trainer-AppleSilicon/releases).

## Community training

Browse the [Tater Wake Words catalog](https://taterwakewords.com/) or request
a phrase in [Tater Wake Words on GitHub](https://github.com/TaterTotterson/Tater-Wake-Words).
To contribute training time, [request collaborator access](https://github.com/TaterTotterson/Tater-Wake-Words/issues/new),
then connect GitHub in **More → Community training**.
[Community training guide](docs/community-training.md)

## License and credits

[GNU Affero General Public License v3.0](LICENSE) ·
[Tater Trademark Policy](TRADEMARKS.md) · [Credits](docs/advanced.md#credits)
