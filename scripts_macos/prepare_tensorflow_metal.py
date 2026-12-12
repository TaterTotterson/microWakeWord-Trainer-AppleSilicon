"""Keep Finder metadata out of TensorFlow's Metal plugin scan."""

from __future__ import annotations

from pathlib import Path
import sysconfig
import tempfile


APPLEDOUBLE_MAGIC = b"\x00\x05\x16\x07"


def move_metal_plugin_metadata(plugin_dir: Path) -> Path | None:
    library = plugin_dir / "libmetal_plugin.dylib"
    sidecar = plugin_dir / f"._{library.name}"
    if not library.is_file() or sidecar.is_symlink() or not sidecar.is_file():
        return None

    try:
        with sidecar.open("rb") as stream:
            if stream.read(len(APPLEDOUBLE_MAGIC)) != APPLEDOUBLE_MAGIC:
                return None
    except FileNotFoundError:
        return None

    # TensorFlow scans every .dylib in the plugin directory. Save the sidecar
    # beside that directory so TensorFlow only sees the real Metal library.
    backup_dir = Path(tempfile.mkdtemp(prefix=".metal-plugin-metadata-", dir=plugin_dir.parent))
    backup = backup_dir / "libmetal_plugin.appledouble"
    try:
        sidecar.rename(backup)
    except FileNotFoundError:
        backup_dir.rmdir()
        return None
    return backup


if __name__ == "__main__":
    plugin_dir = Path(sysconfig.get_path("platlib")) / "tensorflow-plugins"
    backup = move_metal_plugin_metadata(plugin_dir)
    if backup is not None:
        print(f"Moved macOS metadata out of the TensorFlow plugin folder to {backup}")
