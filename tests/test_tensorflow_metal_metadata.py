import tempfile
import unittest
from pathlib import Path

from scripts_macos.prepare_tensorflow_metal import APPLEDOUBLE_MAGIC, move_metal_plugin_metadata


class TensorFlowMetalMetadataTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory(prefix="WakeWord Trainer Data ")
        self.addCleanup(workspace.cleanup)
        self.plugins = Path(workspace.name) / ".venv/lib/python3.11/site-packages/tensorflow-plugins"
        self.plugins.mkdir(parents=True)
        self.library = self.plugins / "libmetal_plugin.dylib"
        self.library.write_bytes(b"Metal library")
        self.sidecar = self.plugins / "._libmetal_plugin.dylib"

    def test_moves_metadata_and_keeps_the_real_plugin(self):
        metadata = APPLEDOUBLE_MAGIC + b"Finder metadata"
        self.sidecar.write_bytes(metadata)
        unrelated = self.plugins / "._other.dylib"
        unrelated.write_bytes(metadata)

        backup = move_metal_plugin_metadata(self.plugins)

        self.assertFalse(self.sidecar.exists())
        self.assertEqual(backup.read_bytes(), metadata)
        self.assertNotIn(self.plugins, backup.parents)
        self.assertEqual(self.library.read_bytes(), b"Metal library")
        self.assertEqual(unrelated.read_bytes(), metadata)
        self.assertIsNone(move_metal_plugin_metadata(self.plugins))

    def test_leaves_non_appledouble_content_alone(self):
        self.sidecar.write_bytes(b"Unknown data")

        self.assertIsNone(move_metal_plugin_metadata(self.plugins))

        self.assertEqual(self.sidecar.read_bytes(), b"Unknown data")

    def test_leaves_metadata_when_the_metal_library_is_missing(self):
        self.library.unlink()
        self.sidecar.write_bytes(APPLEDOUBLE_MAGIC)

        self.assertIsNone(move_metal_plugin_metadata(self.plugins))

        self.assertTrue(self.sidecar.is_file())


if __name__ == "__main__":
    unittest.main()
