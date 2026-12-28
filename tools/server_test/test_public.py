"""Offline smoke checks for the portable source tree."""
from pathlib import Path
import sys
import unittest
import subprocess

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "server"))
import pipe2_server as api
from pipe2_output import OutputParser, StopCut


class PortableTests(unittest.TestCase):
    def test_entrypoints(self):
        for backend, flag in (("qwen4", "--tokenizer-dir"), ("muse", "--manifest")):
            out = subprocess.check_output([sys.executable, "-B", "-X", "utf8",
                str(ROOT / "pipeengine.py"), backend, "--help"], cwd=ROOT.parent)
            self.assertIn(flag.encode(), out)

    def test_invalid_backend(self):
        result = subprocess.run([sys.executable, "-B", str(ROOT / "pipeengine.py"), "unknown"],
                                capture_output=True)
        self.assertEqual(result.returncode, 2)

    def test_manifest(self):
        import muse_native
        path = ROOT / "src/muse/target.csv"
        self.assertEqual(muse_native.checked(path, muse_native.MANIFEST_HASH), path)

    def test_build_location(self):
        self.assertEqual(Path(api.DLL_DIR), ROOT / "build" / "bin")

    def test_japanese_stream(self):
        parser = OutputParser(False)
        for chunk in ("日本", "語", "です"):
            parser.feed(chunk)
        parser.finish()
        self.assertEqual(parser.message()["content"], "日本語です")

    def test_split_stop(self):
        cut = StopCut(["<end>"], False)
        self.assertEqual(cut.feed("答え<en") + cut.feed("d>非表示"), "答え")


if __name__ == "__main__":
    unittest.main()
