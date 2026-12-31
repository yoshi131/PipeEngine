"""Offline checks against the contents of the source archive."""
from pathlib import Path
import hashlib
import unittest

ROOT = Path(__file__).resolve().parents[2]


class ReleaseChecks(unittest.TestCase):
    def test_license_and_notices(self):
        digest = hashlib.sha256((ROOT / "LICENSE").read_bytes()).hexdigest()
        self.assertEqual(digest, "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30")
        notice = (ROOT / "NOTICE").read_text("utf8")
        for project in ("ggml", "Strata", "PolyStrata"):
            path = "notices/" + project + ".txt"
            self.assertIn(path, notice)
            terms = (ROOT / path).read_text("utf8")
            self.assertIn("Permission is hereby granted", terms)
            for line in terms.splitlines():
                if line.startswith("Copyright"):
                    self.assertIn(line, notice)

    def test_bundled_sources(self):
        base = ROOT / "src/muse/vendor"
        entries = (base / "SHA256SUMS").read_text("utf8").splitlines()
        self.assertEqual(len(entries), 8)
        for entry in entries:
            digest, name = entry.split()
            self.assertEqual(hashlib.sha256((base / name).read_bytes()).hexdigest(), digest.lower(), name)
        for name in ("src/muse/merge80.cuh", "server/muse_codec.py", "server/qwen4_text.py"):
            self.assertTrue((ROOT / name).is_file(), name)

    def test_source_package(self):
        for relative in ("src/muse/target.csv", "server/pipe2_server.py",
                         "server/pipe2_muse.py", "src/muse/CMakeLists.txt", "THIRD_PARTY.md"):
            self.assertTrue((ROOT / relative).is_file(), relative)
        for base in ("src", "server", "tools"):
            for path in (ROOT / base).rglob("*"):
                if path.is_file():
                    self.assertNotIn(path.suffix.lower(), {
                        ".gguf", ".safetensors", ".dll", ".exe", ".obj",
                        ".pem", ".key", ".bin", ".log", ".pdb", ".lib"
                    }, str(path))


if __name__ == "__main__":
    unittest.main()
