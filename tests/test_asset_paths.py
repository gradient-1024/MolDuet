"""Regression coverage for mixed-release scientific asset caches."""
import json
from pathlib import Path
import tempfile
import unittest

from analysis.assets import archive_path


class AssetPathTests(unittest.TestCase):
    def test_explicit_asset_release_takes_precedence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "release_assets.json").write_text(json.dumps({
                "tag": "v3", "assets": [
                    {"name": "old.zip", "release_tag": "v2"},
                    {"name": "new.zip"},
                ]}), encoding="utf-8")
            old = root / "downloads/v2/old.zip"
            old.parent.mkdir(parents=True)
            old.write_bytes(b"cached asset")
            self.assertEqual(archive_path("old.zip", root).read_bytes(), b"cached asset")
            self.assertEqual(archive_path("new.zip", root), root / "downloads/v3/new.zip")
            with self.assertRaisesRegex(ValueError, "found 0"):
                archive_path("missing.zip", root)


if __name__ == "__main__":
    unittest.main()
