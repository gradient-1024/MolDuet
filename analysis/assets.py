"""Locate a version-selected asset in the download cache."""
import json
from pathlib import Path


def archive_path(name, root):
    """Use the asset's release tag, falling back to the manifest default.

    The downloader uses the same rule. A repository version can intentionally
    reuse unchanged assets from an earlier release.
    """
    root = Path(root)
    manifest = json.loads((root / "release_assets.json").read_text(encoding="utf-8"))
    matches = [item for item in manifest["assets"] if item["name"] == name]
    if len(matches) != 1:
        raise ValueError(f"Expected one manifest entry for {name}, found {len(matches)}")
    tag = matches[0].get("release_tag", manifest["tag"])
    return root / "downloads" / tag / name
