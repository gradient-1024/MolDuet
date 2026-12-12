"""Isolated, version-bound MolDuet ablation implementation. No import starts work."""
from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = next(p for p in Path(__file__).resolve().parents if (p / 'release_assets.json').is_file())
VENDOR = REPOSITORY / 'vendor' / 'r3'
for path in (VENDOR, VENDOR / 'design', ROOT / 'postprocess'):
    if path.is_dir() and str(path) not in sys.path:
        sys.path.insert(0, str(path))
if os.getenv('MOLDUET_UPSTREAM'):
    sys.path.insert(0, os.environ['MOLDUET_UPSTREAM'])
VERSION = 'molduet_ablation_v2_20260926'
