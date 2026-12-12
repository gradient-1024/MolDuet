"""MolDuet 2.0: shared chemical state and persistent pocket-local features."""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / 'vendor', ROOT / 'vendor/r3', ROOT / 'vendor/r3/design'):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
if os.environ.get('MOLDUET_UPSTREAM'):
    sys.path.insert(0, os.environ['MOLDUET_UPSTREAM'])

VERSION = 'molduet-2.0-b7-pruned-r2'
CHECKPOINT_PURPOSE = 'molduet_b7_pruned_training'
