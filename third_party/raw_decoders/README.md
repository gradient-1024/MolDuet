# Molecular reconstruction routines

These CPU routines reconstruct molecular graphs from the saved atom, bond and
coordinate predictions.

- `dualdiff_reconstruct.py`: coordinate-based reconstruction routine from
  [DualDiff](https://github.com/zhouxiangxin1998/DualDiff).
- `fusediff_reconstruct.py`: reconstruction routine from the formal
  [FuseDiff](https://github.com/SYSUWuJL/FuseDiff) source snapshot. The released
  data supply predicted edges to its active reconstruction and official repair
  functions. The optional EDM bond-predictor mode raises an explicit exception.

Both source files retain their original liGAN-derived GPL-2.0 notices and link
to [liGAN](https://github.com/mattragoza/liGAN). The GPL-2.0 text and the parent
repositories' Apache-2.0 (DualDiff) and MIT (FuseDiff) notices are included here.
The parent notices do not replace the individual reconstruction files' notices.

[`evaluation/raw_outputs.py`](../../evaluation/raw_outputs.py) defines the node
vocabularies and decoding policies. The command-line entry point is
[`scripts/decode_raw_outputs.py`](../../scripts/decode_raw_outputs.py):

- The default `--decoder-version current` selects DualDiff V3 and the published
  native decoders for FuseDiff and the FLOWR-family methods.
- DualDiff V3 uses Linux, RDKit 2024.03.4 and OpenBabel library 3.1.0. Its wrapper
  applies the official evaluator's specific N(4) valence rule: set the identified
  nitrogen's formal charge to +1, then sanitize again. It returns the molecular
  objects in the two receptor frames and preserves double-precision coordinates.
- `--decoder-version legacy` explicitly selects the DualDiff native archive's
  policy, with RDKit 2025.03.6 and `openbabel-wheel==3.1.1.22` on Linux.
- Chemical eligibility requires a nonempty, sanitized, connected molecular
  graph. Stereo observations are reported separately by `assess_molecule`.

See [`docs/RAW_OUTPUTS.md`](../../docs/RAW_OUTPUTS.md) for the pinned environments,
download commands, tensor fields and Python API. Baseline model generation uses
the upstream repositories and their model weights.
