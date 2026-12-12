"""Paper-facing terminology and stable identifiers for the DualPocket benchmark.

Names are resolved before constructing request IDs or selecting scientific data.
Internal identifiers are used for joins, paths and condition-specific RNG streams.
"""

PANEL_NAMES = {'A100': 'DP-M', 'R10': 'DP-E'}
PANEL_FULL_NAMES = {'A100': 'DualPocket-Modelled', 'R10': 'DualPocket-Experimental'}
MODEL_NAMES = {
    'Full': 'MolDuet', 'FuseDiff': 'FuseDiff', 'DualDiff': 'DualDiff',
    'LaMGen': 'LaMGen', 'Graph-GA': 'Graph-GA', 'GraphGA': 'Graph-GA',
    'N1': 'Write-only', 'N2': 'Unadapted', 'N3': 'No-pooling',
    'LateFusion': 'End-fusion', 'SimpleFusion': 'SimpleFusion',
}
METRIC_NAMES = {
    'DHA': 'dual hit', 'DHA_hits': 'dual hits',
    'DHA_all_percent': 'hit rate per attempt',
    'DHA_valid_percent': 'hit rate per valid molecule',
    'StrictDHA': 'strict dual hit',
    'UniqueJointHit': 'qualified dual hit',
    'strain': 'MMFF94s local relaxation energy',
    'strain_per_heavy_atom': 'MMFF94s local relaxation energy per heavy atom',
}


def panel_key(value):
    aliases = {**{v: k for k, v in PANEL_NAMES.items()},
               **{v: k for k, v in PANEL_FULL_NAMES.items()}}
    key = aliases.get(value, value)
    if key not in PANEL_NAMES:
        raise ValueError('Unknown DualPocket panel: ' + value)
    return key


def model_key(value):
    aliases = {v: k for k, v in MODEL_NAMES.items() if k != 'GraphGA'}
    aliases['N4'] = 'LateFusion'
    key = aliases.get(value, value)
    if key not in MODEL_NAMES:
        raise ValueError('Unknown method: ' + value)
    return key


def ablation_directory(value):
    key = model_key(value)
    if key not in {'N1', 'N2', 'N3', 'LateFusion', 'SimpleFusion'}:
        raise ValueError('Not an ablation method: ' + value)
    return 'N4' if key == 'LateFusion' else key
