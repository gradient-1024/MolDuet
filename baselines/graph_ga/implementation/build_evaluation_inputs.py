"""Copy the frozen DP-E receptor/reference assets without running preparation."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil


def build(source_manifest, output):
    source_manifest, output = Path(source_manifest).resolve(), Path(output).resolve()
    manifest = json.loads(source_manifest.read_text())
    tasks = [copy.deepcopy(t) for t in manifest["tasks"] if t["dataset"] == "R10"]
    assert len(tasks) == 320
    targets = {t for task in tasks for t in task["receptors"]}
    assert len(targets) == 20
    for task in tasks:
        task["id"] = f"GraphGA__R10_p{task['pair']:03d}_r{task['replicate']:03d}"
        task.pop("input_adapted", None)
        task.pop("input_regime", None)
        task.pop("comparator_requested_atoms", None)
    for target in targets:
        for name in [manifest["receptors"][target]["pdbqt"], manifest["references"][target]["receipt"]]:
            src, dst = source_manifest.parent / name, output / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists():
                assert dst.read_bytes() == src.read_bytes(), "existing frozen asset differs"
            else:
                shutil.copyfile(src, dst)
    keep = ("rdkit", "meeko", "vina", "box_size", "exhaustiveness", "n_poses", "cpu_per_dock", "initializer", "failure_resampling", "references")
    protocol = {key: manifest["protocol"][key] for key in keep}
    protocol.update(initialization_identity="one complete pre-scoring fixed Graph-GA identity for both receptors",
                    selection="final evolved candidate identities frozen before independent evaluation with DP-E final seeds")
    result = dict(schema_version=1, model="Graph-GA", dataset="R10", tasks=tasks,
                  receptors={t: manifest["receptors"][t] for t in sorted(targets)},
                  references={t: manifest["references"][t] for t in sorted(targets)}, protocol=protocol,
                  frozen_source_manifest_sha256=hashlib.sha256(source_manifest.read_bytes()).hexdigest())
    dest = output / "evaluation_manifest.json"
    if dest.exists():
        assert json.loads(dest.read_text()) == result
    else:
        dest.write_text(json.dumps(result, indent=2) + "\n")
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(build(args.source_manifest, args.output))
