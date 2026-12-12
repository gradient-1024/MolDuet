# Batch sampling

The final EMA in `MolDuet_weights.zip` supports both
`scripts/infer_pair.py` and `python -m molduet.batch_generate`.
Both use the same 100-step sampler, condition/replicate RNG rule, final endpoint
prediction and restoration to the original pocket coordinate frames.

Run from the repository root in the generation environment:

```bash
python scripts/fetch_assets.py --asset MolDuet_weights.zip --asset A100_inputs.zip --asset R10_inputs.zip --extract
python scripts/build_sampling_requests.py --dataset DP-M --output runs/requests_A100.json
python scripts/build_sampling_requests.py --dataset DP-E --output runs/requests_R10.json
python scripts/run_python.py -m molduet.batch_generate --requests runs/requests_A100.json --output results/generated/A100 --validate-only
python scripts/run_python.py -m molduet.batch_generate --requests runs/requests_A100.json --output results/generated/A100 --device cuda:0
python scripts/run_python.py -m molduet.batch_generate --requests runs/requests_R10.json --output results/generated/R10 --device cuda:0
```

The request builder uses 20 attempts for each DP-M pair (2,000 total), or
32 for each DP-E pair (320 total). It preserves the benchmark condition IDs:
`endpoint_A__endpoint_B__N<atom_count>` for DP-M and `R10_pair_XX` for DP-E.
The seed is the checkpoint's `common_eval_seed` (202609260). Optional
`--pair` and `--samples-per-pair` select an explicitly sized run.
Use a new request-list path when changing the requested population.

A request is an object in a JSON array with the following required fields:

| Field | Definition |
|---|---|
| `request_id` | Unique output-directory name, using letters, digits, underscore, dot or hyphen |
| `condition_id` | Conditioning identifier used in the sampling RNG rule |
| `replicate` | Nonnegative replicate index within that condition |
| `atom_count` | Positive atom count matching the input tensor |
| `input_path` | Forward-slash relative path under `--input-root` (repository root by default) |
| `input_sha256` | SHA256 of the complete input tensor file |

The list may also carry `pair` for the benchmark pair index.
A condition/replicate combination occurs once per list. Input digests, atom
counts, checkpoint configuration, model behavior and final EMA stage are checked
before sampling. `--validate-only` performs this preflight without generation.
Inference needs model state and configuration; optimizer, training RNG and
training-world metadata are used by the training resume interface.

For two GPUs, start the same command twice with `--workers 2 --rank 0 --device
cuda:0` and `--workers 2 --rank 1 --device cuda:1`, using the same request list
and output directory. Worker assignment is request index modulo worker count;
it does not change the condition-specific RNG stream. `--device cpu` is also
supported.

Each attempt retains its request, raw tensors, probability arrays, decoding
status and decoded branch binaries when available. Re-running an unchanged
command skips completed attempts and can recover decoding from a committed
`raw.pt`. It never silently repeats an attempt whose raw result is missing.
Creating `STOP` in the output directory stops dispatch of new attempts.

Write-only/No-pooling use the same request interface with `scripts/run_python.py --ablation Write-only`
or `--ablation No-pooling` and `-m molduet_abl.batch_generate`. Supply the matching
final ablation EMA explicitly with `--checkpoint`. Select the corresponding
request IDs using the request builder's `--model Write-only` or `--model No-pooling`.

End-fusion uses `--ablation End-fusion -m latefusion.batch_generate` with its final EMA and
request IDs built with `--model End-fusion`.

Decoded structures enter the coordinate-preserving preparation and scoring
commands in [installation](INSTALLATION.md#evaluation-runtime), with method
routes and fixed receptor/seed assignments defined in [Dock routes](DOCK_ROUTES.md).

Paper-facing terminology and stable data identifiers are listed in
[nomenclature](NOMENCLATURE.md).
