"""LaMGen autoregressive sampling and SMILES/torsion reconstruction.

The official architecture, tokenizer and torsion functions are loaded from an
external checkout. Model parameters are supplied with --checkpoint.
"""
from __future__ import annotations
import argparse, ast, json, os, random, re, sys
from pathlib import Path

PREFIX = '<|beginoftext|> <|mask:0|> <|mask:0|>'
EOS = '<|endofmask|>'
MAX_NEW_TOKENS = 195
PRIMARY_CONFIG = dict(architectures=['GPT2LMHeadModel'], model_type='GPT2LMHeadModel', vocab_size=836, n_positions=1800, n_ctx=380, n_embd=768, n_layer=12, n_head=8, task_specific_params={'text-generation': {'do_sample': True, 'max_length': 500}})
SAMPLING = dict(prefix=PREFIX, max_new_tokens=MAX_NEW_TOKENS, temperature=1.0, top_k=None, top_p=None, precision='float32', batch_size=1, pair_padding='zero-pad-both-to-max-length', native_pocket_pose=False)
SAFE_ID = re.compile('^[A-Za-z0-9][A-Za-z0-9_.-]{0,119}$')

class ArtifactIntegrityError(RuntimeError):
    """Serialization/readback failure is infrastructure, not model invalidity."""

def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w', encoding='utf-8', newline='\n') as f:
        json.dump(value, f, ensure_ascii=True, sort_keys=True, indent=2, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)

def check_attention_budget(length_a, length_b, prompt_length=3, interaction_positions=1800, molecule_positions=200):
    max_mol_input = prompt_length + MAX_NEW_TOKENS - 1
    if min(length_a, length_b) <= 0:
        raise ValueError('Empty protein embedding')
    if max_mol_input > molecule_positions:
        raise ValueError('Molecular autoregressive context exceeds pretrained position limit')
    required = max(length_a, length_b) + max_mol_input
    if required > interaction_positions:
        raise ValueError(f'Interaction attention requires {required} positions > {interaction_positions}; apply the frozen scientific sequence rule, never silently truncate')
    return required

def read_official_config(root: Path):
    tree = ast.parse((root / 'scripts/train_triple.py').read_text(encoding='utf-8'))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any((isinstance(t, ast.Name) and t.id == 'Ada_config' for t in node.targets)):
            if not isinstance(node.value, ast.Call) or getattr(node.value.func, 'id', None) != 'GPT2Config':
                break
            config = {item.arg: ast.literal_eval(item.value) for item in node.value.keywords}
            if config != PRIMARY_CONFIG:
                raise ValueError(f'Unsupported official Ada_config: {config!r}')
            return config
    raise ValueError('Cannot verify official Ada_config')

def normalize_checkpoint(state):
    if not isinstance(state, dict) or not state:
        raise ValueError('Expected the official flat dual checkpoint state dict')
    normalized = {}
    for key, value in state.items():
        if not isinstance(key, str):
            raise ValueError('Checkpoint key must be a string')
        dest = key[7:] if key.startswith('module.') else key
        if dest in normalized:
            raise ValueError(f'Checkpoint key collision: {dest}')
        normalized[dest] = value
    return normalized

def validate_official_tokenizer(tokenizer, vocab_file: Path, model_vocab_size: int):
    """Verify actual logit IDs, preserving the upstream trailing empty line.

    The frozen CSV has 837 entries: nonempty tokens 0..835 and an empty string
    at 836. BertTokenizer counts that final blank line in vocab_size, although
    the official 836-output model can never generate it. Neither resize the
    model nor remove/mask logits to reconcile these different counts.
    """
    lines = vocab_file.read_text(encoding='utf-8').splitlines()
    if len(lines) != 837 or lines[-1] != '' or (not all(lines[:-1])) or (len(set(lines)) != len(lines)):
        raise ValueError('Unexpected official vocabulary blank-line structure')
    expected = {token: index for index, token in enumerate(lines)}
    if tokenizer.get_vocab() != expected or tokenizer.get_added_vocab():
        raise ValueError('Official tokenizer full token-to-ID mapping changed')
    if model_vocab_size != 836:
        raise ValueError('Official model output vocabulary dimension changed')
    sampleable = tokenizer.convert_ids_to_tokens(list(range(model_vocab_size)))
    if sampleable != lines[:model_vocab_size]:
        raise ValueError('Official tokenizer sampleable ID-to-token mapping changed')
    if tokenizer.convert_tokens_to_ids(sampleable) != list(range(model_vocab_size)):
        raise ValueError('Official tokenizer sampleable token IDs do not roundtrip')
    prompt = tokenizer.encode(PREFIX, add_special_tokens=False)
    eos = tokenizer.encode(EOS, add_special_tokens=False)
    if prompt != [828, 830, 830] or eos != [829] or tokenizer.unk_token_id != 824:
        raise ValueError('Prefix/EOS tokenizer mismatch')
    return {'dictionary_entries': len(expected), 'model_output_dimension': model_vocab_size, 'unreachable_empty_token_id': 836, 'prompt_token_ids': prompt, 'eos_token_ids': eos}

def load_model(root: Path, checkpoint: Path, device: str):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import torch
    import transformers
    from transformers import GPT2Config
    if transformers.__version__ != '4.24.0':
        raise RuntimeError('This official attention implementation requires frozen transformers==4.24.0')
    config = read_official_config(root)
    sys.path.insert(0, str(root))
    from model.lamgen_model import LaMGen_dual
    from model import lamgen_model as official_module
    from utils.bert_tokenizer import ExpressionBertTokenizer
    from unittest.mock import patch
    base_config = GPT2Config.from_json_file(str(root / 'Pretrained_model/config.json'))
    base_expected = {'vocab_size': 836, 'n_positions': 200, 'n_embd': 768, 'n_layer': 12, 'n_head': 8}
    if any((getattr(base_config, key) != value for key, value in base_expected.items())):
        raise RuntimeError('Molecular pretrained architecture configuration changed')
    with patch.object(official_module.GPT2LMHeadModel, 'from_pretrained', side_effect=lambda *a, **kw: official_module.GPT2LMHeadModel(base_config)) as factory:
        model = LaMGen_dual(pretrain_path=str(root / 'Pretrained_model'), config=GPT2Config(**config))
        if factory.call_count != 1:
            raise RuntimeError('Unexpected official molecular-backbone construction')
    state = normalize_checkpoint(torch.load(checkpoint, map_location='cpu', weights_only=True))
    expected = model.state_dict()
    if set(state) != set(expected):
        raise RuntimeError(f'Checkpoint key mismatch: missing={sorted(set(expected) - set(state))}; unexpected={sorted(set(state) - set(expected))}')
    for key, expected_tensor in expected.items():
        value = state[key]
        if not torch.is_tensor(value) or value.shape != expected_tensor.shape:
            raise RuntimeError(f'Checkpoint shape mismatch: {key}')
        if value.is_floating_point() and (not torch.isfinite(value).all()):
            raise RuntimeError(f'Checkpoint contains non-finite values: {key}')
    model.load_state_dict(state, strict=True)
    if not set(dict(model.named_parameters())).issubset(state):
        raise RuntimeError('A learned model parameter is not covered by the dual checkpoint')
    for key, actual in model.state_dict().items():
        if not torch.equal(actual, state[key]):
            raise RuntimeError(f'Checkpoint tensor was not restored exactly (possibly tied-key conflict): {key}')
    del state, expected
    model.to(dtype=torch.float32, device=device).eval()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    tokenizer = ExpressionBertTokenizer(vocab_file=str(root / 'data/torsion_voc.csv'))
    validate_official_tokenizer(tokenizer, root / 'data/torsion_voc.csv', model.lm_head.out_features)
    return (model, tokenizer)

def deterministic_seed(seed):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def sample_attempt(model, tokenizer, protein_a, protein_b, seed, device, partial_path):
    import numpy as np
    import torch
    deterministic_seed(seed)
    prompt = tokenizer.encode(PREFIX, add_special_tokens=False)
    eos = tokenizer.encode(EOS, add_special_tokens=False)[0]
    limit = int(model.CrossSelfAttention.bias.shape[-1])
    check_attention_budget(len(protein_a), len(protein_b), len(prompt), limit, model.mol_model.config.n_positions)
    length = max(len(protein_a), len(protein_b))
    a = np.pad(protein_a, ((0, length - len(protein_a)), (0, 0)), mode='constant')
    b = np.pad(protein_b, ((0, length - len(protein_b)), (0, 0)), mode='constant')
    a = torch.as_tensor(a, dtype=torch.float32, device=device).unsqueeze(0)
    b = torch.as_tensor(b, dtype=torch.float32, device=device).unsqueeze(0)
    inputs = torch.tensor([prompt], dtype=torch.long, device=device)
    generator = torch.Generator(device=device).manual_seed(seed)
    sampled = []
    with torch.inference_mode():
        for step in range(MAX_NEW_TOKENS):
            logits = model(inputs, a, b).logits[:, -1, :]
            if not torch.isfinite(logits).all():
                raise RuntimeError('Non-finite model logits')
            token = int(torch.multinomial(torch.softmax(logits, dim=-1), 1, generator=generator).item())
            sampled.append(token)
            write_json(partial_path, {'seed': seed, 'prompt_token_ids': prompt, 'sampled_token_ids': sampled, 'last_step': step})
            if token == eos:
                break
            inputs = torch.cat((inputs, torch.tensor([[token]], device=device)), dim=1)
    strings = tokenizer.convert_ids_to_tokens(sampled)
    content = strings[:strings.index(EOS)] if EOS in strings else strings
    return {'prompt_token_ids': prompt, 'sampled_token_ids': sampled, 'sampled_tokens': strings, 'eos_reached': bool(sampled and sampled[-1] == eos), 'stop_reason': 'eos' if sampled and sampled[-1] == eos else 'token_budget', 'decoded_token_text': ' '.join(content), 'sampling': SAMPLING}

def canonical_identity(mol):
    from rdkit import Chem
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)

def decode_attempt(raw, seed: int, root: Path, directory: Path):
    import numpy as np
    from rdkit import Chem
    from rdkit.Chem import AllChem
    sys.path.insert(0, str(root))
    from utils.smi_torsion_2_molobj import get_torsion_angles, apply_changes
    result = {'graph_valid': False, 'conformer_valid': False, 'native_pocket_pose': False, 'pose_semantics': 'one free conformer, no pocket-relative A/B poses', 'decoder': 'official_torsion_order_zero_padding_seeded_embedding', 'decoder_seed': seed, 'generation_stop_reason': raw['stop_reason']}
    try:
        text = raw['decoded_token_text']
        if text.count('GEO') != 1:
            raise ValueError('expected_exactly_one_GEO_separator')
        smiles_text, torsion_text = text.split('GEO')
        smiles_text = smiles_text.replace(' ', '')
        result['generated_smiles'] = smiles_text
        mol = Chem.MolFromSmiles(smiles_text)
        if mol is None or mol.GetNumAtoms() == 0:
            raise ValueError('smiles_parse_failed')
        result.update(canonical_isomeric_smiles=canonical_identity(mol), atom_count=mol.GetNumAtoms(), bond_count=mol.GetNumBonds(), fragment_count=len(Chem.GetMolFrags(mol)))
        try:
            (directory / 'graph.rdkit.bin').write_bytes(mol.ToBinary())
            graph_readback = Chem.Mol((directory / 'graph.rdkit.bin').read_bytes())
            if graph_readback is None or canonical_identity(graph_readback) != result['canonical_isomeric_smiles']:
                raise ArtifactIntegrityError('graph_binary_roundtrip_failed')
        except OSError:
            raise
        except Exception as exc:
            raise ArtifactIntegrityError('graph_binary_roundtrip_failed') from exc
        result['graph_valid'] = True
        values = np.array(torsion_text.split(' ')[1:]).astype(np.float64)
        if not np.isfinite(values).all():
            raise ValueError('nonfinite_torsion')
        torsions = get_torsion_angles(mol)
        result.update(predicted_torsions=values.tolist(), official_torsion_atoms=[list(x) for x in torsions], predicted_torsion_count=len(values), required_torsion_count=len(torsions), ignored_surplus_torsions=max(0, len(values) - len(torsions)))
        values = values.tolist()
        result['padded_zero_torsions'] = max(0, len(torsions) - len(values))
        values += [0.0] * max(0, len(torsions) - len(values))
        AllChem.EmbedMultipleConfs(mol, numConfs=1, randomSeed=seed)
        if mol.GetNumConformers() != 1:
            raise ValueError('rdkit_embedding_failed')
        conformer = apply_changes(mol, values[:len(torsions)], torsions, 0) if torsions else Chem.Mol(mol)
        xyz = np.asarray(conformer.GetConformer().GetPositions())
        if not np.isfinite(xyz).all():
            raise ValueError('nonfinite_coordinates')
        identity = canonical_identity(conformer)
        if identity != result['canonical_isomeric_smiles']:
            raise ValueError('graph_identity_changed_during_torsion_decode')
        try:
            np.save(directory / 'free_conformer_coordinates.npy', xyz, allow_pickle=False)
            binary = conformer.ToBinary(Chem.PropertyPickleOptions.CoordsAsDouble)
            (directory / 'free_conformer.rdkit.bin').write_bytes(binary)
            binary_readback = Chem.Mol((directory / 'free_conformer.rdkit.bin').read_bytes())
            coordinates_readback = np.load(directory / 'free_conformer_coordinates.npy', allow_pickle=False)
            if binary_readback is None or canonical_identity(binary_readback) != identity or binary_readback.GetNumConformers() != 1 or (not np.array_equal(binary_readback.GetConformer().GetPositions(), xyz)) or (not np.array_equal(coordinates_readback, xyz)):
                raise ArtifactIntegrityError('conformer_binary_roundtrip_failed')
        except OSError:
            raise
        except Exception as exc:
            raise ArtifactIntegrityError('conformer_binary_roundtrip_failed') from exc
        result.update(conformer_valid=True, status='decoded')
    except ArtifactIntegrityError:
        raise
    except (ValueError, RuntimeError, IndexError, TypeError) as exc:
        result.update(status='decode_failed', failure_type=type(exc).__name__, failure_reason=str(exc))
        return result
    return result

REPOSITORY = Path(__file__).resolve().parents[2]

def read_manifest(path):
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    rows = data['attempts']
    ids = [r['attempt_id'] for r in rows]
    if not rows or len(ids) != len(set(ids)) or any(not SAFE_ID.fullmatch(x) for x in ids):
        raise ValueError('Attempt IDs must be safe and unique')
    seeds = [r['seed'] for r in rows]
    if len(seeds) != len(set(seeds)) or any(type(x) is not int or not 0 <= x < 2**31 for x in seeds):
        raise ValueError('Use unique integer generation seeds in [0, 2**31)')
    for r in rows:
        for side in ('a', 'b'):
            if not SAFE_ID.fullmatch(r['embedding_id_'+side]):
                raise ValueError('Unsafe protein-input identifier')
            shape = r['encoding_shape_'+side]
            if len(shape) != 2 or shape[1] != 2560:
                raise ValueError('Expected [residues + 2, 2560] embeddings')
        check_attention_budget(r['encoding_shape_a'][0], r['encoding_shape_b'][0])
    return data

def load_embedding(path, shape):
    import numpy as np
    array = np.load(path, allow_pickle=False)
    if list(array.shape) != shape or array.dtype.kind != 'f' or not np.isfinite(array).all():
        raise ValueError(f'Invalid embedding shape, dtype or values: {path}')
    return array.astype(np.float32, copy=False)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, default=REPOSITORY/'data/lamgen/generation.json')
    p.add_argument('--embeddings', type=Path, required=True)
    p.add_argument('--official-root', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--shards', type=int, default=1)
    p.add_argument('--shard-index', type=int, default=0)
    p.add_argument('--limit', type=int)
    p.add_argument('--validate-only', action='store_true')
    a = p.parse_args()
    from rdkit import rdBase
    if rdBase.rdkitVersion != '2024.03.4':
        raise RuntimeError('Use RDKit 2024.03.4')
    if a.shards < 1 or not 0 <= a.shard_index < a.shards or (a.limit is not None and a.limit <= 0):
        p.error('Invalid shard or limit')
    rows = read_manifest(a.manifest)['attempts'][a.shard_index::a.shards]
    if a.limit is not None: rows = rows[:a.limit]
    embeddings = {}
    for r in rows:
        for side in ('a','b'):
            name = r['embedding_id_'+side]
            if name not in embeddings:
                embeddings[name] = load_embedding(a.embeddings/(name+'.npy'), r['encoding_shape_'+side])
            if list(embeddings[name].shape) != r['encoding_shape_'+side]:
                raise ValueError('Conflicting embedding dimensions')
    read_official_config(a.official_root)
    if not a.checkpoint.is_file(): raise FileNotFoundError(a.checkpoint)
    if a.validate_only:
        print(f'{len(rows)} attempts; {len(embeddings)} protein inputs')
        return
    model, tokenizer = load_model(a.official_root.resolve(), a.checkpoint, a.device)
    for r in rows:
        dest = a.output/'attempts'/r['attempt_id']
        if (dest/'raw.json').is_file() and (dest/'result.json').is_file():
            previous = json.loads((dest/'raw.json').read_text())
            if previous['attempt'] != r: raise ValueError('Output belongs to another request')
            continue
        if dest.exists() and any(dest.iterdir()):
            raise RuntimeError(f'Incomplete output at {dest}; choose a separate output directory')
        dest.mkdir(parents=True, exist_ok=True)
        raw = sample_attempt(model, tokenizer, embeddings[r['embedding_id_a']], embeddings[r['embedding_id_b']],
                             r['seed'], a.device, dest/'tokens.partial')
        raw['attempt'] = r
        write_json(dest/'raw.json', raw)
        result = decode_attempt(raw, r['seed'], a.official_root.resolve(), dest)
        write_json(dest/'result.json', result)
        (dest/'tokens.partial').unlink(missing_ok=True)
        print(r['attempt_id'], result['status'], flush=True)

if __name__ == '__main__': main()
