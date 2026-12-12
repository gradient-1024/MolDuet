"""Encode the fixed full-length or functional-domain protein sequences."""
import argparse, importlib.metadata, json
from pathlib import Path
import numpy as np
FEATURE_WIDTH = 2560
PRECISION_PROFILE = 'bf16_fp32_final_ln'
REPOSITORY = Path(__file__).resolve().parents[2]

def package_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None

def configure_torch_runtime():
    """Pin the actual kernels, not only the model's attention config field."""
    import torch
    from esm.models.esmc import layers
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    layers.XFORMERS_INSTALLED = False
    layers.FLASH_ATTN_INSTALLED = False
    layers.FLASH_ATTN_ROTARY_INSTALLED = False

def place_encoder(model, device_names):
    """Place whole residual blocks; transfer activation AND mask at boundaries."""
    import torch
    devices = [torch.device(d.strip()) for d in device_names.split(',')]
    if not 1 <= len(devices) <= 2 or len(set(map(str, devices))) != len(devices):
        raise ValueError('Use one device or two distinct devices')

    def move_tree(obj, device):
        if isinstance(obj, torch.Tensor):
            return obj.to(device)
        if isinstance(obj, tuple):
            return tuple((move_tree(v, device) for v in obj))
        if isinstance(obj, list):
            return [move_tree(v, device) for v in obj]
        if isinstance(obj, dict):
            return {k: move_tree(v, device) for k, v in obj.items()}
        return obj
    placement = {'embed': str(devices[0]), 'transformer.norm': str(devices[-1])}
    model.embed.to(devices[0])
    count = len(model.transformer.blocks)
    for i, block in enumerate(model.transformer.blocks):
        device = devices[min(i * len(devices) // count, len(devices) - 1)]
        block.to(device)
        placement[f'transformer.blocks.{i}'] = str(device)

        def transfer(_module, args, kwargs, target=device):
            return (move_tree(args, target), move_tree(kwargs, target))
        block.register_forward_pre_hook(transfer, with_kwargs=True)
    model.transformer.norm.to(devices[-1])
    return (devices[0], placement)

def load_encoder(model_dir, devices, precision_profile=PRECISION_PROFILE):
    import torch
    from esm.models.esmc.model import EsmcModel
    from esm.models.esmc.tokenizer import EsmcTokenizer
    if package_version('esm') != '3.4.1':
        raise RuntimeError('Use the pinned native esm==3.4.1 encoder environment')
    configure_torch_runtime()
    if precision_profile == PRECISION_PROFILE:
        from esm.models.esmc.layers import EsmcRotaryEmbedding
        EsmcRotaryEmbedding._apply = torch.nn.Module._apply
    torch.set_grad_enabled(False)
    model = EsmcModel.from_pretrained(str(model_dir), device='cpu', dtype=torch.float32, attn_implementation='sdpa', local_files_only=True).eval()
    if model.config.hidden_size != FEATURE_WIDTH or len(model.transformer.blocks) != 80:
        raise RuntimeError('Loaded model is not the expected ESMC-6B architecture')
    if any((p.dtype != torch.float32 for p in model.parameters())):
        raise RuntimeError('Construct the encoder from FP32 parameters before BF16 casting')
    tokenizer = EsmcTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    input_device, placement = place_encoder(model, devices)
    model._precision_profile = precision_profile
    if precision_profile == PRECISION_PROFILE:
        model.to(dtype=torch.bfloat16)
        norm = model.transformer.norm

        def fp32_final_norm(module, values):
            import torch.nn.functional as F
            with torch.autocast(device_type=values.device.type, enabled=False):
                return F.layer_norm(values.float(), module.normalized_shape, module.weight.float(), module.bias.float() if module.bias is not None else None, module.eps)
        import types
        norm.forward = types.MethodType(fp32_final_norm, norm)
    return (model, tokenizer, input_device, placement)

def run_encoder(model, tokenizer, input_device, sequence):
    import torch
    ids = tokenizer(sequence, return_tensors='pt', add_special_tokens=True)['input_ids']
    if ids.shape != (1,len(sequence)+2) or int(ids[0,0]) != 0 or int(ids[0,-1]) != 2:
        raise RuntimeError('Unexpected residue/BOS/EOS tokenization')
    with torch.inference_mode(), torch.autocast(input_device.type, dtype=torch.bfloat16):
        out = model(input_ids=ids.to(input_device), sequence_id=torch.zeros_like(ids).to(input_device),
                    output_hidden_states=False, output_attentions=False, compute_sae=False, return_dict=True)
    return out.last_hidden_state[0].detach().float().cpu().numpy()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--proteins', type=Path, default=REPOSITORY/'data/lamgen/protein_inputs.json')
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--devices', default='cuda:0,cuda:1')
    p.add_argument('--output', type=Path, required=True)
    a=p.parse_args(); entries=json.loads(a.proteins.read_text())['entries']
    ids=[x['id'] for x in entries]
    if len(set(ids)) != len(ids): raise ValueError('Duplicate protein inputs')
    for e in entries:
        if not e['sequence'] or len(e['sequence']) != e['length'] or e['length'] > 1536:
            raise ValueError('Invalid full-length or domain-cropped sequence')
    if a.output.exists() and any(a.output.iterdir()): p.error('Use a new output directory')
    a.output.mkdir(parents=True, exist_ok=True)
    model,tokenizer,device,_=load_encoder(a.weights,a.devices)
    for e in entries:
        features=run_encoder(model,tokenizer,device,e['sequence'])
        if features.shape != (e['length']+2,2560) or not np.isfinite(features).all():
            raise RuntimeError('Invalid encoder output')
        np.save(a.output/(e['id']+'.npy'),features,allow_pickle=False)
        print(e['id'],features.shape,flush=True)

if __name__ == '__main__': main()
