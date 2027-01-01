#!/usr/bin/env python3
"""KISNnoichigeki (R830): Export official DeepSeek-V4.1-Flash-1017 mtp.* tensors into a DSpark draft GGUF.

R830：公式（非 abliterated）の DeepSeek-V4.1-Flash-1017 の mtp.* を、DSpark の draft gguf に書き出す。
元のモデルと converter は書き換えない（入力 dir は symlink と別の config）。
使い方:
  R830_NATIVE=/path/to/llama.cpp-deepseek41 \\
    python3 deepseek41_dspark_export_official_r830.py OFFICIAL_DIR OUT.gguf [--dry-run]
"""
import argparse
import json
import os
import runpy
import shutil
import sys
from pathlib import Path

NATIVE_ROOT = Path(os.environ.get('R830_NATIVE', './llama.cpp'))
DS_EXPERT_COUNT = 128
DS_ACTIVE_EXPERT_COUNT = 3
MARKOV_ALIASES = {
    'markov_head.embed.weight': 'markov_head.markov_w1.weight',
    'markov_head.head.weight': 'markov_head.markov_w2.weight',
}
COPIED = ('tokenizer.json', 'tokenizer_config.json', 'model.safetensors.index.json')


def stage_input(src, input_dir):
    """symlink every shard; write the draft config (V4 name, draft expert counts, text fields at the root)."""
    input_dir.mkdir(parents=True, exist_ok=True)
    for shard in sorted(src.glob('*.safetensors')):   # GB10 holds only the 5 shards the draft reads
        link = input_dir / shard.name
        if not link.exists():
            link.symlink_to(shard.resolve())
    for name in COPIED:
        if (src / name).exists():
            shutil.copyfile(src / name, input_dir / name)
    # the converter opens every shard the index names: keep only the tensors of the shards present (GB10 holds 5 of 48)
    index = json.loads((src / 'model.safetensors.index.json').read_text())
    present = {p.name for p in src.glob('*.safetensors')}
    index['weight_map'] = {k: v for k, v in index['weight_map'].items() if v in present}
    (input_dir / 'model.safetensors.index.json').write_text(json.dumps(index, indent=1) + '\n')
    config = json.loads((src / 'config.json').read_text())
    assert config['architectures'] == ['DeepseekV41ForCausalLM'], config['architectures']
    params = config.pop('text_config')
    assert params['dspark_n_routed_experts'] == DS_EXPERT_COUNT and params['dspark_num_experts_per_tok'] == DS_ACTIVE_EXPERT_COUNT
    params['n_routed_experts'] = DS_EXPERT_COUNT
    params['num_experts_per_tok'] = DS_ACTIVE_EXPERT_COUNT
    config.pop('vision_config', None)
    root_quant = config.get('quantization_config')
    config.update({k: v for k, v in params.items() if not (k == 'quantization_config' and v is None)})
    if root_quant is not None:
        config['quantization_config'] = root_quant     # keep the official FP8/MXFP4 description for dequantization
    config['architectures'] = ['DeepseekV4ForCausalLM']   # the pinned CLI gates --dspark on the V4 name (same as R71)
    config['model_type'] = 'deepseek_v4'
    (input_dir / 'config.json').write_text(json.dumps(config, sort_keys=True, indent=1) + '\n')
    return input_dir


def run_converter(input_dir, output, dry_run):
    sys.path.insert(0, str(NATIVE_ROOT))
    from conversion.deepseek import DeepseekV4DSparkModel
    original = DeepseekV4DSparkModel._rekey_mtp_tensor_name

    def map_checkpoint_name(name):
        parts = name.split('.', 2)
        if len(parts) == 3 and parts[0] == 'mtp':
            name = '.'.join((parts[0], parts[1], MARKOV_ALIASES.get(parts[2], parts[2])))
        return original(name)

    DeepseekV4DSparkModel._rekey_mtp_tensor_name = staticmethod(map_checkpoint_name)
    # GB10's transformers (5.6.0.dev0) cannot build a config for model_type deepseek_v4 (no max_position_embeddings in the
    # generic fallback), and AutoTokenizer loads the config only to find the tokenizer class, which tokenizer_config.json names
    import transformers
    original_tok = transformers.AutoTokenizer.from_pretrained

    def tokenizer_without_config(*a, **kw):
        kw.setdefault('config', transformers.PretrainedConfig())
        return original_tok(*a, **kw)

    transformers.AutoTokenizer.from_pretrained = tokenizer_without_config
    args = [str(NATIVE_ROOT / 'convert_hf_to_gguf.py'), str(input_dir), '--dspark', '--target-model-dir', str(input_dir),
            '--outtype', 'f16', '--outfile', str(output)]
    if dry_run:
        args.append('--dry-run')
    print('COMMAND=' + json.dumps(args), flush=True)
    sys.argv = args
    runpy.run_path(args[0], run_name='__main__')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('src', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    input_dir = stage_input(a.src, a.output.parent / 'input-r830')
    run_converter(input_dir, a.output, a.dry_run)


if __name__ == '__main__':
    main()
