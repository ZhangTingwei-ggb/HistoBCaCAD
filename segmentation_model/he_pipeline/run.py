import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import os
import subprocess
import sys
import traceback

import torch

from .common import read_config, resolve, save_json


def main():
    parser = argparse.ArgumentParser(description='HE/IHC CSWin-L/UPerHead training and WSI inference')
    parser.add_argument('--config', required=True)
    parser.add_argument('--stage', choices=['all', 'validate', 'train', 'infer'], default='all')
    parser.add_argument('--wsi', help='Use a different HE/IHC WSI for --stage infer')
    parser.add_argument('--checkpoint', help='Use an existing model checkpoint for --stage infer')
    parser.add_argument('--output-dir', help='Override config run_dir; must be a new directory')
    args = parser.parse_args()
    config = read_config(args.config)
    if any((args.wsi, args.checkpoint, args.output_dir)) and args.stage != 'infer':
        parser.error('--wsi, --checkpoint and --output-dir can only be used with --stage infer')
    if args.wsi:
        config['demo_wsi'] = args.wsi
    if args.checkpoint:
        config.setdefault('inference', {})['checkpoint'] = args.checkpoint
    if args.output_dir:
        if not args.checkpoint:
            config.setdefault('inference', {}).setdefault(
                'checkpoint', str(resolve(config['run_dir']) / 'training/best.pt'))
        config['run_dir'] = args.output_dir
    output = resolve(config['run_dir'])
    output.mkdir(parents=True, exist_ok=True)
    saved_config = output / 'config.json'
    if saved_config.exists() and json.loads(saved_config.read_text()) != config:
        raise ValueError('Run directory already contains another configuration; choose a new run_dir')
    save_json(output / 'config.json', config)
    save_json(output / 'status.json', {'status': 'running', 'stage': args.stage, 'pid': os.getpid(),
                                       'updated_at': datetime.now(timezone.utc).isoformat()})
    versions = {name: importlib.metadata.version(name) for name in
                ['torch', 'torchvision', 'numpy', 'mmcv', 'timm', 'einops', 'openslide-python', 'rasterio', 'shapely']}
    save_json(output / 'environment.json', {'python': sys.version, 'packages': versions, 'cuda': torch.version.cuda})
    try:
        if args.stage == 'all':
            # Separate processes release the large optimizer and CUDA allocator
            # before whole-slide inference without affecting other GPU jobs.
            for stage in ('train', 'infer'):
                subprocess.run([sys.executable, '-m', 'he_pipeline.run', '--config', str(resolve(args.config)),
                                '--stage', stage], check=True)
            save_json(output / 'summary.json', {'status': 'completed', 'input_modality': config['input_modality'],
                                               'training': json.loads((output / 'training/result.json').read_text()),
                                               'wsi': json.loads((output / 'wsi_demo/report.json').read_text()),
                                               'wsi_validation': json.loads((output / 'wsi_demo/validation.json').read_text())})
        elif args.stage == 'validate':
            from .data import validate_dataset
            _, _, validation = validate_dataset(config['data'], config['classes'], config['input_modality'])
            save_json(output / 'data_validation.json', validation)
            print(json.dumps(validation, ensure_ascii=False, indent=2))
        elif args.stage == 'train':
            from .train import train
            train(config)
        else:
            from .predict_wsi import infer
            infer(config)
    except Exception:
        save_json(output / 'failure.json', {'stage': args.stage, 'traceback': traceback.format_exc()})
        save_json(output / 'status.json', {'status': 'failed', 'stage': args.stage,
                                           'updated_at': datetime.now(timezone.utc).isoformat()})
        raise
    # Clear only this runner's own previous failure, after a successful retry.
    failure = output / 'failure.json'
    if failure.exists():
        failure.unlink()
    save_json(output / 'status.json', {'status': 'completed', 'stage': args.stage,
                                       'updated_at': datetime.now(timezone.utc).isoformat()})
    print(f'{config["input_modality"]} {args.stage} complete: {output}', flush=True)


if __name__ == '__main__':
    main()
