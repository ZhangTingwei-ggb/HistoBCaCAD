import hashlib
import json
import math
from pathlib import Path
import random

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[2]


def resolve(path):
    path = Path(path).expanduser()
    return path if path.is_absolute() else PROJECT / path


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


IHC_CLASSES = ['background', 'DCIS', 'IBC']


def read_config(path):
    config = json.loads(resolve(path).read_text())
    classes = config['classes']
    if config.get('input_modality') == 'IHC':
        if classes != IHC_CLASSES or config.get('ignore_index') is not None:
            raise ValueError('IHC requires background/DCIS/IBC and no ignore label')
        if any(config['training'].get('train_limits', {}).values()):
            raise ValueError('Use every eligible IHC patch in its original split')
        return config
    if config.get('input_modality') != 'HE':
        raise ValueError('This runner accepts H&E tissue images only')
    if classes not in (['other', 'tumor_region'], ['other', 'DCIS', 'IBC']):
        raise ValueError('Use other/tumor_region or other/DCIS/IBC, with 255 reserved for unannotated pixels')
    return config


def configure(seed=20261214, memory_fraction=.5, cpu=False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    if not 0 < memory_fraction <= 1:
        raise ValueError('memory_fraction must be in (0, 1]')
    if torch.cuda.is_available() and not cpu:
        torch.cuda.set_per_process_memory_fraction(memory_fraction, 0)
        torch.cuda.manual_seed_all(seed)
        return torch.device('cuda:0')
    return torch.device('cpu')


def slide_mpp(slide):
    x = float(slide.properties.get('openslide.mpp-x', 0))
    y = float(slide.properties.get('openslide.mpp-y', x))
    if not all(math.isfinite(v) and .05 <= v <= 5 for v in (x, y)):
        raise ValueError('Slide needs verified openslide.mpp-x/y metadata')
    return x, y
