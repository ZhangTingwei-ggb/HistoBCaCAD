from collections import Counter, defaultdict
import csv
import hashlib
import json
import random

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from .common import resolve, IHC_CLASSES, sha256
from .model import image_tensor


def validate_dataset(root, classes, modality='HE'):
    root = resolve(root)
    description = json.loads((root / 'dataset.json').read_text())
    ihc = modality == 'IHC'
    if description.get('input_modality') != modality or description['classes'] != classes:
        raise ValueError('Dataset modality/classes differ from configuration')
    if ihc:
        if classes != IHC_CLASSES or description.get('ignore_index') is not None or description['label_source'] not in ('doctor_mask_review', 'simulated_review'):
            raise ValueError('Expected reviewed IHC masks with no ignore label')
    elif description.get('ignore_index', 255) != 255:
        raise ValueError('255 must identify unannotated pixels')
    if not ihc and len(classes) == 3 and not description.get('label_source', '').startswith('doctor'):
        raise ValueError('DCIS/IBC training requires doctor region labels; binary masks cannot be relabelled')
    with (root / 'manifest.csv').open(newline='') as source:
        rows = list(csv.DictReader(source))
    groups, hashes, pixels = defaultdict(set), defaultdict(set), defaultdict(Counter)
    identifiers = set()
    for row in rows:
        if row['split'] not in ('train', 'val', 'test') or not row['group_id'].strip():
            raise ValueError('Each example requires a split and case/patient group_id')
        if row.get('input_modality') != modality:
            raise ValueError('Manifest input modality mismatch')
        if ihc and (row['review_status'] != 'labeled' or row['class_id'] not in ('1', '2') or
                    row['image_sha256'] != sha256(root / row['image']) or row['mask_sha256'] != sha256(root / row['mask'])):
            raise ValueError('Unreviewed or changed IHC example')
        if row['sample_id'] in identifiers:
            raise ValueError('Duplicate sample_id in manifest')
        identifiers.add(row['sample_id'])
        with Image.open(root / row['image']) as source:
            rgb = np.array(source.convert('RGB'))
        with Image.open(root / row['mask']) as source:
            if ihc and (source.mode != 'L' or source.format != 'PNG'):
                raise ValueError('Expected single-channel PNG')
            mask = np.array(source)
        if mask.dtype != np.uint8 or mask.ndim != 2 or mask.shape != rgb.shape[:2]:
            raise ValueError(f'Image/mask shape or mask encoding mismatch: {row["sample_id"]}')
        values, counts = np.unique(mask, return_counts=True)
        if ihc and set(values) - {0} != {int(row['class_id'])}:
            raise ValueError('IHC mask requires exactly the declared nonzero subtype')
        if not ihc and not set(values).issubset(set(range(len(classes))) | {255}):
            raise ValueError(f'Unknown mask IDs in {row["sample_id"]}; use raw IDs, not RGB colors or 0/255 binary')
        if (mask == 255).all():
            raise ValueError(f'Example has no annotated pixels: {row["sample_id"]}')
        pixels[row['split']].update({int(k): int(v) for k, v in zip(values, counts)})
        groups[row['split']].add(row['group_id'])
        hashes[hashlib.sha256(rgb.tobytes()).hexdigest()].add(row['split'])
    for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]:
        if groups[a] & groups[b]:
            raise ValueError(f'Case/patient groups overlap between {a} and {b}')
    if any(len(splits) > 1 for splits in hashes.values()):
        raise ValueError('Identical images appear in different splits')
    for split in ('train', 'val', 'test'):
        missing = [classes[i] for i in range(len(classes)) if not pixels[split][i]]
        if missing:
            raise ValueError(f'{split} lacks annotated classes: {missing}')
    return description, rows, {
        'passed': True, 'input_modality': modality, 'samples': dict(Counter(r['split'] for r in rows)),
        'pixel_counts_by_split': {s: dict(p) for s, p in pixels.items()},
        'group_overlap': False, 'identical_images_cross_split': False,
        'patient_identity_confirmed': description.get('patient_identity_confirmed', False),
        'label_source': description['label_source'], 'ignore_index': None if ihc else 255,
    }


def select_rows(rows, limits, seed):
    """Deterministic round robin across cases/slides, independent of model output."""
    selected = []
    for split in ('train', 'val', 'test'):
        buckets = defaultdict(list)
        for row in rows:
            if row['split'] == split:
                buckets[(row['group_id'], row.get('slide_id', ''))].append(row)
        rng = random.Random(seed)
        for bucket in buckets.values():
            rng.shuffle(bucket)
        keys = sorted(buckets)
        rng.shuffle(keys)
        split_rows = []
        limit = limits.get(split, 0)
        while keys and (not limit or len(split_rows) < limit):
            for key in list(keys):
                split_rows.append(buckets[key].pop())
                if not buckets[key]:
                    keys.remove(key)
                if limit and len(split_rows) >= limit:
                    break
        selected.extend(split_rows)
    return selected


class TissueDataset(Dataset):
    def __init__(self, root, rows, size, augment=False):
        self.root, self.rows, self.size, self.augment = resolve(root), rows, size, augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.root / row['image']) as source:
            image = np.array(source.convert('RGB').resize((self.size, self.size), Image.Resampling.BILINEAR))
        with Image.open(self.root / row['mask']) as source:
            mask = np.array(source.resize((self.size, self.size), Image.Resampling.NEAREST), dtype=np.int64)
        if row.get('input_modality') == 'IHC' and set(np.unique(mask)) - {0} != {int(row['class_id'])}:
            raise ValueError(f'Invalid/empty IHC target after resizing: {row["sample_id"]}')
        if self.augment:
            if torch.rand(()) < .5:
                image, mask = image[:, ::-1], mask[:, ::-1]
            if torch.rand(()) < .5:
                image, mask = image[::-1], mask[::-1]
        return image_tensor(image), torch.from_numpy(np.ascontiguousarray(mask))
