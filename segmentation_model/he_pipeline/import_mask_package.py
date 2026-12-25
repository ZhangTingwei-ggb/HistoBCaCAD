"""Build the offline doctor kit and reconcile v3/v4 returns against the original selection."""
import argparse
from collections import Counter
import csv
from io import BytesIO
import json
from pathlib import Path
import tempfile
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from PIL import Image

from .common import IHC_CLASSES, PROJECT, resolve, save_json, sha256

ROOT = PROJECT.parents[1] / 'dataset/20260924_gd_he_ihc/select_tianjin'
ROLES = ('he', 'ihc', 'mask')


def task_for(root):
    source = root / 'selection_manifest.csv'
    with source.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    if Counter(r['split'] for r in rows) != {'train': 1052, 'val': 224, 'test': 224}:
        raise ValueError('Expected original Tianjin split counts')
    samples, groups, seen = [], {}, set()
    for i, row in enumerate(rows, 1):
        split, case = row['split'], row['source_case']
        group = row.get('group_id') or row['group_prefix']
        if not group or groups.setdefault(group, split) != split:
            raise ValueError('Missing group or cross-split overlap')
        if row['destination_case'] != f'{split}/{case}' or Path(case).name != case or case == '..':
            raise ValueError('Unexpected case directory')
        sample = dict(sample_id=f'TJ{i:04}', split=split, group_id=group,
                      slide_id=case.removeprefix('image_patch_'), marker=row['marker'])
        for role in ROLES:
            name = row[role + '_filename']
            if not name or Path(name).name != name or name in seen:
                raise ValueError(f'Duplicate or invalid filename: {name}')
            seen.add(name)
            sample[role] = f'{split}/{case}/{role}/{name}'
        samples.append(sample)
    return dict(format='pathoalign-annotation-task', version=1, task_id='TJ_' + sha256(source)[:16],
                name='天津 IHC 分型', input_modality='IHC', expected_samples=len(samples), samples=samples)


def deliver(root, output, viewer):
    task = task_for(root)
    folder = '01_标注数据/'
    with ZipFile(output, 'x', compression=ZIP_DEFLATED, compresslevel=1) as z:
        z.write(viewer, '打开标注.html')
        z.write(Path(__file__).with_name('医生操作说明.txt'), '00_医生操作说明.txt')
        z.writestr(folder + 'image_view_task.json', json.dumps(task, ensure_ascii=False, indent=2))
        for sample in task['samples']:
            for role in ROLES:
                path = root / sample[role]
                with Image.open(path) as im:
                    if im.size != (1000, 1000):
                        raise ValueError(path)
                z.write(path, folder + sample[role])
    print(output, task['task_id'])


def unpack(root, archive, output, simulated=False):
    task = task_for(root)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as z, tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        if len(set(z.namelist())) != len(z.namelist()) or z.getinfo('labels.json').file_size > 128 * 1024**2:
            raise ValueError('Duplicate entries or oversized manifest')
        data = json.loads(z.read('labels.json'))
        if (data['format'] != 'pathoalign-mask-segmentation' or data['version'] not in (3, 4) or
                any(data[k] != task[k] for k in ('task_id', 'input_modality', 'expected_samples'))):
            raise ValueError('Wrong task, version or modality')
        compact = data['version'] == 4
        if compact and (data.get('purpose') != 'return' or data.get('includes_original_images') is not False):
            raise ValueError('Expected a compact return ZIP, not a progress backup')
        records = {r['sample_id']: r for r in data['masks']}
        if data['skipped'] or len(data['masks']) != len(records) or set(records) != {s['sample_id'] for s in task['samples']}:
            raise ValueError('Missing, skipped, duplicate or foreign records; re-export after correction')
        dest = Path(tmp) / 'data'
        dest.mkdir()
        rows, excluded = [], []
        for s in task['samples']:
            sid = s['sample_id']
            r = records[sid]
            if (any(s[k] != r[k] for k in ('split', 'group_id', 'slide_id', 'marker')) or
                    any(Path(s[k]).name != r['source_names'][k] for k in ROLES) or
                    r['file'] != (None if compact and r['class_id'] == 0 else f'mask/{sid}.png')):
                raise ValueError(f'Identity mismatch: {sid}')
            status, cls = r['review_status'], r['class_id']
            expected = {('labeled', 1): 'dcis', ('labeled', 2): 'invasive', ('other', 0): 'other', ('pending', 0): 'other'}
            if (type(cls) is not int or (status, cls) not in expected or r['training_eligible'] is not bool(cls) or
                    r['annotation']['maskReviewed'] is not (status != 'pending') or
                    r['annotation']['maskLabel'] != expected[status, cls]):
                raise ValueError(f'Contradictory review: {sid}')
            row = {k: s[k] for k in ('sample_id', 'split', 'group_id', 'slide_id', 'marker')}
            row.update(review_status=status, class_id=cls, input_modality='IHC')
            if compact and not cls:
                excluded.append(row)
                continue
            if z.getinfo(r['file']).file_size > 4_000_000:
                raise ValueError(f'Oversized mask: {sid}')
            png = z.read(r['file'])
            with Image.open(BytesIO(png)) as im:
                if im.format != 'PNG' or im.mode != 'L' or png[24:26] != bytes([8, 0]) or im.size != (1000, 1000) or im.size != (r['width'], r['height']):
                    raise ValueError(f'Invalid PNG: {sid}')
                mask = np.asarray(im)
            fg = int(np.count_nonzero(mask))
            if (int(mask.max()) != cls or (cls == 2 and (mask == 1).any()) or
                    fg != r['foreground_pixels'] or mask.size - fg != r['background_pixels']):
                raise ValueError(f'Invalid pixels or statistics: {sid}')
            if not cls:
                excluded.append(row)
                continue
            image = (root / s['ihc']).resolve(strict=True)
            if not image.is_relative_to(root.resolve()) or image.parent.name != 'ihc':
                raise ValueError(f'Invalid IHC path: {sid}')
            with Image.open(image) as im:
                if im.size != (1000, 1000) or im.format != 'TIFF':
                    raise ValueError(f'Invalid IHC: {sid}')
            target = dest / r['file']
            target.parent.mkdir(exist_ok=True)
            target.write_bytes(png)
            rows.append(dict(row, image=str(image), mask=r['file'], image_sha256=sha256(image), mask_sha256=sha256(target)))
        if compact and set(z.namelist()) != {'labels.json', *(row['mask'] for row in rows)}:
            raise ValueError('Unexpected files in compact return')
        if not rows:
            raise ValueError('No eligible samples; all decisions retained in labels.json')
        with (dest / 'manifest.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        save_json(dest / 'excluded.json', excluded)
        summary = dict(task_id=task['task_id'], input_modality='IHC', classes=IHC_CLASSES, ignore_index=None,
                       label_source='simulated_review' if simulated else 'doctor_mask_review', patient_identity_confirmed=False,
                       patch_size=1000, patch_mpp=0.5, archive_sha256=sha256(archive),
                       included=dict(Counter(r['split'] for r in rows)), excluded=dict(Counter(r['review_status'] for r in excluded)))
        save_json(dest / 'dataset.json', summary)
        dest.rename(output)
        print(summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=resolve, default=ROOT)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--viewer', type=resolve)
    source.add_argument('--zip', type=resolve)
    parser.add_argument('--output', type=resolve, required=True)
    parser.add_argument('--simulated', action='store_true')
    args = parser.parse_args()
    if args.viewer:
        deliver(args.root, args.output, args.viewer)
    else:
        unpack(args.root, args.zip, args.output, args.simulated)
