"""Convert reviewed QuPath H&E regions to class-ID patches; unreviewed pixels stay 255."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import openslide
from PIL import Image
from rasterio.features import rasterize
from rasterio.transform import Affine
from shapely.geometry import box, shape
from shapely.ops import unary_union

from .common import resolve, save_json, slide_mpp
from .data import validate_dataset

CLASSES = ['other', 'DCIS', 'IBC']
CLASS_MAP = {'other': 0, 'DCIS': 1, 'IBC': 2, 'Reviewed': 'reviewed', 'Ignore': 255,
             '其他': 0, '导管原位癌': 1, '浸润性癌': 2, '已审核区域': 'reviewed', '未确定': 255}


def read_regions(path, width, height, fully_annotated=False, class_map=None):
    data = json.loads(Path(path).read_text())
    if data.get('type') != 'FeatureCollection':
        raise ValueError('Expected a QuPath/GeoJSON FeatureCollection in H&E level-0 pixel coordinates')
    mapping = CLASS_MAP if class_map is None else class_map
    regions = {0: [], 1: [], 2: [], 255: [], 'reviewed': []}
    for feature in data['features']:
        properties = feature.get('properties', {})
        name = (properties.get('classification') or {}).get('name')
        if name not in mapping:
            raise ValueError(f'Unmapped annotation class {name!r}; provide an explicit --class-map')
        cls = mapping[name]
        if cls not in regions:
            raise ValueError(f'Invalid mapped class {cls!r}')
        geometry = shape(feature['geometry'])
        if geometry.geom_type not in ('Polygon', 'MultiPolygon') or geometry.is_empty or not geometry.is_valid or geometry.area <= 0:
            raise ValueError(f'Invalid area annotation: {name}; repair the source polygon before importing')
        x0, y0, x1, y1 = geometry.bounds
        if not all(math.isfinite(v) for v in geometry.bounds) or x0 < 0 or y0 < 0 or x1 > width or y1 > height:
            raise ValueError('Annotation lies outside the H&E slide; verify WSI/annotation pairing and coordinates')
        regions[cls].append(geometry)
    reviewed = box(0, 0, width, height) if fully_annotated else unary_union(regions['reviewed'])
    if reviewed.is_empty:
        raise ValueError('Partial annotations require Reviewed polygons; never treat unmarked WSI as negative')
    labelled = {cls: unary_union(regions[cls]) for cls in (0, 1, 2, 255)}
    for cls, geometry in labelled.items():
        if cls != 255 and geometry.difference(reviewed).area > 1e-6:
            raise ValueError(f'{CLASSES[cls]} extends beyond Reviewed regions')
    for a, b in [(0, 1), (0, 2), (1, 2)]:
        if labelled[a].intersection(labelled[b]).area > 1e-6:
            raise ValueError(f'Conflicting overlapping annotations: {CLASSES[a]}/{CLASSES[b]}')
    return reviewed, labelled


def raster_mask(reviewed, labelled, x0, y0, size, pixel_x, pixel_y):
    transform = Affine(pixel_x, 0, x0, 0, pixel_y, y0)
    shapes = [(reviewed, 0)] + [(geometry, cls) for cls, geometry in labelled.items() if cls and not geometry.is_empty]
    return rasterize(shapes, out_shape=(size, size), transform=transform, fill=255,
                     dtype='uint8', all_touched=False)


def import_dataset(manifest, destination, size=512, mpp=1., class_map=None, patient_confirmed=False):
    manifest, destination = resolve(manifest), resolve(destination)
    if destination.exists():
        raise ValueError('Use a new output directory; existing images/labels will not be overwritten')
    if not 32 <= size <= 4096 or not .05 <= mpp <= 5:
        raise ValueError('Choose patch size 32..4096 and MPP .05..5')
    with manifest.open(newline='') as source:
        slides = list(csv.DictReader(source))
    if not slides:
        raise ValueError('Empty slide manifest')
    required = {'slide_id', 'patient_id', 'split', 'wsi', 'annotations', 'fully_annotated'}
    if not required.issubset(slides[0]):
        raise ValueError(f'Slide CSV requires columns {sorted(required)}')
    groups, ids = {}, set()
    for entry in slides:
        if entry['slide_id'] in ids or not entry['slide_id'] or Path(entry['slide_id']).name != entry['slide_id']:
            raise ValueError('slide_id must be unique and cannot contain path components')
        ids.add(entry['slide_id'])
        if entry['split'] not in ('train', 'val', 'test') or not entry['patient_id'].strip():
            raise ValueError('Every slide requires a split and patient_id')
        previous = groups.setdefault(entry['patient_id'], entry['split'])
        if previous != entry['split']:
            raise ValueError('The same patient occurs in multiple splits')
        if entry['fully_annotated'].lower() not in ('true', 'false'):
            raise ValueError('fully_annotated must explicitly be true or false')
    destination.mkdir(parents=True)
    prepared = []
    for entry in slides:
        def source_path(value):
            path = Path(value).expanduser()
            return path if path.is_absolute() else manifest.parent / path
        wsi_path, annotation_path = source_path(entry['wsi']), source_path(entry['annotations'])
        slide = openslide.OpenSlide(str(wsi_path))
        try:
            width, height = slide.dimensions
            mpp_x, mpp_y = slide_mpp(slide)
            reviewed, labelled = read_regions(annotation_path, width, height,
                                              entry['fully_annotated'].lower() == 'true', class_map)
            pixel_x, pixel_y = mpp / mpp_x, mpp / mpp_y
            x0, y0, x1, y1 = reviewed.bounds
            gx0, gy0 = math.floor(x0 / (size * pixel_x)), math.floor(y0 / (size * pixel_y))
            gx1, gy1 = math.ceil(x1 / (size * pixel_x)), math.ceil(y1 / (size * pixel_y))
            level = slide.get_best_level_for_downsample(min(pixel_x, pixel_y))
            downsample = slide.level_downsamples[level]
            for gy in range(gy0, gy1):
                for gx in range(gx0, gx1):
                    # Integer level-0 origin is shared by the image and mask affine.
                    px, py = round(gx * size * pixel_x), round(gy * size * pixel_y)
                    read_size = (math.ceil(size * pixel_x / downsample), math.ceil(size * pixel_y / downsample))
                    actual_px, actual_py = read_size[0] * downsample / size, read_size[1] * downsample / size
                    mask = raster_mask(reviewed, labelled, px, py, size, actual_px, actual_py)
                    if (mask == 255).all():
                        continue
                    rgba = slide.read_region((px, py), level, read_size)
                    rgb = Image.alpha_composite(Image.new('RGBA', rgba.size, 'white'), rgba).convert('RGB')
                    rgb = rgb.resize((size, size), Image.Resampling.BILINEAR)
                    sample = f'{entry["slide_id"]}_HE_gx{gx}_gy{gy}'
                    image_relative = f'images/{entry["split"]}/{sample}.png'
                    mask_relative = f'masks/{entry["split"]}/{sample}.png'
                    for relative, image in [(image_relative, rgb), (mask_relative, Image.fromarray(mask))]:
                        path = destination / relative
                        path.parent.mkdir(parents=True, exist_ok=True)
                        image.save(path)
                    prepared.append({'sample_id': sample, 'split': entry['split'], 'group_id': entry['patient_id'],
                                     'slide_id': entry['slide_id'], 'image': image_relative, 'mask': mask_relative,
                                     'input_modality': 'HE', 'source_image': str(wsi_path),
                                     'source_annotations': str(annotation_path), 'mpp': mpp,
                                     'actual_mpp_x': actual_px * mpp_x, 'actual_mpp_y': actual_py * mpp_y,
                                     'canvas_x0': px, 'canvas_y0': py, 'source_read_method': 'doctor_reviewed_HE_WSI'})
            print(f'Imported H&E annotations: {entry["slide_id"]}', flush=True)
        finally:
            slide.close()
    if not prepared:
        raise ValueError('No labelled image patches were generated')
    with (destination / 'manifest.csv').open('w', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=list(prepared[0]))
        writer.writeheader()
        writer.writerows(prepared)
    save_json(destination / 'dataset.json', {'input_modality': 'HE', 'classes': CLASSES, 'ignore_index': 255,
                                            'label_source': 'doctor_region_annotations_supplied',
                                            'patient_identity_confirmed': patient_confirmed,
                                            'source_manifest': str(manifest), 'mpp': mpp, 'patch_size': size,
                                            'class_map': CLASS_MAP if class_map is None else class_map})
    _, _, validation = validate_dataset(destination, CLASSES)
    save_json(destination / 'validation.json', validation)
    print(f'Doctor dataset validation passed: {destination}', flush=True)
    return validation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True, help='Slide CSV; see he_configs/doctor_slides.example.csv')
    parser.add_argument('--output', required=True)
    parser.add_argument('--patch-size', type=int, default=512)
    parser.add_argument('--mpp', type=float, default=1.)
    parser.add_argument('--class-map', help='JSON mapping source class names to 0/1/2/255 or reviewed')
    parser.add_argument('--patient-identities-confirmed', action='store_true')
    args = parser.parse_args()
    mapping = json.loads(resolve(args.class_map).read_text()) if args.class_map else None
    import_dataset(args.manifest, args.output, args.patch_size, args.mpp, mapping, args.patient_identities_confirmed)


if __name__ == '__main__':
    main()
