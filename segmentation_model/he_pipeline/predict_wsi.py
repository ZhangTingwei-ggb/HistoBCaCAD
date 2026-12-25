"""Physical-resolution HE/IHC sliding windows with class-preserving WSI exports."""
from collections import Counter
import json
import math
import time

import cv2
import numpy as np
import openslide
from PIL import Image
from shapely import make_valid
from shapely.geometry import mapping, shape
from shapely.ops import transform
import torch

from .common import configure, resolve, save_json, sha256, slide_mpp
from .model import image_tensor, load_model, logits


def iter_cores(width, height, core_um):
    for y in range(math.ceil(height / core_um)):
        for x in range(math.ceil(width / core_um)):
            x0, y0 = x * core_um, y * core_um
            yield x0, y0, min(core_um, width - x0), min(core_um, height - y0)


def polygons(geometry):
    if geometry.geom_type == 'Polygon':
        if geometry.area > 0:
            yield geometry
    elif hasattr(geometry, 'geoms'):
        for part in geometry.geoms:
            yield from polygons(part)


def export_regions(mask, classes, mask_mpp, mpp_x, mpp_y, width, height, modality='HE'):
    from rasterio.features import shapes
    features = []
    # Raw class IDs are retained; DCIS and IBC are never merged to a binary mask.
    for geometry, value in shapes(mask, mask=(mask > 0) & (mask < len(classes)), connectivity=4):
        cls = int(value)
        scaled = transform(lambda x, y, z=None: (np.clip(np.asarray(x) * mask_mpp / mpp_x, 0, width),
                                                 np.clip(np.asarray(y) * mask_mpp / mpp_y, 0, height)),
                           shape(geometry))
        if not scaled.is_valid:
            scaled = make_valid(scaled)
        for poly in polygons(scaled):
            features.append({'type': 'Feature', 'geometry': mapping(poly),
                             'properties': {'class_id': cls, 'classification': {'name': classes[cls]},
                                            'input_modality': modality, 'objectType': 'annotation'}})
    return {'type': 'FeatureCollection', 'coordinate_system': f'{modality}_WSI_level_0_pixels', 'features': features}


def infer(config):
    modality = config['input_modality']
    output = resolve(config['run_dir']) / 'wsi_demo'
    checkpoint = resolve(config.get('inference', {}).get('checkpoint',
                                                          str(resolve(config['run_dir']) / 'training/best.pt')))
    source = resolve(config['demo_wsi'])
    checkpoint_hash = sha256(checkpoint)
    settings = config['inference']
    if (output / 'validation.json').exists():
        validation = json.loads((output / 'validation.json').read_text())
        report = json.loads((output / 'report.json').read_text())
        if report['input_modality'] != modality or report['classes'] != config['classes'] or not validation['passed'] or report['checkpoint_sha256'] != checkpoint_hash or report['inference'] != settings or report['input_wsi'] != str(source):
            raise ValueError('Existing WSI output belongs to another model/configuration; use a new run_dir')
        return report
    output.mkdir(parents=True, exist_ok=True)
    device = configure(config['seed'], settings['memory_fraction'], settings.get('cpu', False))
    model, state = load_model(checkpoint, device, modality)
    classes = state['classes']
    if classes != config['classes']:
        raise ValueError('Checkpoint classes differ from WSI configuration')
    tile, margin = settings['tile_size'], settings['margin']
    core = tile - 2 * margin
    if modality == 'IHC':
        if tile != state['input_size'] or not math.isclose(settings['mpp'], state['mpp']):
            raise ValueError('IHC tile size and physical resolution must match training')
        if state['label_source'] == 'simulated_review' and not config.get('smoke_test'):
            raise ValueError('Simulated checkpoint requires smoke_test')
    if core <= 0 or margin < 0:
        raise ValueError('Tile margins leave no core')
    infer_mpp, mask_mpp = settings['mpp'], settings['mask_mpp']
    if not all(math.isfinite(v) and v > 0 for v in (infer_mpp, mask_mpp)):
        raise ValueError('MPP must be positive')
    slide = openslide.OpenSlide(str(source))
    started = time.monotonic()
    try:
        width, height = slide.dimensions
        mpp_x, mpp_y = slide_mpp(slide)
        mask = np.zeros((math.ceil(height * mpp_y / mask_mpp), math.ceil(width * mpp_x / mask_mpp)), np.uint8)
        coverage = np.zeros_like(mask)
        stats = Counter()
        coords = list(iter_cores(width * mpp_x, height * mpp_y, core * infer_mpp))
        level = slide.get_best_level_for_downsample(infer_mpp / max(mpp_x, mpp_y))
        downsample = slide.level_downsamples[level]
        with torch.inference_mode():
            for index, (x0, y0, cw, ch) in enumerate(coords, 1):
                location = (round((x0 - margin * infer_mpp) / mpp_x), round((y0 - margin * infer_mpp) / mpp_y))
                size = (math.ceil(tile * infer_mpp / mpp_x / downsample),
                        math.ceil(tile * infer_mpp / mpp_y / downsample))
                rgba = slide.read_region(location, level, size)
                rgb = Image.alpha_composite(Image.new('RGBA', rgba.size, 'white'), rgba).convert('RGB')
                rgb = np.array(rgb.resize((tile, tile), Image.Resampling.BILINEAR))
                center = rgb[margin:margin + core, margin:margin + core]
                mx0, my0 = round(x0 / mask_mpp), round(y0 / mask_mpp)
                mx1 = mask.shape[1] if math.isclose(x0 + cw, width * mpp_x) else round((x0 + cw) / mask_mpp)
                my1 = mask.shape[0] if math.isclose(y0 + ch, height * mpp_y) else round((y0 + ch) / mask_mpp)
                coverage[my0:my1, mx0:mx1] += 1
                stats['grid_tiles'] += 1
                valid = (center.min(2) < 235) & (center.max(2) > 30)
                if valid.mean() < .005:
                    stats['blank_tiles_skipped'] += 1
                    continue
                predicted = logits(model, image_tensor(rgb)[None].to(device)).argmax(1)[0].cpu().numpy().astype(np.uint8)
                crop = predicted[margin:margin + max(1, round(ch / infer_mpp)),
                                 margin:margin + max(1, round(cw / infer_mpp))]
                if mx1 > mx0 and my1 > my0:
                    mask[my0:my1, mx0:mx1] = cv2.resize(crop, (mx1 - mx0, my1 - my0), interpolation=cv2.INTER_NEAREST)
                stats['inferred_tiles'] += 1
                if stats['inferred_tiles'] % 100 == 0:
                    print(f'CSWin-L WSI: grid {index}/{len(coords)}, inferred {stats["inferred_tiles"]}', flush=True)
        if not (coverage == 1).all() or not set(np.unique(mask)).issubset(range(len(classes))):
            raise RuntimeError('WSI has uncovered/duplicate pixels or unknown classes')
        Image.fromarray(mask).save(output / 'class_mask.png')
        save_json(output / 'mask_geometry.json', {'classes': classes, 'mask_mpp': mask_mpp, 'shape': list(mask.shape),
                                                  'source_shape': [height, width], 'source_mpp': [mpp_x, mpp_y]})
        regions = export_regions(mask, classes, mask_mpp, mpp_x, mpp_y, width, height, modality)
        save_json(output / 'tissue_regions.geojson', regions)
        thumbnail = slide.get_thumbnail((2400, 2400)).convert('RGB')
        thumbnail.save(output / 'slide_thumbnail.jpg', quality=95)
        small_mask = np.array(Image.fromarray(mask).resize(thumbnail.size, Image.Resampling.NEAREST))
        overlay = np.array(thumbnail).copy()
        palette = np.array([[0, 0, 0], [245, 75, 45], [30, 130, 240]], dtype=np.uint8)
        for cls in range(1, len(classes)):
            keep = small_mask == cls
            overlay[keep] = (.65 * overlay[keep] + .35 * palette[cls]).astype(np.uint8)
        Image.fromarray(overlay).save(output / 'tissue_overlay.jpg', quality=95)
        geometry_areas = Counter()
        for feature in regions['features']:
            geometry = shape(feature['geometry'])
            x0, y0, x1, y1 = geometry.bounds
            if not geometry.is_valid or geometry.area <= 0 or x0 < 0 or y0 < 0 or x1 > width or y1 > height:
                raise RuntimeError('Invalid tissue GeoJSON geometry or coordinates')
            geometry_areas[feature['properties']['classification']['name']] += geometry.area * mpp_x * mpp_y / 1e6
        areas, counts = {}, {}
        for i, cls in enumerate(classes):
            counts[cls] = int((mask == i).sum())
            area_um2 = counts[cls] * mask_mpp ** 2
            extra_x = mask.shape[1] * mask_mpp - width * mpp_x
            extra_y = mask.shape[0] * mask_mpp - height * mpp_y
            area_um2 -= int((mask[:, -1] == i).sum()) * extra_x * mask_mpp
            area_um2 -= int((mask[-1, :] == i).sum()) * extra_y * mask_mpp
            if mask[-1, -1] == i:
                area_um2 += extra_x * extra_y
            areas[cls] = area_um2 / 1e6
            if i and not math.isclose(geometry_areas[cls], areas[cls], rel_tol=1e-7, abs_tol=1e-7):
                raise RuntimeError(f'Mask/GeoJSON area mismatch for {cls}')
        report = {'input_wsi': str(source), 'input_modality': modality, 'architecture': 'CSWin-L/UPerHead',
                  'classes': classes, 'whole_slide_processed': True, 'inference': settings,
                  'checkpoint_sha256': checkpoint_hash, 'statistics': dict(stats), 'pixel_counts': counts,
                  'area_mm2_by_class': areas, 'label_source': state['label_source'], 'doctor_validated': False,
                  'dcis_ibc_trained': classes[1:] == ['DCIS', 'IBC'] and state['label_source'] != 'simulated_review', 'nucleus_analysis_included': False,
                  'elapsed_seconds': round(time.monotonic() - started, 1)}
        save_json(output / 'report.json', report)
        save_json(output / 'validation.json', {'passed': True, 'every_mask_pixel_owned_once': True,
                                              'class_ids_valid': True, 'geojson_valid_and_inside_slide': True,
                                              'mask_and_geojson_area_match': True, 'geojson_features': len(regions['features'])})
        (output / 'report.md').write_text(
            f'# {modality} CSWin-L 组织分割验证\n\n'
            f'输入：{source.name}。整张 {modality} 切片已处理。\n\n'
            f'类别：{"、".join(classes)}。标签来源：{state["label_source"]}。\n\n'
            '区域面积（mm²）：' + '，'.join(f'{k}={v:.3f}' for k, v in areas.items()) + '。\n\n'
            f'输出类别 mask、{modality} level-0 坐标 GeoJSON、叠加预览；本报告未评价医生标注下的准确率。\n')
        print(f'CSWin-L whole-slide inference complete: {output}', flush=True)
        return report
    finally:
        slide.close()
