"""Regression tests for H&E adaptation; synthetic regions do not measure diagnostic accuracy."""
import gc
from pathlib import Path
import tempfile
import unittest

import numpy as np
from shapely.geometry import box, mapping, shape
import torch

from he_pipeline.common import PROJECT, save_json
from he_pipeline.import_annotations import import_dataset, raster_mask, read_regions
from he_pipeline.model import CLASSIFIER_KEYS, build_model, initialize, load_model, logits, segmentation_loss, training_loss
from he_pipeline.predict_wsi import export_regions


def feature(name, geometry):
    return {'type': 'Feature', 'geometry': mapping(geometry),
            'properties': {'classification': {'name': name}}}


class HETissueTests(unittest.TestCase):
    def test_unreviewed_pixels_are_ignored_and_classes_remain_separate(self):
        reviewed = box(2, 2, 14, 14)
        labelled = {0: box(2, 2, 5, 14), 1: box(5, 2, 9, 14), 2: box(9, 2, 14, 14)}
        mask = raster_mask(reviewed, labelled, 0, 0, 16, 1, 1)
        self.assertEqual(set(np.unique(mask)), {0, 1, 2, 255})
        self.assertTrue((mask[:2] == 255).all())
        self.assertEqual(int(mask[4, 6]), 1)
        self.assertEqual(int(mask[4, 11]), 2)
        prediction = torch.randn(1, 3, 16, 16, requires_grad=True)
        loss = segmentation_loss(prediction, torch.from_numpy(mask.astype(np.int64))[None])
        loss.backward()
        self.assertTrue(torch.equal(prediction.grad[:, :, :2], torch.zeros_like(prediction.grad[:, :, :2])))
        self.assertGreater(float(prediction.grad[:, :, 2:14, 2:14].abs().sum()), 0)

    def test_conflicting_classes_and_unreviewed_negatives_are_rejected(self):
        with tempfile.TemporaryDirectory(prefix='histobca_he_', dir='/tmp/opencode') as directory:
            path = Path(directory) / 'regions.geojson'
            save_json(path, {'type': 'FeatureCollection', 'features': [feature('DCIS', box(2, 2, 8, 8))]})
            with self.assertRaisesRegex(ValueError, 'Reviewed'):
                read_regions(path, 16, 16)
            save_json(path, {'type': 'FeatureCollection', 'features': [
                feature('Reviewed', box(0, 0, 16, 16)), feature('DCIS', box(2, 2, 8, 8)),
                feature('IBC', box(6, 6, 12, 12))]})
            with self.assertRaisesRegex(ValueError, 'Conflicting'):
                read_regions(path, 16, 16)

    def test_geojson_preserves_both_classes_holes_and_level0_coordinates(self):
        mask = np.zeros((12, 14), np.uint8)
        mask[1:6, 2:8] = 1
        mask[3, 4] = 0
        mask[7:10, 8:12] = 2
        classes = ['other', 'DCIS', 'IBC']
        result = export_regions(mask, classes, 2., .5, .5, 56, 48)
        areas = {1: 0., 2: 0.}
        for entry in result['features']:
            geometry = shape(entry['geometry'])
            cls = entry['properties']['class_id']
            self.assertTrue(geometry.is_valid)
            self.assertEqual(entry['properties']['classification']['name'], classes[cls])
            areas[cls] += geometry.area
        for cls in (1, 2):
            self.assertEqual(areas[cls], int((mask == cls).sum()) * 16.)

    def test_ignore_regions_override_tumor_annotation(self):
        with tempfile.TemporaryDirectory(prefix='histobca_ignore_', dir='/tmp/opencode') as directory:
            path = Path(directory) / 'regions.geojson'
            save_json(path, {'type': 'FeatureCollection', 'features': [
                feature('Reviewed', box(0, 0, 16, 16)), feature('DCIS', box(2, 2, 8, 8)),
                feature('Ignore', box(4, 4, 6, 6))]})
            reviewed, labelled = read_regions(path, 16, 16)
            mask = raster_mask(reviewed, labelled, 0, 0, 16, 1, 1)
            self.assertEqual(int(mask[3, 3]), 1)
            self.assertEqual(int(mask[5, 5]), 255)

    @unittest.skipUnless((PROJECT.parent.parent / 'dataset/20260924_gd_he_ihc/train/he_tissue_smoke_v1/manifest.csv').is_file(),
                         'local H&E slides are unavailable')
    def test_qupath_import_reads_real_he_slides_and_retains_patient_splits(self):
        import csv
        from he_pipeline.common import slide_mpp
        import openslide
        root = PROJECT.parent.parent / 'dataset/20260924_gd_he_ihc'
        with (root / 'train/he_tissue_smoke_v1/manifest.csv').open() as source:
            original = list(csv.DictReader(source))
        with tempfile.TemporaryDirectory(prefix='histobca_qupath_', dir='/tmp/opencode') as directory:
            directory = Path(directory)
            entries = []
            for split in ('train', 'val', 'test'):
                row = next(r for r in original if r['split'] == split and r['source_read_method'] == 'existing_HE_patch')
                wsi = root / '1.he' / f'{row["slide_id"]}.svs'
                with openslide.OpenSlide(str(wsi)) as slide:
                    mpp_x, mpp_y = slide_mpp(slide)
                unit_x, unit_y = 64 / mpp_x, 64 / mpp_y
                x = round(int(row['canvas_x0']) / unit_x) * unit_x
                y = round(int(row['canvas_y0']) / unit_y) * unit_y
                annotation = directory / f'{split}.geojson'
                # These are arbitrary rectangles, not doctor or diagnostic labels.
                save_json(annotation, {'type': 'FeatureCollection', 'features': [
                    feature('Reviewed', box(x + .1 * unit_x, y + .1 * unit_y, x + .9 * unit_x, y + .9 * unit_y)),
                    feature('DCIS', box(x + .15 * unit_x, y + .15 * unit_y, x + .4 * unit_x, y + .8 * unit_y)),
                    feature('IBC', box(x + .6 * unit_x, y + .15 * unit_y, x + .85 * unit_x, y + .8 * unit_y))]})
                entries.append({'slide_id': row['slide_id'], 'patient_id': row['group_id'], 'split': split,
                                'wsi': str(wsi), 'annotations': str(annotation), 'fully_annotated': 'false'})
            manifest = directory / 'slides.csv'
            with manifest.open('w', newline='') as output:
                writer = csv.DictWriter(output, fieldnames=list(entries[0]))
                writer.writeheader()
                writer.writerows(entries)
            result = import_dataset(manifest, directory / 'dataset', size=64, mpp=1.)
            self.assertTrue(result['passed'])
            self.assertFalse(result['patient_identity_confirmed'])
            self.assertEqual(result['samples'], {'train': 1, 'val': 1, 'test': 1})
            for pixels in result['pixel_counts_by_split'].values():
                self.assertEqual(set(pixels), {0, 1, 2, 255})

    @unittest.skipUnless((PROJECT / 'checkpoints/bcaseg_latest.pth').is_file(), 'author checkpoint not downloaded')
    def test_full_cswin_three_class_transfer_backward_and_reload(self):
        torch.set_num_threads(2)
        torch.manual_seed(4)
        classes = ['other', 'DCIS', 'IBC']
        model = build_model(3, gradient_checkpointing=True)
        info = initialize(model, 'checkpoints/bcaseg_latest.pth', classes)
        self.assertEqual(set(info['reinitialized_classifiers']), CLASSIFIER_KEYS)
        # A small synthetic fixture exercises the full original large backbone,
        # both segmentation heads, modern checkpointing and the class projection.
        images = torch.randn(1, 3, 64, 96)
        labels = torch.zeros(1, 64, 96, dtype=torch.long)
        labels[:, 8:30, 8:40] = 1
        labels[:, 34:58, 50:88] = 2
        labels[:, :4] = 255
        before = model.decode_head.conv_seg.weight.detach().clone()
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
        model.train()
        loss = training_loss(model, images, labels)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for parameter in (model.backbone.stage1_conv_embed[0].weight,
                          model.decode_head.conv_seg.weight, model.auxiliary_head.conv_seg.weight):
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(float(parameter.grad.abs().sum()), 0.)
        optimizer.step()
        self.assertFalse(torch.equal(before, model.decode_head.conv_seg.weight))
        model.eval()
        with torch.inference_mode():
            expected = logits(model, images)
        self.assertEqual(tuple(expected.shape), (1, 3, 64, 96))
        with tempfile.TemporaryDirectory(prefix='histobca_transfer_', dir='/tmp/opencode') as directory:
            path = Path(directory) / 'model.pt'
            torch.save({'state_dict': model.state_dict(), 'classes': classes,
                        'input_modality': 'HE', 'architecture': 'CSWin-L/UPerHead'}, path)
            del optimizer, model, loss
            gc.collect()
            restored, checkpoint = load_model(path, torch.device('cpu'))
            with torch.inference_mode():
                torch.testing.assert_close(logits(restored, images), expected, rtol=0, atol=0)
            self.assertEqual(checkpoint['classes'], classes)


if __name__ == '__main__':
    unittest.main()
