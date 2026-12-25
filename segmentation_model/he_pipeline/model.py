from copy import deepcopy

from mmcv import Config
import numpy as np
import torch
import torch.nn.functional as F

from .common import PROJECT, resolve, IHC_CLASSES

MEAN = np.array([123.675, 116.28, 103.53], np.float32)
STD = np.array([58.395, 57.12, 57.375], np.float32)
CLASSIFIER_KEYS = {
    'decode_head.conv_seg.weight', 'decode_head.conv_seg.bias',
    'auxiliary_head.conv_seg.weight', 'auxiliary_head.conv_seg.bias',
}


def image_tensor(rgb):
    array = (np.asarray(rgb, np.float32) - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(array.transpose(2, 0, 1)))


def build_model(classes=2, gradient_checkpointing=False, modality='HE'):
    from mmseg.models import build_segmentor
    cfg = deepcopy(Config.fromfile(str(PROJECT / 'segmentation_model/cswinl_fapn_base384.py')).model)
    cfg.backbone.pretrained = None
    cfg.backbone.use_chk = gradient_checkpointing
    cfg.decode_head.num_classes = classes
    cfg.auxiliary_head.num_classes = classes
    cfg.decode_head.ignore_index = cfg.auxiliary_head.ignore_index = -100 if modality == 'IHC' else 255
    # Keep original stage depths, widths, windows, decoder and auxiliary head.
    return build_segmentor(cfg)


def initialize(model, path, classes):
    """Load the author's full segmentation state; reset only class projections for DCIS/IBC."""
    checkpoint = torch.load(resolve(path), map_location='cpu')
    source_classes = checkpoint.get('classes')
    if source_classes is not None and source_classes != classes:
        raise ValueError('Adapted checkpoint has a different class meaning; use the author checkpoint for transfer')
    if classes == IHC_CLASSES and (checkpoint.get('input_modality', 'IHC') != 'IHC' or
                                   (source_classes is not None and checkpoint.get('input_modality') != 'IHC')):
        raise ValueError('Use the binary author weights or an IHC checkpoint')
    state = checkpoint.get('state_dict', checkpoint.get('model', checkpoint))
    state = {key.removeprefix('module.'): value for key, value in state.items()}
    target = model.state_dict()
    mismatched = {key for key in target.keys() & state.keys() if target[key].shape != state[key].shape}
    allowed = CLASSIFIER_KEYS if classes in (['other', 'DCIS', 'IBC'], IHC_CLASSES) else set()
    if classes == IHC_CLASSES and source_classes is None and (mismatched != CLASSIFIER_KEYS or any(state[k].shape[0] != 2 for k in mismatched)):
        raise ValueError('Expected binary author projections for transfer')
    if mismatched - allowed:
        raise RuntimeError(f'Checkpoint architecture differs: {sorted(mismatched - allowed)}')
    for key in mismatched:
        del state[key]
    incompatible = model.load_state_dict(state, strict=False)
    if set(incompatible.missing_keys) != mismatched or incompatible.unexpected_keys:
        raise RuntimeError(f'Incomplete checkpoint: {incompatible}')
    return {'source': str(resolve(path)), 'simulated': checkpoint.get('label_source') == 'simulated_review', 'loaded_tensors': len(state),
            'reinitialized_classifiers': sorted(mismatched),
            'author_metadata': {key: str(value)[:2000] for key, value in checkpoint.get('meta', {}).items()
                                if key in ('CLASSES', 'PALETTE', 'epoch', 'iter', 'mmseg_version')}}


def logits(model, images):
    return model.encode_decode(images, None)


def segmentation_loss(prediction, target, modality='HE'):
    valid = torch.ones_like(target, dtype=torch.bool) if modality == 'IHC' else target != 255
    if not valid.any():
        return prediction.sum() * 0
    ce = F.cross_entropy(prediction.float(), target, ignore_index=-100 if modality == 'IHC' else 255)
    probability = prediction.float().softmax(1)
    losses = []
    for cls in range(1, prediction.shape[1]):
        predicted = probability[:, cls] * valid
        truth = (target == cls).float()
        losses.append(1 - (2 * (predicted * truth).sum() + 1) / (predicted.sum() + truth.sum() + 1))
    return ce + torch.stack(losses).mean()


def training_loss(model, images, targets, modality='HE'):
    features = model.extract_feat(images)
    predictions = model.decode_head(features)
    auxiliary = model.auxiliary_head(features)
    predictions = F.interpolate(predictions, size=targets.shape[-2:], mode='bilinear', align_corners=False)
    auxiliary = F.interpolate(auxiliary, size=targets.shape[-2:], mode='bilinear', align_corners=False)
    return segmentation_loss(predictions, targets, modality) + .4 * segmentation_loss(auxiliary, targets, modality)


def load_model(path, device, modality='HE'):
    checkpoint = torch.load(resolve(path), map_location='cpu')
    if checkpoint.get('input_modality') != modality or checkpoint.get('architecture') != 'CSWin-L/UPerHead':
        raise ValueError('Expected matching modality for adapted CSWin-L/UPerHead checkpoint')
    if modality == 'IHC' and (checkpoint['classes'] != IHC_CLASSES or checkpoint.get('ignore_index') is not None):
        raise ValueError('Incorrect IHC checkpoint classes/encoding')
    model = build_model(len(checkpoint['classes']), modality=modality)
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    return model.eval().to(device), checkpoint
