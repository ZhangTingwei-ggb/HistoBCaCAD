from collections import Counter
import gc
import json
import time

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.utils.data import DataLoader

from .common import configure, resolve, save_json, sha256
from .data import TissueDataset, select_rows, validate_dataset
from .model import build_model, image_tensor, initialize, load_model, logits, training_loss

PALETTE = np.array([[255, 255, 255], [245, 75, 45], [30, 130, 240]], dtype=np.uint8)


def metrics(matrix, classes):
    by_class = {}
    for i, cls in enumerate(classes):
        tp = int(matrix[i, i])
        fp, fn = int(matrix[:, i].sum()) - tp, int(matrix[i].sum()) - tp
        by_class[cls] = {'dice': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
                         'iou': tp / (tp + fp + fn) if tp + fp + fn else None,
                         'reference_pixels': int(matrix[i].sum()), 'predicted_pixels': int(matrix[:, i].sum())}
    foreground = [by_class[cls]['dice'] for cls in classes[1:] if by_class[cls]['dice'] is not None]
    return {'confusion_matrix': matrix.tolist(), 'by_class': by_class,
            'foreground_macro_dice': float(np.mean(foreground)) if foreground else None,
            'pixel_accuracy': float(np.trace(matrix) / matrix.sum()) if matrix.sum() else None}


def evaluate(model, loader, device, classes):
    count = len(classes)
    matrix = np.zeros((count, count), np.int64)
    model.eval()
    with torch.inference_mode():
        for images, targets in loader:
            prediction = logits(model, images.to(device)).argmax(1).cpu().numpy()
            truth = targets.numpy()
            valid = np.ones_like(truth, dtype=bool) if classes[0] == 'background' else truth != 255
            matrix += np.bincount((truth[valid] * count + prediction[valid]).reshape(-1),
                                  minlength=count ** 2).reshape(count, count)
    if not matrix.sum():
        raise ValueError('Evaluation subset contains no labelled pixels')
    return metrics(matrix, classes)


def preview(model, root, rows, device, output, size, label_source):
    output.mkdir(parents=True, exist_ok=True)
    for row in sorted(rows, key=lambda r: r['sample_id'])[:3]:
        with Image.open(root / row['image']) as source:
            image = source.convert('RGB').resize((size, size), Image.Resampling.BILINEAR)
        with Image.open(root / row['mask']) as source:
            truth = np.array(source.resize((size, size), Image.Resampling.NEAREST))
        with torch.inference_mode():
            prediction = logits(model, image_tensor(image)[None].to(device)).argmax(1)[0].cpu().numpy()
        panels = [image]
        for mask in (truth, prediction):
            rgb = np.array(image).copy()
            for cls in range(1, len(PALETTE)):
                keep = mask == cls
                rgb[keep] = (.6 * rgb[keep] + .4 * PALETTE[cls]).astype(np.uint8)
            rgb[mask == 255] = [150, 150, 150]
            panels.append(Image.fromarray(rgb))
        board = Image.new('RGB', (size * 3, size + 30), 'white')
        reference = 'Doctor reference' if label_source.startswith('doctor') else 'Automatic reference'
        if label_source == 'simulated_review':
            reference = 'SIMULATED reference'
        for i, (panel, title) in enumerate(zip(panels, [row['input_modality'], reference, 'CSWin-L / UPerHead'])):
            board.paste(panel, (i * size, 30))
            ImageDraw.Draw(board).text((i * size + 6, 8), title, fill='black')
        board.save(output / f'{row["sample_id"]}.jpg', quality=95)
        Image.fromarray(prediction.astype(np.uint8)).save(output / f'{row["sample_id"]}.prediction.png')


def train(config):
    modality = config['input_modality']
    output = resolve(config['run_dir']) / 'training'
    output.mkdir(parents=True, exist_ok=True)
    fingerprint = sha256(resolve(config['data']) / 'manifest.csv')
    if (output / 'result.json').exists():
        result = json.loads((output / 'result.json').read_text())
        if (result['input_modality'] != modality or result['training_config'] != config['training'] or result['manifest_sha256'] != fingerprint
                or result['classes'] != config['classes']
                or result['initialization']['source'] != str(resolve(config['initial_checkpoint']))):
            raise ValueError('Completed run has a different configuration/data; use a new run_dir')
        return result
    description, rows, validation = validate_dataset(config['data'], config['classes'], modality)
    if description['label_source'] == 'simulated_review' and not config.get('smoke_test'):
        raise ValueError('Simulated labels allowed only for smoke_test')
    save_json(output.parent / 'data_validation.json', validation)
    settings, classes = config['training'], config['classes']
    selected = rows if modality == 'IHC' else select_rows(rows, settings.get('train_limits', {}), config['seed'])
    save_json(output.parent / 'selected_samples.json', selected)
    device = configure(config['seed'], settings['memory_fraction'], settings.get('cpu', False))
    loaders = {split: DataLoader(TissueDataset(config['data'], [r for r in selected if r['split'] == split],
                                               settings['image_size'], split == 'train'),
                                  batch_size=settings['batch'], shuffle=split == 'train',
                                  num_workers=settings['workers'], pin_memory=device.type == 'cuda')
               for split in ('train', 'val', 'test')}
    if any(not len(loader.dataset) for loader in loaders.values()):
        raise ValueError('Every split must contain examples')
    model = build_model(len(classes), settings.get('gradient_checkpointing', True), modality)
    initialization = initialize(model, config['initial_checkpoint'], classes)
    save_json(output.parent / 'initialization.json', initialization)
    if modality == 'IHC' and initialization.get('simulated') and not config.get('smoke_test'):
        raise ValueError('Simulated initialization requires smoke_test')
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings['learning_rate'], weight_decay=.01)
    scaler = torch.cuda.amp.GradScaler(init_scale=1024 if modality == 'IHC' else 65536, enabled=device.type == 'cuda')
    updates = 0
    initial_validation = evaluate(model, loaders['val'], device, classes)
    save_json(output.parent / 'pretrained_validation.json', initial_validation)
    best, history, start = -1., [], time.monotonic()
    parameter_count = sum(p.numel() for p in model.parameters())
    for epoch in range(1, settings['epochs'] + 1):
        model.train()
        loss_sum, samples = 0., 0
        for batch_index, (images, targets) in enumerate(loaders['train'], 1):
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == 'cuda'):
                loss = training_loss(model, images, targets, modality)
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite CSWin training loss')
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            updates += int(scaler.get_scale() >= scale)
            loss_sum += float(loss.detach()) * len(images)
            samples += len(images)
            if batch_index % 4 == 0:
                print(f'CSWin-L epoch {epoch}: batch {batch_index}/{len(loaders["train"])}', flush=True)
        if not updates:
            raise RuntimeError('No optimizer updates; check AMP scaling')
        validation = evaluate(model, loaders['val'], device, classes)
        history.append({'epoch': epoch, 'train_loss': loss_sum / samples, 'validation': validation})
        score = validation['foreground_macro_dice']
        checkpoint = {'state_dict': model.state_dict(), 'input_modality': modality, 'classes': classes,
                      'ignore_index': None if modality == 'IHC' else 255, 'task_id': description.get('task_id'),
                      'mpp': description.get('patch_mpp', 1) * description.get('patch_size', settings['image_size']) / settings['image_size'], 'architecture': 'CSWin-L/UPerHead', 'epoch': epoch,
                      'input_size': settings['image_size'], 'label_source': description['label_source'],
                      'metrics': validation, 'initial_checkpoint': config['initial_checkpoint'],
                      'seed': config['seed'], 'training_config': settings, 'manifest_sha256': fingerprint}
        if score is not None and score > best:
            best = score
            temporary = output / 'best.pt.tmp'
            torch.save(checkpoint, temporary)
            temporary.replace(output / 'best.pt')
        del checkpoint
        save_json(output / 'history.json', history)
        print(f'CSWin-L epoch {epoch}/{settings["epochs"]}: loss={loss_sum / samples:.4f}, val_dice={score}', flush=True)
    del loss, images, targets, optimizer, model
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    model, checkpoint = load_model(output / 'best.pt', device, modality)
    test = evaluate(model, loaders['test'], device, classes)
    preview(model, resolve(config['data']), [r for r in selected if r['split'] == 'test'], device,
            output.parent / 'patch_previews', settings['image_size'], description['label_source'])
    result = {'input_modality': modality, 'architecture': 'CSWin-L/UPerHead', 'parameters': parameter_count,
              'classes': classes, 'epochs': settings['epochs'], 'samples': dict(Counter(r['split'] for r in selected)),
              'optimizer_steps': updates, 'best_epoch': checkpoint['epoch'], 'test_metrics': test, 'best_val_foreground_dice': best,
              'label_source': description['label_source'], 'doctor_validated': False,
              'patient_identity_confirmed': description.get('patient_identity_confirmed', False),
              'best_checkpoint': str(output / 'best.pt'), 'checkpoint_sha256': sha256(output / 'best.pt'),
              'training_config': settings, 'manifest_sha256': fingerprint, 'initialization': initialization,
              'elapsed_seconds': round(time.monotonic() - start, 1), 'device': str(device)}
    save_json(output / 'result.json', result)
    return result
