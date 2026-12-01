"""Distill the unpruned EfficientViT-SAM L0 image encoder into a pruned one.

The teacher is the verified baseline checkpoint and the student a ``model.pt`` written by
``surgery.save_pruned``. Only the student's image encoder is trained, to match the teacher's image
embedding (per-image squared error divided by the teacher embedding's energy, the
``embedding_nmse`` of the pruning build). The prompt encoder and mask decoder stay frozen. The
training images are unlabeled (``distill_data.py``).

By default the BatchNorm running statistics stay as the build recalibrated them (the layers run in
eval mode; their weights and biases are still trained), so training and inference compute the same
function. ``--update-bn`` trains them in the usual way instead, with per-batch statistics, and
re-estimates the running statistics on ``--bn-images`` training images after each epoch.

Before training and after each epoch, the student is scored on calibration "heldout" images
(train2017, never trained on): embedding NMSE and the mean box-prompted mask IoU against ground
truth. This IoU is a proxy; accuracy claims come from ``evaluate.py`` on val2017.

``OUT`` receives ``state.pt`` (resume state, written after every epoch), ``history.json``, and the
pruned-format models ``last/model.pt`` and ``best/model.pt`` (highest heldout mask IoU, the
undistilled student included). Rerunning the same command resumes after the last finished epoch.

    python -m models.efficientvit_sam_l0.pruned.distill --student runs/pruning/models/NAME/model.pt \\
        --out runs/distill/NAME --images 10000 --epochs 10 --device cuda
"""
import argparse
import json
import math
import os
from pathlib import Path
import time

import torch

from models.efficientvit_sam_l0.pruned import distill_data
from models.efficientvit_sam_l0.pruned.calibration import CalibrationSet
from models.efficientvit_sam_l0.pruned.importance import embedding_nmse, mask_logits
from models.efficientvit_sam_l0.pruned.loader import load_pruned_model, read_pruned
from models.efficientvit_sam_l0.pruned.reconstruct import recalibrate_bn
from models.efficientvit_sam_l0.pruned.surgery import save_pruned
from models.stage import device_for
from models.storage import MANIFEST, same_file, sha256
from tinysegment import load_segmenter

STATE_FORMAT = 'tinysegment-distill-state/v1'
# Settings that must match for a run to resume.
IDENTITY = ('student_sha256', 'teacher_sha256', 'images_sha256', 'images', 'epochs', 'batch_size', 'lr',
            'weight_decay', 'warmup', 'clip', 'flip', 'seed', 'amp', 'val_images', 'update_bn', 'bn_images')


def parameter_groups(encoder, weight_decay):
    """Decay convolution and linear weights only, not biases or normalization parameters."""
    decay, plain = [], []
    for parameter in encoder.parameters():
        parameter.requires_grad_(True)
        (decay if parameter.ndim > 1 else plain).append(parameter)
    return [{'params': decay, 'weight_decay': weight_decay}, {'params': plain, 'weight_decay': 0.0}]


def lr_factor(step, total, warmup_steps, floor=0.01):
    """Linear warmup, then cosine decay to ``floor`` times the peak rate."""
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = min(1.0, (step - warmup_steps) / max(1, total - warmup_steps))
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress))


def box_ious(model, embedding, record):
    """IoU of each box-prompted mask with its ground truth, at the original image size."""
    logits = mask_logits(model, embedding, record['boxes'].to(embedding.device))
    masks = model.postprocess_masks(logits, record['input_size'], record['original_size'])
    predicted = masks[:, 0] > model.mask_threshold
    truth = record['masks'].to(embedding.device)
    union = (predicted | truth).flatten(1).sum(1)
    return ((predicted & truth).flatten(1).sum(1) / union.clamp_min(1)).tolist()


@torch.inference_mode()
def teacher_reference(teacher, data, device):
    """Teacher embeddings (kept on the CPU) and the teacher's mean mask IoU on ``data``."""
    embeddings, ious = [], []
    for record in data:
        embedding = teacher.image_encoder(record['x'].to(device))
        if len(record['boxes']):
            ious.extend(box_ious(teacher, embedding, record))
        embeddings.append(embedding.cpu())
    return embeddings, sum(ious) / len(ious) if ious else float('nan')


@torch.inference_mode()
def validate(student, data, references, device):
    student.eval()
    nmse, ious = 0.0, []
    for record, reference in zip(data, references, strict=True):
        embedding = student.image_encoder(record['x'].to(device))
        nmse += float(embedding_nmse(embedding.cpu(), reference).sum())
        if len(record['boxes']):
            ious.extend(box_ious(student, embedding, record))
    return {'nmse': nmse / len(references), 'miou': sum(ious) / len(ious) if ious else float('nan')}


def set_training_mode(encoder, update_bn):
    """Train mode, with the BatchNorm layers kept in eval mode unless ``update_bn``."""
    encoder.train()
    if not update_bn:
        for module in encoder.modules():
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                module.eval()


def train_epoch(student, teacher, loader, optimizer, scheduler, scaler, *, device, amp, clip, update_bn,
                log_every, log):
    encoder = student.image_encoder
    set_training_mode(encoder, update_bn)
    total, steps, skipped, waiting = 0.0, 0, 0, 0.0
    started = mark = time.perf_counter()
    for x in loader:
        waiting += time.perf_counter() - mark
        x = x.to(device, non_blocking=True)
        # The teacher runs in float32, so its targets are those of the baseline model.
        with torch.no_grad():
            target = teacher.image_encoder(x)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            output = encoder(x)
        error = (output.float() - target).pow(2).flatten(1).sum(1)
        loss = (error / target.pow(2).flatten(1).sum(1).clamp_min(1e-12)).mean()
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(encoder.parameters(), clip)
        scale = scaler.get_scale()
        scaler.step(optimizer)  # Skipped by the scaler when a gradient is not finite.
        scaler.update()
        scheduler.step()
        value = float(loss.detach())
        if not math.isfinite(value):
            raise RuntimeError(f'Loss became {value}; lower --lr or pass --no-amp')
        skipped += int(scaler.get_scale() < scale)
        total += value
        steps += 1
        if log_every and steps % log_every == 0:
            elapsed = time.perf_counter() - started
            log(f'  step {steps}/{len(loader)}  loss {total / steps:.5f}  grad {float(norm):.3g}  '
                f'{steps * loader.batch_size / elapsed:.1f} images/s  data wait {100 * waiting / elapsed:.0f}%')
        mark = time.perf_counter()
    seconds = time.perf_counter() - started
    return {'loss': total / steps, 'seconds': seconds, 'images_per_second': steps * loader.batch_size / seconds,
            'data_wait_fraction': waiting / seconds, 'skipped_steps': skipped}


def _atomic_save(payload, path):
    temporary = path.with_name(f'.{path.name}.tmp')
    torch.save(payload, temporary)
    os.replace(temporary, path)


def _export(student, path, parent_meta, settings, row):
    """Save the encoder weights in the pruned format, loadable as the ``pruned`` variant."""
    meta = {'name': path.parent.name, 'distillation': {**settings, 'result': row},
            'baseline': {'sha256': settings['teacher_sha256']}, 'parent': parent_meta}
    save_pruned(student, path, meta=meta)


def distill(student_path, out, *, coco_root=None, images=10000, epochs=10, batch_size=16, lr=1e-6,
            weight_decay=0.01, warmup=0.05, clip=1.0, flip=True, seed=0, amp=True, val_images=256,
            update_bn=False, bn_images=512, workers=2, device='cuda', weights_dir=None, log_every=50, stop_after=None, log=print):
    """Train and return the history rows. ``stop_after`` ends early after that many finished epochs."""
    if min(images, epochs, batch_size) < 1 or val_images < 1 or lr <= 0:
        raise ValueError('images, epochs, batch_size, val_images and lr must be positive')
    if bn_images < 1:
        raise ValueError('bn_images must be positive')
    if batch_size > images:
        raise ValueError(f'batch_size {batch_size} exceeds the {images} training images')
    device = device_for(device)
    amp = bool(amp) and device.type == 'cuda'
    out, student_path = Path(out), Path(student_path).expanduser()
    for name in ('last', 'best'):
        if same_file(student_path, out / name / 'model.pt'):
            raise ValueError(f'--student must not be an output of this run: {student_path}')
    torch.manual_seed(seed)
    root = Path(coco_root) if coco_root is not None else distill_data.calibration.default_coco_root()
    entries = distill_data.read_entries(root, images)

    teacher = load_segmenter(weights_dir=weights_dir, device=str(device)).model.eval().requires_grad_(False)
    parent = read_pruned(student_path)
    student = load_pruned_model(student_path, device=str(device)).requires_grad_(False)
    settings = {'student_sha256': sha256(student_path), 'teacher_sha256': MANIFEST['segmenter']['sha256'],
                'images_sha256': distill_data.entries_digest(entries), 'images': images, 'epochs': epochs,
                'batch_size': batch_size, 'lr': lr, 'weight_decay': weight_decay, 'warmup': warmup, 'clip': clip,
                'flip': flip, 'seed': seed, 'amp': amp, 'val_images': val_images,
                'update_bn': update_bn, 'bn_images': bn_images}

    dataset = distill_data.DistillDataset(root, entries, teacher.transform, flip=flip, seed=seed)
    sampler = distill_data.EpochSampler(len(dataset), seed)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, sampler=sampler, num_workers=workers, drop_last=True,
        pin_memory=device.type == 'cuda')
    heldout = CalibrationSet(root, 'heldout', limit=val_images)

    optimizer = torch.optim.AdamW(parameter_groups(student.image_encoder, weight_decay), lr=lr)
    total_steps = epochs * len(loader)
    warmup_steps = max(1, round(warmup * total_steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: lr_factor(step, total_steps, warmup_steps))
    scaler = torch.amp.GradScaler(device.type, enabled=amp)

    out.mkdir(parents=True, exist_ok=True)
    state_path = out / 'state.pt'
    state = None
    if state_path.is_file():
        state = torch.load(state_path, map_location='cpu', weights_only=True)
        if state.get('format') != STATE_FORMAT:
            raise ValueError(f'{state_path} is not a {STATE_FORMAT} file')
        changed = [key for key in IDENTITY if state['settings'][key] != settings[key]]
        if changed:
            raise ValueError(f'{state_path} was written with other settings ({", ".join(changed)}); '
                             'use a new --out')
        student.image_encoder.load_state_dict(state['encoder'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        scaler.load_state_dict(state['scaler'])
        log(f'resuming after epoch {state["epoch"]}')

    log(f'teacher reference on {len(heldout)} heldout images')
    references, teacher_miou = teacher_reference(teacher, heldout, device)
    if state is None:
        history = [{'epoch': 0, 'teacher_miou': teacher_miou,
                    **validate(student, heldout, references, device)}]
        log(f'epoch 0 (not distilled): nmse {history[0]["nmse"]:.5f}  '
            f'mIoU {100 * history[0]["miou"]:.2f}  teacher mIoU {100 * teacher_miou:.2f}')
        _export(student, out / 'best' / 'model.pt', parent.get('meta', {}), settings, history[0])
        start, best = 0, history[0]['miou']
    else:
        history, start, best = state['history'], state['epoch'], state['best']

    last_epoch = epochs if stop_after is None else min(epochs, stop_after)
    for epoch in range(start + 1, last_epoch + 1):
        sampler.epoch = epoch
        log(f'epoch {epoch}/{epochs}')
        row = {'epoch': epoch, **train_epoch(student, teacher, loader, optimizer, scheduler, scaler,
                                             device=device, amp=amp, clip=clip, update_bn=update_bn,
                                             log_every=log_every, log=log)}
        if update_bn:
            # The statistics tracked during training lag behind the weights.
            count = min(bn_images, len(dataset))
            inputs = (dataset[(epoch, index)][None].to(device) for index in range(count))
            recalibrate_bn(student, inputs, count, batch_size=batch_size)
        row.update(validate(student, heldout, references, device))
        history.append(row)
        log(f'epoch {epoch}: loss {row["loss"]:.5f}  heldout nmse {row["nmse"]:.5f}  '
            f'mIoU {100 * row["miou"]:.2f} (teacher {100 * teacher_miou:.2f})  '
            f'{row["seconds"] / 60:.1f} min')
        _export(student, out / 'last' / 'model.pt', parent.get('meta', {}), settings, row)
        if row['miou'] > best:
            best = row['miou']
            _export(student, out / 'best' / 'model.pt', parent.get('meta', {}), settings, row)
        # Written last: an interrupted epoch is repeated from the previous state.
        _atomic_save({'format': STATE_FORMAT, 'settings': settings, 'epoch': epoch, 'best': best,
                      'history': history, 'encoder': student.image_encoder.state_dict(),
                      'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                      'scaler': scaler.state_dict()}, state_path)
        (out / 'history.json').write_text(json.dumps({'settings': settings, 'history': history}, indent=2) + '\n',
                                          encoding='utf-8')
    return history


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--student', required=True, type=Path, help='Pruned model.pt to start from')
    parser.add_argument('--out', required=True, type=Path, help='Run directory; rerun to resume')
    parser.add_argument('--coco-root', type=Path, help='Data root (default: $COCO_ROOT, else the COCO cache)')
    parser.add_argument('--images', type=int, default=10000)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=1e-6, help='Peak AdamW rate')
    parser.add_argument('--weight-decay', type=float, default=0.01)
    parser.add_argument('--warmup', type=float, default=0.05, help='Warmup as a fraction of all steps')
    parser.add_argument('--clip', type=float, default=1.0, help='Gradient norm limit')
    parser.add_argument('--no-flip', dest='flip', action='store_false')
    parser.add_argument('--no-amp', dest='amp', action='store_false', help='Train in float32')
    parser.add_argument('--update-bn', action='store_true',
                        help='Update the BatchNorm running statistics (default: frozen)')
    parser.add_argument('--bn-images', type=int, default=512,
                        help='With --update-bn, images used to re-estimate the statistics after each epoch')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--val-images', type=int, default=256)
    parser.add_argument('--workers', type=int, default=2, help='Data loader processes')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--weights-dir', type=Path, help='Alternate store for the baseline checkpoint')
    parser.add_argument('--log-every', type=int, default=50)
    parser.add_argument('--stop-after', type=int, help='Stop after this epoch; rerun without it to continue')
    args = vars(parser.parse_args(argv))
    student, out = args.pop('student'), args.pop('out')
    try:
        distill(student, out, log=lambda message: print(message, flush=True), **args)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f'{exc}\n')


if __name__ == '__main__':
    main()
