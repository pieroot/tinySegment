"""Unlabeled COCO train2017 images for distillation (``distill.py``).

``setup`` shuffles every train2017 image that is not one of the 768 calibration images (so the
calibration "heldout" role stays unseen) with a seeded generator, writes that whole order to
``annotations/distill_train2017.json`` and fetches the first ``--images`` of it into
``train2017_distill/``. Because training sets are prefixes of one order, a smaller run's images are a
subset of a larger run's. No labels are used: the targets come from the teacher.

    python -m models.efficientvit_sam_l0.pruned.distill_data --images 10000 [--coco-root DIR]
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random

import torch

from models.efficientvit_sam_l0.pruned import calibration

MANIFEST_FILE = Path('annotations') / 'distill_train2017.json'
IMAGE_DIR = 'train2017_distill'
SEED = 0


def select_order(source, seed=SEED):
    """Every non-calibration image of the official annotations, in seeded shuffled order."""
    excluded = {entry['id'] for entry in calibration.select_images(source)}
    images = sorted((image for image in source['images'] if image['id'] not in excluded),
                    key=lambda image: image['id'])
    random.Random(seed).shuffle(images)
    return [{key: image[key] for key in ('id', 'file_name', 'width', 'height')} for image in images]


def read_entries(root, count):
    """The first ``count`` manifest entries."""
    path = Path(root) / MANIFEST_FILE
    manifest = calibration.read_manifest(path)
    header = {'split': 'train2017', 'seed': SEED,
              'source_annotations_sha256': calibration.TRAIN_ANNOTATIONS_SHA256}
    if any(manifest.get(key) != value for key, value in header.items()):
        raise ValueError(f'{path} does not match the distillation selection; move it aside and rerun setup')
    if not 0 < count <= len(manifest['images']):
        raise ValueError(f'images must be between 1 and {len(manifest["images"])}, not {count}')
    return manifest['images'][:count]


def entries_digest(entries):
    return hashlib.sha256(json.dumps([e['id'] for e in entries], separators=(',', ':')).encode()).hexdigest()


def setup(coco_root, count, workers=16):
    """Write the manifest if needed, then fetch and verify the first ``count`` images."""
    from tqdm import tqdm
    from models.efficientvit_sam_l0.evaluation.coco_data import BASE_URL, download, prepare_file, read_image

    root = Path(coco_root if coco_root is not None else calibration.default_coco_root()).expanduser()
    path = root / MANIFEST_FILE
    if not path.is_file():
        manifest = {'split': 'train2017', 'seed': SEED,
                    'source_annotations_sha256': calibration.TRAIN_ANNOTATIONS_SHA256,
                    'images': select_order(calibration.read_source(root))}
        # Written through a temporary name; os.replace also works where hard links do not.
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(manifest), encoding='utf-8')
        temporary.replace(path)
    entries = read_entries(root, count)

    def prepare(entry):
        name = entry['file_name']
        try:
            prepare_file(root / IMAGE_DIR / name,
                         lambda stream: download(f'{BASE_URL}/train2017/{name}', stream),
                         lambda file: read_image(file, entry))
        except (OSError, ValueError) as exc:
            raise RuntimeError(f'Distillation setup failed for image {entry["id"]} ({name}): {exc}. '
                               'Rerun setup; finished images are kept.') from exc

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for _ in tqdm(pool.map(prepare, entries), total=len(entries), desc='Setup distillation', unit='image'):
            pass
    return root


class DistillDataset(torch.utils.data.Dataset):
    """Network inputs ``(3, 512, 512)``, indexed by ``(epoch, position)`` from ``EpochSampler``.

    Preprocessing is the model's own ``transform``. With ``flip``, an image is mirrored with
    probability 0.5 before the transform (so the padding stays at the bottom and right). The choice
    depends only on the seed, epoch and image id, so a resumed run repeats it.
    """

    def __init__(self, root, entries, transform, *, flip=True, seed=SEED):
        self.directory = Path(root) / IMAGE_DIR
        self.entries, self.transform, self.flip, self.seed = entries, transform, flip, seed
        missing = [e['file_name'] for e in entries if not (self.directory / e['file_name']).is_file()]
        if missing:
            raise FileNotFoundError(f'{len(missing)} distillation images are missing from {self.directory}, '
                                    f'for example {missing[:3]}. Run the distill_data setup command.')

    def __len__(self):
        return len(self.entries)

    def flipped(self, epoch, image_id):
        return self.flip and random.Random(f'{self.seed}:{epoch}:{image_id}').random() < 0.5

    def __getitem__(self, key):
        epoch, index = key
        entry = self.entries[index]
        rgb = calibration.load_rgb(self.directory / entry['file_name'], entry['width'], entry['height'])
        if self.flipped(epoch, entry['id']):
            rgb = rgb[:, ::-1].copy()
        return self.transform(rgb).to(torch.float32)


class EpochSampler(torch.utils.data.Sampler):
    """A permutation fixed by ``(seed, epoch)``; set ``epoch`` before iterating."""

    def __init__(self, count, seed=SEED):
        self.count, self.seed, self.epoch = count, seed, 0

    def __len__(self):
        return self.count

    def __iter__(self):
        order = list(range(self.count))
        random.Random(f'{self.seed}:{self.epoch}').shuffle(order)
        return iter([(self.epoch, index) for index in order])


def main(argv=None):
    parser = argparse.ArgumentParser(description='Fetch the unlabeled train2017 images used for distillation.')
    parser.add_argument('--images', type=int, default=10000)
    parser.add_argument('--coco-root', type=Path, help='Data root (default: $COCO_ROOT, else the COCO cache)')
    parser.add_argument('--workers', type=int, default=16, help='Parallel downloads')
    args = parser.parse_args(argv)
    try:
        root = setup(args.coco_root, args.images, args.workers)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f'{exc}\n')
    print(f'Prepared {args.images} distillation images at {root}')


if __name__ == '__main__':
    main()
