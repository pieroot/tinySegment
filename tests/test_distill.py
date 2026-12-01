"""Distillation data selection, ordering and training setup (no weights or network)."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch import nn

from models.efficientvit_sam_l0.pruned import calibration, distill, distill_data


class DataTests(unittest.TestCase):
    def test_order_excludes_calibration_images_and_is_repeatable(self):
        source = {'images': [{'id': i, 'file_name': f'{i}.jpg', 'width': 4, 'height': 4} for i in range(1, 21)],
                  'annotations': [{'id': i, 'image_id': i, 'iscrowd': 0, 'area': 4, 'bbox': [0, 0, 2, 2]}
                                  for i in range(1, 9)]}
        with patch.dict(calibration.ROLE_COUNTS, {'calib': 3, 'heldout': 2}):
            used = {entry['id'] for entry in calibration.select_images(source)}
            order = distill_data.select_order(source)
            self.assertEqual(order, distill_data.select_order(source))
        ids = [entry['id'] for entry in order]
        self.assertEqual(sorted(ids), sorted(set(range(1, 21)) - used))

    def test_sampler_depends_only_on_seed_and_epoch(self):
        sampler = distill_data.EpochSampler(50, seed=3)
        sampler.epoch = 1
        first = list(sampler)
        self.assertEqual(first, list(sampler))
        self.assertEqual(sorted(index for _, index in first), list(range(50)))
        sampler.epoch = 2
        self.assertNotEqual([index for _, index in first], [index for _, index in sampler])

    def test_flip_mirrors_before_the_transform(self):
        with TemporaryDirectory() as directory:
            images = Path(directory) / distill_data.IMAGE_DIR
            images.mkdir()
            pixels = np.zeros((2, 4, 3), dtype=np.uint8)
            pixels[:, 0] = 255
            Image.fromarray(pixels).save(images / 'a.png')
            entry = {'id': 7, 'file_name': 'a.png', 'width': 4, 'height': 2}
            dataset = distill_data.DistillDataset(directory, [entry], lambda a: torch.from_numpy(a.copy()))
            seen = set()
            for epoch in range(20):
                flipped = dataset.flipped(epoch, 7)
                column = 3 if flipped else 0
                self.assertTrue((dataset[(epoch, 0)][:, column] == 255).all())
                seen.add(flipped)
            self.assertEqual(seen, {True, False})

    def test_missing_images_raise(self):
        with TemporaryDirectory() as directory, self.assertRaisesRegex(FileNotFoundError, 'setup'):
            distill_data.DistillDataset(directory, [{'id': 1, 'file_name': 'a.jpg'}], None)


class TrainingSetupTests(unittest.TestCase):
    def test_learning_rate_warms_up_then_decays_to_floor(self):
        factors = [distill.lr_factor(step, 100, 10) for step in range(101)]
        self.assertAlmostEqual(factors[0], 0.1)
        self.assertAlmostEqual(factors[10], 1.0)
        self.assertTrue(all(a >= b for a, b in zip(factors[10:], factors[11:])))
        self.assertAlmostEqual(factors[-1], 0.01)

    def test_parameter_groups_skip_decay_for_vectors(self):
        model = nn.Sequential(nn.Conv2d(3, 4, 1), nn.BatchNorm2d(4)).requires_grad_(False)
        decay, plain = distill.parameter_groups(model, 0.1)
        self.assertEqual([p.ndim for p in decay['params']], [4])
        self.assertEqual([p.ndim for p in plain['params']], [1, 1, 1])
        self.assertTrue(all(p.requires_grad for p in model.parameters()))

    def test_batchnorm_statistics_are_frozen_unless_updated(self):
        model = nn.Sequential(nn.Conv2d(3, 4, 1), nn.BatchNorm2d(4))
        for update, expected in ((False, False), (True, True)):
            distill.set_training_mode(model, update)
            self.assertTrue(model[0].training)
            self.assertEqual(model[1].training, expected)


if __name__ == '__main__':
    unittest.main()
