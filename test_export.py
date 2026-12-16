"""Small CPU checks for the SceneFun3D submission format."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from export_instances import write_scene


class ExportTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.out = Path(directory.name)
        (self.out / "predicted_masks").mkdir()

    def test_groups_inverse_crop_and_rle(self):
        # Two handles (4), a nearby button (3), a small fragment and background.
        groups = [12, 12, 10, 9, 2]
        xyz = np.repeat([[0., 0, 0], [.10, 0, 0], [.01, 0, 0],
                         [.30, 0, 0], [.11, 0, 0]], groups, axis=0)
        xyz[:, 2] += np.concatenate([np.arange(n) for n in groups]) * .002
        # First handle has two voxels with unequal numbers of points.
        inverse = np.repeat([2, 4, 3, 1, 0, 5], [3, 9, 12, 10, 9, 2])
        probs = np.zeros((6, 10))
        probs[np.arange(6), [4, 3, 4, 4, 4, 0]] = [1., .9, .6, .7, 1., 1.]
        probs[:, 0] += 1. - probs.sum(axis=1)
        crop = np.ones(len(xyz) + 4, dtype=bool)
        crop[[0, 7, 30, 38]] = False
        count = write_scene(self.out, "123456", xyz, crop, probs, inverse)
        self.assertEqual(count, 3)
        expected = [(3, .9, slice(24, 34)), (4, .9, slice(0, 12)), (4, .7, slice(12, 24))]
        lines = (self.out / "123456.txt").read_text().splitlines()
        self.assertEqual(len(lines), len(expected))
        for line, (label, score, selection) in zip(lines, expected):
            name, cid, confidence = line.split()
            self.assertEqual(int(cid), label)
            self.assertAlmostEqual(float(confidence), score)
            runs = np.fromstring((self.out / name).read_text(), dtype=int, sep=" ")
            indices = np.concatenate([np.arange(i - 1, i - 1 + n)
                                      for i, n in runs.reshape(-1, 2)])
            np.testing.assert_array_equal(indices, np.flatnonzero(crop)[selection])

    def test_background_and_invalid_mapping(self):
        xyz = np.zeros((30, 3))
        probs = np.eye(10)[:1]
        inv = np.zeros(30, dtype=int)
        self.assertEqual(write_scene(self.out, "123457", xyz, np.ones(30), probs, inv), 0)
        self.assertEqual((self.out / "123457.txt").read_text(), "")
        with self.assertRaises(ValueError):
            write_scene(self.out, "123458", xyz, np.ones(29), probs, inv)
        with self.assertRaises(ValueError):
            write_scene(self.out, "123459", xyz, np.ones(30), probs, inv - 1)


if __name__ == "__main__":
    unittest.main()
