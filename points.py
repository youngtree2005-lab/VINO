"""Point sampling for train and label-free, deterministic whole-scene inference."""
from functools import lru_cache

import numpy as np
import torch

from prepare import OUT


@lru_cache(maxsize=12)
def arrays(part, scene):
    base = OUT / part / scene
    if not (base / "ready.json").exists():
        raise FileNotFoundError(base)
    names = ["coord", "color", "normal"]
    names += ["segment", "positive"] if part == "train" else ["crop_mask"]
    return {name: np.load(base / (name + ".npy"), mmap_mode="r") for name in names}


def voxels(xyz, inverse=False):
    grid = np.floor((xyz - xyz.min(axis=0)) * 100).astype(np.int32)
    size = grid.max(axis=0).astype(np.int64) + 1
    key = (grid[:, 0].astype(np.int64) * size[1] + grid[:, 1]) * size[2] + grid[:, 2]
    _, idx, *back = np.unique(key, return_index=True, return_inverse=inverse)
    return grid[idx], idx, back[0].reshape(-1) if inverse else None


def features(color, normal, group):
    rgb = color.astype(np.float32) / 255.
    if group != "A":
        rgb -= .5
    return np.concatenate((rgb, normal), axis=1)


def closest(offset, count):
    if len(offset) <= count:
        return np.arange(len(offset))
    d = np.einsum("ij,ij->i", offset, offset)
    return np.argpartition(d, count - 1)[:count]


def sample(scene, group, seed, cap):
    rng = np.random.default_rng(seed)
    data = arrays("train", scene)
    xyz = data["coord"]
    pos = data["positive"]
    if len(pos) and rng.random() < .75:
        anchor = rng.choice(pos)
    else:
        anchor = rng.integers(len(xyz))
    delta = xyz - xyz[anchor]
    ids = closest(delta, cap * 4)
    rng.shuffle(ids)
    theta = rng.uniform(-np.pi, np.pi)
    c, s = np.cos(theta), np.sin(theta)
    rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)
    if rng.random() < .5:
        rot[0] *= -1
    offset = delta[ids] @ rot
    offset *= rng.uniform(.9, 1.1)
    grid, first, _ = voxels(offset)
    kept = closest(offset[first], cap)
    rows = ids[first[kept]]
    feat = features(data["color"][rows], data["normal"][rows] @ rot, group)
    labels = data["segment"][rows].astype(np.int64)
    if (labels < 0).all():
        # A uniform crop can occasionally fall entirely in an excluded region.
        if not len(pos):
            raise ValueError(f"empty supervision in {scene}")
        return sample(scene, group, seed + 1000000, cap)
    return grid[kept], feat, labels


def tiles(grid, cap):
    # Split along the longest dimension at 5 cm token boundaries.
    pending = [np.arange(len(grid))]
    while pending:
        ids = pending.pop()
        if len(ids) <= cap:
            yield ids
            continue
        coarse = grid[ids] // 5
        axis = int(np.ptp(coarse, axis=0).argmax())
        x = coarse[:, axis]
        mid = int(np.median(x))
        left = x < max(mid, int(x.min()) + 1)
        if not left.any() or left.all():
            raise ValueError("Cannot subdivide tile without splitting a token")
        pending.extend([ids[~left], ids[left]])


@torch.inference_mode()
def predict(model, scene, cap=48000):
    data = arrays("val", scene)
    xyz = data["coord"]
    grid, rows, inv = voxels(xyz, inverse=True)
    probs = np.full((len(rows), 10), np.nan, np.float32)
    for ids in tiles(grid, cap):
        take = rows[ids]
        feat = features(data["color"][take], data["normal"][take], model.group)
        logits = model(torch.from_numpy(grid[ids]).cuda(), torch.from_numpy(feat).cuda())
        probs[ids] = logits.softmax(1).cpu().numpy()
    assert np.isfinite(probs).all() and len(inv) == len(xyz)
    return xyz, data["crop_mask"], probs, inv
