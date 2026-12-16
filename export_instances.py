"""Export single-pass VINO predictions to the SceneFun3D Task 1 format."""

from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def components(points, classes, k=32, radius=0.02, min_points=10):
    """Group foreground points in meters using Volt's same-class graph rule."""
    for label in range(1, 10):
        ids = np.flatnonzero(classes == label)
        if len(ids) < min_points:
            continue
        xyz = points[ids]
        distances, neighbours = cKDTree(xyz).query(xyz, k=min(k + 1, len(ids)))
        row, slot = np.nonzero(distances <= radius)
        col = neighbours[row, slot]
        graph = csr_matrix((np.ones(len(row), dtype=bool), (row, col)),
                           shape=(len(ids), len(ids)))
        _, labels = connected_components(graph, directed=False)
        order = np.argsort(labels, kind="stable")
        counts = np.bincount(labels)
        ends = counts.cumsum()
        for group in np.flatnonzero(counts >= min_points):
            yield label, ids[order[ends[group] - counts[group]:ends[group]]]


def encode_runs(raw_ids):
    """Encode sorted zero-based indices as one-based start/length pairs."""
    first = np.r_[0, np.flatnonzero(np.diff(raw_ids) > 1) + 1]
    lengths = np.diff(np.r_[first, len(raw_ids)])
    pairs = np.column_stack((raw_ids[first] + 1, lengths))
    return " ".join(map(str, pairs.ravel()))


def write_scene(output, name, xyz, crop_mask, voxel_probs, inverse):
    """Undo voxel sampling first, then undo the crop to address original PLY rows."""
    crop_mask = np.asarray(crop_mask).reshape(-1)
    inverse = np.asarray(inverse).reshape(-1)
    if not np.isin(crop_mask, [0, 1]).all():
        raise ValueError(f"{name} has a non-binary crop mask")
    raw_ids = np.flatnonzero(crop_mask)
    if xyz.shape != (len(raw_ids), 3) or len(inverse) != len(raw_ids):
        raise ValueError(f"{name} has mismatched cropped coordinates and indices")
    if voxel_probs.ndim != 2 or voxel_probs.shape[1] != 10 or not np.isfinite(voxel_probs).all():
        raise ValueError(f"{name} needs finite probabilities for 10 classes")
    if inverse.dtype.kind not in "iu" or (inverse < 0).any() or (inverse >= len(voxel_probs)).any():
        raise ValueError(f"{name} has invalid voxel indices")
    classes = voxel_probs.argmax(axis=1)[inverse]
    lines = []
    for label, ids in components(xyz, classes):
        mask = Path("predicted_masks") / f"{name}_{len(lines):03d}.txt"
        (output / mask).write_text(encode_runs(raw_ids[ids]), encoding="ascii")
        score = voxel_probs[inverse[ids], label].mean()
        lines.append(f"{mask.as_posix()} {label} {score:.6f}")
    (output / f"{name}.txt").write_text("\n".join(lines), encoding="ascii")
    return len(lines)
