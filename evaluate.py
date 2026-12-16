"""Stream masks through the official SceneFun3D Task 1 evaluator."""
import json
from pathlib import Path
import sys

import numpy as np

from prepare import OUT

sys.path.insert(0, str(Path("scenefun3d").resolve()))
from eval.functionality_segmentation.eval_utils import eval_script as benchmark
from eval.functionality_segmentation.eval_utils.benchmark_labels import EXCLUDE_ID


class Mask:
    """Materialize just one prediction when the toolkit compares it to zero."""
    def __init__(self, file, keep):
        self.file, self.keep = file, keep
        self.length = int(keep.sum())

    def __len__(self):
        return self.length

    def __array__(self, dtype=None, copy=None):
        runs = np.fromstring(self.file.read_text(), dtype=np.int64, sep=" ").reshape(-1, 2)
        lo = runs[:, 0] - 1
        hi = lo + runs[:, 1]
        if (lo < 0).any() or (hi > len(self.keep)).any() or (hi <= lo).any() or (lo[1:] < hi[:-1]).any():
            raise ValueError(f"Corrupt RLE {self.file}")
        full = np.zeros(len(self.keep), dtype=bool)
        for start, end in zip(lo, hi):
            full[start:end] = True
        return full[self.keep].astype(dtype or bool, copy=False)


class Columns:
    def __init__(self, files, keep):
        self.files, self.keep = files, keep
        self.shape = (int(keep.sum()), len(files))

    def __getitem__(self, index):
        rows, column = index
        assert rows == slice(None)
        return Mask(self.files[column], self.keep)


def match(scene, output):
    target = OUT / "val" / scene
    gt = np.load(target / "gt.npy")
    keep = gt != EXCLUDE_ID
    files, labels, scores = [], [], []
    for line in (output / f"{scene}.txt").read_text().splitlines():
        name, label, score = line.split()
        files.append(output / name)
        labels.append(int(label))
        scores.append(float(score))
    pred = dict(pred_scores=np.asarray(scores), pred_classes=np.asarray(labels, dtype=int),
                pred_masks=Columns(files, keep))
    a, b = benchmark.assign_instances_for_scan(pred, str(target / "gt.txt"))
    return dict(gt=a, pred=b)


def summarize(matches):
    stats = benchmark.compute_averages(benchmark.evaluate_matches(matches))
    benchmark.print_results(stats)
    cases = []
    for scene, groups in matches.items():
        for category, instances in groups["gt"].items():
            for instance in instances:
                n = instance["vert_count"]
                best = max((m["intersection"] / (n + m["vert_count"] - m["intersection"])
                            for m in instance["matched_pred"]), default=0.)
                cases.append(dict(scene=scene, label=category, id=int(instance["instance_id"]),
                                  points=int(n), best_same_class_iou=round(best, 6)))
    valid = lambda x: round(float(x), 6) if np.isfinite(x) else None
    result = {"AP": valid(stats["all_ap"]), "AP50": valid(stats["all_ap_50%"]),
              "AP25": valid(stats["all_ap_25%"]),
              "per_class": {k: {m: valid(x) for m, x in v.items()} for k, v in stats["classes"].items()},
              "prediction_count": {s: sum(map(len, g["pred"].values())) for s, g in matches.items()},
              "ground_truth": cases}
    if result["AP"] is None or not cases:
        raise ValueError("Missing validation ground truth")
    return result


if __name__ == "__main__":
    from prepare import split_ids
    root = Path(sys.argv[1])
    scenes = split_ids("--pilot" in sys.argv[2:])[1]
    print(json.dumps(summarize({s: match(s, root) for s in scenes}), allow_nan=False))
