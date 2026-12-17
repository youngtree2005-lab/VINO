"""Independently load and evaluate one saved Task 1 checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch

from ablations import GROUPS
from models import Segmenter, check_gpu
from prepare import split_ids
from train import validate, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=list(GROUPS))
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--sha256", help="expected SHA-256 if not available in the run directory")
    args = parser.parse_args()
    check_gpu()
    group = args.group
    folder = Path("runs") / ("pilot" if args.pilot else "full") / group
    path = folder / "best.pth"
    expected = args.sha256 or (folder / "sha256.txt").read_text().split()[0]
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != expected:
        raise ValueError("Checkpoint hash mismatch")
    saved = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    train, val = split_ids(args.pilot)
    if saved["config"]["group"] != group or saved["config"]["train"] != train or saved["config"]["val"] != val:
        raise ValueError("Checkpoint split or model mismatch")
    model = Segmenter(group)
    model.load_state_dict(saved["model"], strict=True)
    metrics = validate(model.cuda(), val, folder / "recheck")
    write_json(folder / "recheck.json", metrics)
    previous = json.loads((folder / "metrics.json").read_text())
    if saved["step"] != previous["step"] or previous["group"] != group:
        raise ValueError("Mismatched checkpoint and selected metrics")
    for key in ("AP", "AP50", "AP25"):
        np.testing.assert_allclose(metrics[key], previous[key], atol=.001, rtol=0.)
    print(f"Verified {group} at step {saved['step']}: {digest}")


if __name__ == "__main__":
    main()
