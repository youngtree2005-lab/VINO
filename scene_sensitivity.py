"""Sensitivity of the selected scores to leaving out one validation scene.

This re-scores fixed predictions. No retraining and no new checkpoint selection.
"""

import argparse
from pathlib import Path

import numpy as np

from compare_ablations import GROUPS, SCORES, read, require, write_csv


def scores(evaluate_matches, matches):
    ap = evaluate_matches(matches)[0] * 100.
    require(ap.shape==(9,10), "unexpected evaluation grid")
    return dict(AP=float(np.nanmean(ap[:,:9])), AP50=float(np.nanmean(ap[:,0])),
                AP25=float(np.nanmean(ap[:,9])), AP75=float(np.nanmean(ap[:,5])))


def rescore(evaluate_matches, matches, original):
    full = scores(evaluate_matches,matches)
    require(len(matches)==30 and all(abs(full[k]-original[k])<=5.01e-7 for k in SCORES),
            "could not reproduce full selection")
    omit = {scene:scores(evaluate_matches,{k:v for k,v in matches.items() if k!=scene})
            for scene in matches}
    return full, omit


def export_sensitivity(records, out):
    out.mkdir(parents=True,exist_ok=True)
    rows = []
    for g,(full,omit) in records.items():
        for ref in "DA":
            if g==ref:
                continue
            other,without = records[ref]
            for metric in full:
                changes = [v[metric]-without[s][metric] for s,v in omit.items()]
                rows.append(dict(group=g, reference=ref, metric=metric, score=round(full[metric],6),
                       full_delta=round(full[metric]-other[metric],6),
                       omitted_positive=sum(x>1e-9 for x in changes),
                       omitted_negative=sum(x< -1e-9 for x in changes),
                       omissions=len(changes), min_delta=round(min(changes),6),
                       max_delta=round(max(changes),6)))
    write_csv(out/"scene_sensitivity.csv", rows)


def main():
    from evaluate import benchmark, match
    from prepare import split_ids
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs",type=Path,default=Path("runs/full"))
    ap.add_argument("--out",type=Path,default=Path(__file__).parent/"results/ablations")
    args = ap.parse_args()
    val = split_ids()[1]
    records = {}
    for group in GROUPS:
        folder = args.runs/group
        saved = read(folder/"metrics.json")
        pred = folder/f"pred-{saved['step']}"
        matches = {s:match(s,pred) for s in val}
        records[group] = rescore(benchmark.evaluate_matches,matches,saved)
        print(group, records[group][0], flush=True)
    export_sensitivity(records,args.out)


if __name__=="__main__":
    main()
