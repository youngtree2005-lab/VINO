"""Validate the two official splits and render a compact full-run report."""
import argparse
import json
import math
from pathlib import Path
import re

NAMES = ["rotate", "key_press", "tip_push", "hook_pull", "pinch_pull",
         "hook_turn", "foot_push", "plug_in", "unplug"]
GROUPS = dict(A="Volt-B", B="VINO Stage 2 线性探测", C="VINO Stage 1 微调", D="VINO Stage 2 微调")
METRICS = ["AP", "AP50", "AP25"]


def require(ok, what):
    if not ok:
        raise ValueError(what)


def score(x):
    require(type(x) in (int, float) and math.isfinite(x) and 0 <= x <= 100, "invalid metric")
    return round(float(x), 6)


def collect(root, group, train, val, pilot=False):
    folder = root / group
    cfg, met, done = [json.loads((folder / f"{name}.json").read_text("utf8"))
                      for name in ("config", "metrics", "finished")]
    require(cfg["train"] == train and cfg["val"] == val and cfg["group"] == group == met["group"],
            "wrong splits or model")
    steps = 160 if pilot else 20000
    require(cfg["seed"] == 42 and cfg["steps"] == done["completed_steps"] == steps, "run incomplete")
    require(cfg["gpu"] in (4, 5) and cfg["point_cap"] == 24000, "unexpected config")
    require(met["step"] == done["best_step"] and met["step"] in
            ([160] if pilot else range(4000, 20001, 4000)), "invalid selected step")
    require(set(met["prediction_count"]) == set(val), "incomplete validation")
    require(all(type(k) is int and k >= 0 for k in met["prediction_count"].values()), "bad count")
    require(done["AP"] == met["AP"], "AP mismatch")
    sha = (folder / "sha256.txt").read_text().split()[0]
    require(re.fullmatch("[0-9a-f]{64}", sha), "invalid sha256")
    history = [json.loads(line) for line in (folder / "training.jsonl").read_text().splitlines()]
    stride = 10 if pilot else 100
    require([r["step"] for r in history] == [1] + list(range(stride, steps + 1, stride)), "training history gap")
    losses = [float(r["mean_loss"]) for r in history]
    require(all(math.isfinite(v) and v >= 0 for v in losses), "invalid train loss")
    classes = {k: {m: score(x) if x is not None else None for m in ["ap", "ap50%", "ap25%"]
                   for x in [met["per_class"][k][m]]} for k in NAMES}
    overall = {k: score(met[k]) for k in METRICS}
    for k, m in zip(METRICS, ("ap", "ap50%", "ap25%")):
        valid = [v[m] for v in classes.values() if v[m] is not None]
        require(valid and abs(sum(valid) / len(valid) - overall[k]) < .001, "class average mismatch")
    hard_cases = []
    for case in met["ground_truth"]:
        require(case["scene"] in val and case["label"] in NAMES, "unexpected scene or label")
        iou = float(case["best_same_class_iou"])
        require(0 <= iou <= 1, "invalid IoU")
        if iou < .25:
            hard_cases.append(dict(scene=case["scene"], label=case["label"], id=int(case["id"]),
                                   points=int(case["points"]), iou=round(iou, 6)))
    hard_cases.sort(key=lambda x: -x["points"])
    return dict(**overall, best_step=int(met["step"]), sha256=sha, classes=classes,
                predictions=sum(met["prediction_count"].values()), examples=hard_cases[:3],
                loss={int(r["step"]): round(v, 6) for r, v in zip(history, losses)})


def render(data):
    text = ["## 完整划分", "", "官方训练集 200 个场景，验证集 30 个场景。每组训练 20,000 步，每 4,000 步评测一次，按验证 AP 选择检查点。表中均为百分制实测值。", "",
            "| 组别 | 步数 | AP | AP50 | AP25 |", "| --- | ---: | ---: | ---: | ---: |"]
    for g, title in GROUPS.items():
        row = data[g]
        text.append(f"| {g} {title} | {row['best_step']} | " +
                    " | ".join(f"{row[k]:.3f}" for k in METRICS) + " |")
    gaps = [data["D"]["AP"] - data[g]["AP"] for g in "ABC"]
    text += ["", "主实验 D 相对 A、B、C 的 AP 差值分别为 " +
             "、".join(f"{x:+.3f}" for x in gaps) + " 个百分点。",
             "", "[逐类指标、损失记录及权重 SHA-256](results/full/summary.json)。服务器权重路径为 \x60runs/full/<组别>/best.pth\x60。"]
    for x in data["D"]["examples"]:
        text.append(f"\n- 场景 {x['scene']} 中 {x['label']} 实例 {x['id']} 有 {x['points']} 个点，同类最高 IoU 为 {x['iou']:.3f}。")
    return "\n".join(text) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs/full"))
    parser.add_argument("--lists", type=Path, default=Path("scenefun3d/benchmark_file_lists"))
    parser.add_argument("--pilot-check", action="store_true")
    args = parser.parse_args()
    train, val = [(args.lists / f"{s}_scenes.txt").read_text().split() for s in ("train", "val")]
    require(len(train) == 200 and len(val) == 30 and len(set(train + val)) == 230 and
            all(re.fullmatch(r"\d{6}", s) for s in train + val), "official splits required")
    if args.pilot_check:
        train, val = train[:4], val[:1]
    data = {g: collect(args.runs, g, train, val, args.pilot_check) for g in GROUPS}
    if args.pilot_check:
        print("Pilot checks passed")
        return
    root = Path(__file__).resolve().parent
    report = root / "results.md"
    previous, separator, _ = report.read_text("utf8").partition("## 完整划分")
    require(separator, "missing full-run section")
    out = root / "results/full"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(data, allow_nan=False, indent=2) + "\n", encoding="utf8")
    report.write_text(previous + render(data), encoding="utf8")


if __name__ == "__main__":
    main()
