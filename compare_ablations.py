"""Validate the paired Task 1 runs, then export full, equal-budget and class comparisons.

This program needs only Python's standard library. Give it the absolute or
relative path to runs/full. Optional --archive handles the local mirrored layout.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import mean

GROUPS = "ADEFGH"
NAMES = dict(A="Volt-B", D="VINO Stage 2", E="40k", F="decoder LR 5e-4",
             G="encoder LR 1e-4", H="Tversky")
SCORES = ("AP", "AP50", "AP25")
KEYS = ("ap", "ap50%", "ap25%")
CLASSES = ("rotate", "key_press", "tip_push", "hook_pull", "pinch_pull",
           "hook_turn", "foot_push", "plug_in", "unplug")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def total(g):
    return 40000 if g == "E" else 20000


def triple(m):
    return {k: m[k] for k in SCORES}


def signature(metrics):
    return {(row["scene"], row["id"]): (row["label"], row["points"])
            for row in metrics["ground_truth"]}


def check_scores(g, m, val, gt):
    require(m["group"] == g and set(m["prediction_count"]) == set(val),
            f"{g} validation split or model")
    require(all(type(n) is int and n >= 0 for n in m["prediction_count"].values()), "prediction count")
    require(len(m["ground_truth"]) == len(gt) == 561 and signature(m) == gt, f"{g} GT mismatch")
    require(all(0 <= x["best_same_class_iou"] <= 1 for x in m["ground_truth"]), "invalid IoU")
    require(set(m["per_class"]) == set(CLASSES), "label set")
    for overall, field in zip(SCORES, KEYS):
        values = [m["per_class"][c][field] for c in CLASSES]
        require(all(0 <= x <= 100 for x in values) and abs(mean(values) - m[overall]) <= 1.01e-6,
                f"{g} invalid class mean for {overall}")


def expected_lr(peak, step, steps):
    # The training record is logged immediately AFTER OneCycleLR.step().
    warm = .05 * steps - 1
    if step <= warm:
        start, end, fraction = peak / 10, peak, step / warm
    else:
        start, end, fraction = peak, peak / 10000, (step - warm) / (steps - 1 - warm)
    return end + (start - end) / 2 * (1 + math.cos(math.pi * fraction))


def checks_logs(g, history, ref):
    require([r["step"] for r in history] == [1, *range(100, total(g)+1, 100)], f"{g} history gap")
    expected = {"A": [3e-4], "F": [5e-5, 5e-4, 1e-3], "G": [1e-4, 1e-3]}.get(g, [5e-5, 1e-3])
    for row in history:
        require(all(math.isfinite(row[key]) for key in ("mean_loss", "last_grad_norm", "seconds")),
                f"{g} non-finite measurements")
        lr = sorted(expected_lr(p, row["step"], total(g)) for p in expected for _ in range(2))
        require(len(lr) == len(row["lr"]) and all(
            math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-13) for a,b in zip(lr, sorted(row["lr"]))),
            f"{g} learning rate mismatch at {row['step']}")
        if g == "H":
            require(0 <= row["mean_tversky"] <= 1, "missing or invalid H loss")
    for x, y in zip(history, ref):
        require((x["step"],x["last_scene"],x["last_fg"]) == (y["step"],y["last_scene"],y["last_fg"]),
                f"{g} logged crop mismatch at {x['step']}")


def check_official(path, m):
    fields = {name:[m["per_class"][name][k] for k in KEYS] for name in CLASSES}
    fields["average"] = [m[k] for k in SCORES]
    for line in path.read_text(encoding="utf8").splitlines():
        key, sep, scores = line.partition(":")
        if sep and key.strip() in fields:
            actual = list(map(float,scores.split()))
            expected = fields.pop(key.strip())
            require(len(actual)==3 and all(abs(x-y)<=.000501 for x,y in zip(actual,expected)),
                    f"{path} CLI discrepancy for {key}")
    require(not fields, f"{path} missing CLI scores {list(fields)}")


def run_dir(args,g):
    folder = args.runs / g
    return folder / str(total(g)) if args.archive else folder


def read_history(root):
    return [json.loads(line) for line in (root/"training.jsonl").read_bytes().splitlines()]


def audit(args, groups=GROUPS):
    d = run_dir(args,"D")
    ref = read(d/"config.json")
    gt = signature(read(d/"metrics.json"))
    base_log = read_history(d)
    require(ref["seed"]==42 and ref["point_cap"]==24000 and ref["voxel_m"]==.01, "D configuration")
    for part, n in (("train",200),("val",30)):
        ids = (args.lists/f"{part}_scenes.txt").read_text().split()
        require(ref[part]==ids and len(set(ids))==len(ids)==n, f"unexpected {part} split")
    require(not set(ref["train"]) & set(ref["val"]), "train/val overlap")
    results = {}
    for g in groups:
        root = run_dir(args,g)
        cfg = read(root/"config.json")
        require(cfg["group"]==g and cfg["steps"]==total(g) and cfg["gpu"] in (4,5), f"{g} configuration")
        require(all(cfg[k]==v for k,v in ref.items() if k not in ("steps","group","gpu","initialization")),
                f"{g} unexpected data or inference change")
        if g != "A":
            require(cfg["initialization"]==ref["initialization"] and cfg["initialization"]["source"]=="stage2",
                    f"{g} different initialization")
        else:
            require(cfg["initialization"]["source"]=="volt","A initialization")
        if g in "EFGH":
            spec = cfg["ablation"]
            require(spec["peak_lr"]==dict(encoder=1e-4 if g=="G" else 5e-5,
                    decoder=5e-4 if g=="F" else 1e-3,head=.001) and spec["total_steps"]==total(g)
                    and spec["weight_decay"]==.1 and spec["scheduler"]=="OneCycleLR"
                    and spec["warmup_fraction"]==.05 and spec["validation_every"]==4000,
                    f"{g} ablation definition")
            require(("tversky" in spec)==(g=="H"), f"{g} wrong extra loss")
            if g=="H":
                tv = spec["tversky"]
                require(tv["coefficient"]==1 and tv["alpha_fp"]==
                        {c:{"pinch_pull":.7,"hook_turn":.3}.get(c,.5) for c in CLASSES}, "H weights")
        history = read_history(root)
        checks_logs(g,history,base_log)
        curve = []
        for s in range(4000,total(g)+1,4000):
            m = read(root/f"metrics-{s}.json")
            check_scores(g,m,ref["val"],gt)
            require(m["step"]==s,f"{g} validation step")
            curve.append(m)
        best = max(curve,key=lambda m:m["AP"])
        done = read(root/"finished.json")
        require(best==read(root/"metrics.json") and best["step"]==done["best_step"]
                and done["AP"]==best["AP"] and done["completed_steps"]==total(g), f"{g} selection")
        digest = (root/"sha256.txt").read_text().split()[0]
        require(re.fullmatch("[a-f0-9]{64}", digest), f"{g} bad digest")
        if args.hash_weights:
            require(sha(root/"best.pth")==digest,f"{g} best weight checksum")
        if args.archive:
            manifest = read(root/"manifest.json")
            require((manifest["step"], manifest["group"],manifest["best_step"]) ==
                    (total(g),g,best["step"]) and manifest["files"]["best.pth"]==digest, f"{g} manifest")
            for filename,expected in manifest["files"].items():
                require(Path(filename).name==filename and filename not in (".",".."),"unsafe file name")
                if filename!="best.pth" and (args.hash_weights or not filename.endswith(".pth")):
                    require(sha(root/filename)==expected,f"{g} backup checksum {filename}")
        extra = args.reference/g if args.archive and g in "AD" else root
        rerun = read(extra/"recheck.json")
        deltas = {k:abs(best[k]-rerun[k]) for k in SCORES}
        require(max(deltas.values())<=.001 and signature(rerun)==gt and
                set(rerun["prediction_count"])==set(ref["val"]),f"{g} reload mismatch")
        if (extra/"verification.json").is_file():
            evidence = read(extra/"verification.json")
            require(evidence["sha256"]==digest and evidence["group"]==g and evidence["validated"]==30,
                    f"{g} bad verification")
        cli = extra/"official.txt"
        if not cli.exists() and not args.archive:
            logs = args.logs/("efgh" if g in "EFGH" else "")
            cli = logs/f"official-{g}-{best['step']}.txt"
        check_official(cli,best)
        results[g] = dict(best=best,curve=curve,history=history,sha256=digest,gpu=cfg["gpu"],reload_error=deltas,
                          training_records=len(history),cli=cli,config=cfg.get("ablation"),
                          peak_mib=max(row["peak_mib"] for row in history),
                          logged_training_seconds=round(sum(row["seconds"] for row in history),3))
        print(f"{g} {len(curve)} full validations, selected {best['step']}: {triple(best)}")
    return results


def write_csv(path,rows):
    with path.open("w",encoding="utf8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def comparison_chart(results,path):
    """Independent scales with a common zero and a D reference in every panel."""
    palette = dict(A="#506780",D="#0a7561",E="#2359bb",F="#b54d1b",G="#8033ab",H="#ab2763")
    height = 164 + 49*len(results)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 {height}" role="img" aria-labelledby="title desc">',
           '<title id="title">SceneFun3D Task 1 validation results</title>',
           '<desc id="desc">Each row uses one checkpoint selected by validation AP. A dashed vertical line shows group D. Hollow markers show step 20,000 when a different checkpoint was selected.</desc>',
           f'<rect width="1120" height="{height}" rx="14" fill="#f7fafc"/>',
           '<g font-family="Arial, sans-serif" fill="#183249">',
           '<text x="30" y="38" font-size="24" font-weight="bold">SceneFun3D Task 1</text>',
           '<text x="1088" y="38" text-anchor="end" font-size="17">30 validation scenes  /  seed 42</text>',
           '<text x="30" y="82" font-size="16" font-weight="bold">Run</text>',
           '<text x="238" y="82" text-anchor="end" font-size="16" font-weight="bold">Step</text>']
    for j,(g,r) in enumerate(results.items()):
        y = 118+49*j
        svg += [f'<text x="30" y="{y+6}" font-size="18" font-weight="bold" fill="{palette[g]}">{g}</text>',
                f'<text x="58" y="{y+6}" font-size="16">{NAMES[g]}</text>',
                f'<text x="238" y="{y+6}" font-size="16" text-anchor="end">{r["best"]["step"]//1000}k</text>']
    for i,key in enumerate(SCORES):
        x = 269+280*i
        bound = math.ceil(max(r["best"][key] for r in results.values())/5)*5
        bound = max(bound,5,math.ceil(max(r["curve"][4][key] for r in results.values())/5)*5)
        scale = 192 / bound
        svg += [f'<text x="{x}" y="82" font-size="18" font-weight="bold">{key}</text>',
                f'<text x="{x+192}" y="82" text-anchor="end" font-size="14" fill="#526679">0 – {bound}</text>']
        for j,(g,r) in enumerate(results.items()):
            y = 118+49*j
            val = r["best"][key]
            svg += [f'<rect x="{x}" y="{y-8}" width="192" height="16" fill="#e2eaf1" rx="3"/>',
                    f'<rect x="{x}" y="{y-8}" width="{scale*val:.3f}" height="16" fill="{palette[g]}" rx="3"/>',
                    f'<text x="{x+263}" y="{y+6}" text-anchor="end" font-size="17">{val:.3f}</text>']
            if r["best"]["step"]!=20000:
                xx = x+scale*r["curve"][4][key]
                svg.append(f'<circle cx="{xx:.2f}" cy="{y}" r="5" stroke="#122f41" stroke-width="2" fill="white"/>')
        dx = x+scale*results["D"]["best"][key]
        svg.append(f'<path d="M{dx:.3f} 95V{height-74}" stroke="#163445" stroke-width="1.5" stroke-dasharray="3 4"/>')
    svg += [f'<text x="30" y="{height-29}" font-size="16" fill="#455f74">Bars show the AP-selected checkpoint. Dashed lines mark D. Open circles mark step 20k when it differs from selection.</text>',
            '</g></svg>']
    path.write_text("\n".join(svg)+"\n",encoding="utf8",newline="\n")


def export(results,dest):
    dest.mkdir(exist_ok=True,parents=True)
    rows,summary,classes,training = [],{},[],[]
    for g,r in results.items():
        m = r["best"]
        for p in r["curve"]:
            rows.append(dict(group=g,step=p["step"],scenes=len(p["prediction_count"]),
                             **triple(p),selected=int(p["step"]==m["step"])))
        for log in r["history"]:
            lr = sorted(log["lr"])
            training.append(dict(group=g,step=log["step"],mean_loss=round(log["mean_loss"],8),
                mean_tversky=round(log["mean_tversky"],8) if g=="H" else "",
                last_grad_norm=round(log["last_grad_norm"],8),peak_mib=log["peak_mib"],
                encoder_lr=lr[0],decoder_lr=lr[2] if g=="F" else lr[-1],head_lr=lr[-1]))
        info = {k:v for k,v in r.items() if k not in ("cli","best","curve","history")}
        info.update(selected_step=m["step"],selected=triple(m),at_20000=triple(r["curve"][4]),
                    final=triple(r["curve"][-1]),full_evaluations=len(r["curve"]))
        for ref in "DA":
            info[f"delta_vs_{ref}"] = {k:round(m[k]-results[ref]["best"][k],6) for k in SCORES}
        for c in CLASSES:
            values = m["per_class"][c]
            cases = [x for x in m["ground_truth"] if x["label"]==c]
            classes.append(dict(group=g,step=m["step"],label=c,instances=len(cases),
                           **{k:values[field] for k,field in zip(SCORES,KEYS)},
                           **{f"same_label_best_iou_gt_{q}":sum(x["best_same_class_iou"]>q/100 for x in cases)
                              for q in (25,50,75)}))
        summary[g] = info
        # Keep the CLI table intact with a single final newline in the report.
        (dest/f"official-{g}.txt").write_bytes(r["cli"].read_bytes().rstrip(b"\r\n")+b"\n")
    write_csv(dest/"validation.csv",rows)
    write_csv(dest/"per_class.csv",classes)
    write_csv(dest/"training.csv",training)
    comparison_chart(results,dest/"comparison.svg")
    (dest/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf8",newline="\n")


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs",type=Path,default=Path("runs/full"))
    ap.add_argument("--lists",type=Path,default=Path("scenefun3d/benchmark_file_lists"))
    ap.add_argument("--logs",type=Path,default=Path("logs"))
    ap.add_argument("--archive",action="store_true",help="Use <group>/<budget> snapshot layout")
    ap.add_argument("--reference",type=Path,help="For mirrored A/D reload and official records")
    ap.add_argument("--hash-weights",action="store_true")
    ap.add_argument("--out",type=Path,default=Path(__file__).parent/"results/ablations")
    args = ap.parse_args()
    if args.archive and not args.reference:
        ap.error("--archive needs --reference")
    return args


if __name__=="__main__":
    args = parse_args()
    export(audit(args),args.out)
