"""Single-card SceneFun3D Task 1 training with deterministic crop scheduling."""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from ablations import GROUPS, NEW_GROUPS, recipe, steps_for
from evaluate import match, summarize
from export_instances import write_scene
from models import Segmenter, check_gpu, optimizer
from points import predict, sample
from prepare import OUT, split_ids


def atomic_save(obj, path):
    tmp = path.with_suffix(".partial")
    torch.save(obj, tmp)
    tmp.replace(path)


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def validate(model, scenes, out):
    model.eval()
    (out / "predicted_masks").mkdir(parents=True, exist_ok=True)
    matches = {}
    for scene in scenes:
        xyz, mask, probs, inv = predict(model, scene)
        count = write_scene(out, scene, xyz, mask, probs, inv)
        print(f"val {scene} raw={len(mask)} cropped={len(xyz)} voxels={len(probs)} instances={count}")
        del xyz, mask, probs, inv
        matches[scene] = match(scene, out)
    return summarize(matches)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("group", choices=list(GROUPS))
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--steps", type=int)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--points", type=int, default=24000)
    ap.add_argument("--name", default=None)
    args = ap.parse_args()
    check_gpu()
    steps = args.steps or (160 if args.pilot else steps_for(args.group))
    if steps < 21:
        raise ValueError("Use at least 21 steps for the warmup schedule")
    train, val = split_ids(args.pilot)
    for part, scenes in [("train", train), ("val", val)]:
        for s in scenes:
            if not (OUT / part / s / "ready.json").is_file():
                raise FileNotFoundError(f"Missing prepared {part} scene {s}")
    run = Path("runs") / (args.name or ("pilot" if args.pilot else "full")) / args.group
    run.mkdir(parents=True, exist_ok=True)
    config = dict(group=args.group, seed=args.seed, steps=steps, train=train, val=val,
                  point_cap=args.points, voxel_m=.01, knn=32, radius_m=.02, min_points=10,
                  focus_probability=.75, val_tile_cap=48000, batch_size=1,
                  precision="bf16 autocast, fp16 FlashAttention", torch=str(torch.__version__),
                  gpu=int(os.environ["PHYSICAL_GPU"]))
    if args.group in NEW_GROUPS:
        config["ablation"] = recipe(args.group, steps)
    if (run / "config.json").exists():
        prev = json.loads((run / "config.json").read_text())
        if any(prev[k] != v for k, v in config.items() if k != "gpu"):
            raise ValueError("Run already exists with different settings. Use --name.")
    if (run / "finished.json").is_file():
        print("Already finished", run)
        return
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = Segmenter(args.group).cuda()
    config["initialization"] = model.audit
    write_json(run / "config.json", config)
    opt, sched = optimizer(model, steps)
    # Equal prefixes of the scene schedule for a fixed seed across budgets.
    gen = np.random.default_rng(args.seed)
    schedule = np.concatenate([gen.permutation(train) for _ in range((steps + len(train) - 1) // len(train))])
    start, best, best_at = 0, -1., 0
    checkpoint = run / "last.pth"
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["gpu_rng"])
        start, best, best_at = state["step"], state["best"], state["best_at"]
        del state
        print(f"resuming at {start}")
    log = run / "training.jsonl"
    if start < steps:
        records = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
        log.write_text("".join(json.dumps(x) + "\n" for x in records if x["step"] <= start))
    losses, extra_losses = [], []
    last_report = time.monotonic()
    for step in range(start + 1, steps + 1):
        model.train()
        scene = str(schedule[step - 1])
        grid, feat, labels = sample(scene, args.group, args.seed + step, args.points)
        x, f, y = [torch.from_numpy(t).cuda() for t in (grid, feat, labels)]
        opt.zero_grad(set_to_none=True)
        logits = model(x, f)
        loss = model.loss(logits, y)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        opt.step()
        sched.step()
        losses.append(loss.item())
        if args.group == "H":
            extra_losses.append(model.last_tversky.item())
        if step == 1 or step % (10 if args.pilot else 100) == 0 or step == steps:
            record = dict(step=step, last_scene=scene, mean_loss=float(np.mean(losses)),
                          last_grad_norm=float(norm), seconds=round(time.monotonic() - last_report, 3),
                          last_fg=int((labels > 0).sum()), lr=[g["lr"] for g in opt.param_groups],
                          peak_mib=round(torch.cuda.max_memory_allocated() / 2**20))
            if extra_losses:
                record["mean_tversky"] = float(np.mean(extra_losses))
                extra_losses.clear()
            print(f"{step}/{steps} mean_loss={record['mean_loss']:.5f} "
                  f"peak={record['peak_mib']}MiB seconds={record['seconds']}")
            with log.open("a") as h:
                print(json.dumps(record, allow_nan=False), file=h)
            losses.clear()
            last_report = time.monotonic()
        evaluate = step == steps or (not args.pilot and step % 4000 == 0)
        if evaluate:
            metrics = validate(model, val, run / f"pred-{step}")
            metrics.update(step=step, group=args.group)
            write_json(run / f"metrics-{step}.json", metrics)
            if metrics["AP"] > best:
                best, best_at = metrics["AP"], step
                atomic_save(dict(model=model.state_dict(), step=step, config=config), run / "best.pth")
                write_json(run / "metrics.json", metrics)
            last_report = time.monotonic()
        if evaluate or step % (80 if args.pilot else 500) == 0:
            atomic_save(dict(step=step, best=best, best_at=best_at, model=model.state_dict(),
                             optimizer=opt.state_dict(), scheduler=sched.state_dict(),
                             cpu_rng=torch.get_rng_state(), gpu_rng=torch.cuda.get_rng_state()),
                        checkpoint)
    done = dict(best_step=best_at, AP=best, best=str(run / "best.pth"), resume=str(checkpoint),
                completed_steps=steps)
    print("complete", done)
    write_json(run / "finished.json", done)


if __name__ == "__main__":
    main()
