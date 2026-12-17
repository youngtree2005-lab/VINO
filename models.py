"""Load only the official backbone, decoder and losses required for Task 1."""
import hashlib
import os
from pathlib import Path
import runpy
import subprocess
import sys
from types import ModuleType

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from ablations import NEW_GROUPS, TV_WEIGHT, parameter_block, rates, tversky_loss

CHECKPOINTS = {
    "stage1": "9697c0580e99edeff6303c9f2a5a0a134108cd6ab6df563857317f7185fe3995",
    "stage2": "1192df183ea845e1c04aed732c1612f1a0d57997c9630398992bede3ff2d4fb4",
    "volt": "d080506e6135c20f571b1bfaf240f97a6b88dba4825484f37ae7cd4091b2fbd8",
}


def check_gpu():
    gpu = os.environ.get("PHYSICAL_GPU")
    if gpu not in ("4", "5"):
        raise RuntimeError("Choose GPU 4 or 5 using gpu.sh")
    expected = subprocess.check_output(
        ["nvidia-smi", "-i", gpu, "--query-gpu=uuid", "--format=csv,noheader"],
        text=True,
    ).strip()
    if not expected.startswith("GPU-") or os.getenv("CUDA_VISIBLE_DEVICES") != expected:
        raise RuntimeError("Device mask mismatch")
    if torch.cuda.device_count() != 1 or str(torch.cuda.get_device_properties(0).uuid) != expected[4:]:
        raise RuntimeError("CUDA physical GPU mismatch")
    print(f"physical GPU {gpu}, {torch.cuda.get_device_name(0)}", flush=True)


def official(group):
    # Bypass Pointcept package initializers importing unrelated optional networks.
    root = Path("Volt" if group == "A" else "upstream").resolve()
    for name in ("pointcept", "pointcept.models", "pointcept.models.losses"):
        mod = ModuleType(name)
        mod.__path__ = [str(root.joinpath(*name.split(".")))]
        sys.modules[name] = mod
    from pointcept.models.volt.volt_base import Volt
    from pointcept.models.losses.lovasz import LovaszLoss
    config = ("scenefun3d/semseg-volt-base.py" if group == "A" else
              "scannet/semseg-vino-lin.py" if group == "B" else "scannet/semseg-vino-ft.py")
    spec = runpy.run_path(str(root / "configs" / config))["model"]
    args = dict(spec["backbone"])
    assert args.pop("type") == "Volt"
    return Volt(**args), spec["backbone_out_channels"], LovaszLoss(mode="multiclass", ignore_index=-1)


def initialize(group, backbone):
    name = dict(A="volt", B="stage2", C="stage1", D="stage2")[group]
    path = Path("weights") / f"{name}.pth"
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != CHECKPOINTS[name]:
        raise ValueError(f"Invalid checksum for {name}: {digest}")
    # Volt includes a NumPy scalar for the best score. Permit only scalar dtype
    # helpers for that hash-checked checkpoint and keep restricted loading.
    allowed = [np._core.multiarray.scalar, np.dtype, np.dtypes.Float64DType,
               np.dtypes.Float32DType] if group == "A" else []
    with torch.serialization.safe_globals(allowed):
        ck = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    key = "ema_state_dict" if group == "A" and ck.get("ema_state_dict") else "state_dict"
    state = ck[key]
    if group == "A":
        state = {k.removeprefix("module.").removeprefix("backbone."): v
                 for k, v in state.items() if k.removeprefix("module.").startswith("backbone.")}
    missing, extra = backbone.load_state_dict(state, strict=False)
    expected = {k for k in backbone.state_dict() if k.startswith("decoder.")
                and not k.endswith("num_batches_tracked")} if group in "CD" else set()
    if set(missing) != expected or extra:
        raise ValueError(f"Unexpected key mismatch {missing=} {extra=}")
    return dict(source=name, sha256=digest, state=key, loaded=len(state), new=missing)


class Segmenter(nn.Module):
    def __init__(self, group):
        super().__init__()
        self.group = group
        source = "D" if group in NEW_GROUPS else group
        self.backbone, width, self.lovasz = official(source)
        self.head = nn.Linear(width, 10)
        self.audit = initialize(source, self.backbone)
        if group == "B":
            self.backbone.requires_grad_(False)
        self.register_buffer("weights", torch.tensor([.1] + [1.] * 9))
        self.audit.update(trainable=sum(p.numel() for p in self.parameters() if p.requires_grad),
                          encoder_trainable=sum(p.numel() for k, p in self.backbone.named_parameters()
                                                if p.requires_grad and not k.startswith("decoder.")))
        print(self.audit, flush=True)

    def forward(self, grid, feat):
        if self.group == "B":
            self.backbone.eval()
        data = {"grid_coord": grid, "feat": feat,
                "batch": torch.zeros(len(grid), dtype=torch.long, device=grid.device)}
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            features = self.backbone(data)
            logits = self.head(features)
        return logits.float()

    def loss(self, logits, labels):
        ce = F.cross_entropy(logits, labels, weight=self.weights, label_smoothing=.1, ignore_index=-1)
        base = ce + self.lovasz(logits, labels)
        if self.group == "H":
            extra = tversky_loss(logits, labels)
            self.last_tversky = extra.detach()
            return base + TV_WEIGHT * extra
        return base


def optimizer(model, steps):
    buckets = {}
    peaks = rates(model.group)
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        rate = peaks[parameter_block(name)]
        wd = .05 if model.group == "A" else .1
        buckets.setdefault((rate, wd if p.ndim > 1 else 0.), []).append(p)
    optim = torch.optim.AdamW([dict(params=v, lr=k[0], weight_decay=k[1]) for k, v in buckets.items()],
                              fused=True)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optim, [k[0] for k in buckets], total_steps=steps, pct_start=.05 if steps > 20 else .2,
        anneal_strategy="cos", div_factor=10., final_div_factor=1000.)
    return optim, schedule


def smoke(group):
    check_gpu()
    torch.manual_seed(42)
    model = Segmenter(group).cuda().train()
    opt, sched = optimizer(model, 100)
    grid = torch.cartesian_prod(torch.arange(48), torch.arange(48), torch.arange(3)).int().cuda()
    feat = torch.rand(len(grid), 6, device="cuda") - .5
    target = torch.randint(-1, 10, (len(grid),), device="cuda")
    param = model.backbone.tokenizer.proj.weight
    before = param.detach().clone()
    old_head = model.head.weight.detach().clone()
    out = model(grid, feat)
    loss = model.loss(out, target)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
    opt.step()
    sched.step()
    updated = not torch.equal(param.detach(), before)
    assert updated == (group != "B") and not torch.equal(model.head.weight.detach(), old_head)
    assert torch.isfinite(loss).item() and out.shape == (len(grid), 10)
    print(f"smoke {group} loss={loss.item():.6f} backbone_updated={updated} head_updated=True", flush=True)


if __name__ == "__main__":
    smoke(sys.argv[1])
