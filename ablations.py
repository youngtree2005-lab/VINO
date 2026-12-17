"""One-factor changes relative to the original SceneFun3D group D."""

import torch


GROUPS = "ABCDEFGH"
NEW_GROUPS = "EFGH"
LABELS = ("rotate", "key_press", "tip_push", "hook_pull", "pinch_pull",
          "hook_turn", "foot_push", "plug_in", "unplug")
FP_WEIGHTS = {"hook_turn": .3, "pinch_pull": .7}
TV_WEIGHT = 1.0
EPS = 1.e-6


def steps_for(group):
    return 40000 if group == "E" else 20000


def rates(group):
    """Peak AdamW learning rates for the three disjoint parameter sets."""
    if group not in tuple(GROUPS):
        raise ValueError(group)
    if group == "A":
        return dict(encoder=3e-4, decoder=3e-4, head=3e-4)
    return dict(encoder=1e-4 if group == "G" else 5e-5,
                decoder=5e-4 if group == "F" else 1e-3, head=1e-3)


def parameter_block(name):
    if name.startswith("backbone.decoder."):
        return "decoder"
    if name.startswith("backbone."):
        return "encoder"
    if name.startswith("head."):
        return "head"
    raise ValueError(f"Unclassified trainable parameter: {name}")


def recipe(group, steps):
    change = dict(E="OneCycleLR over 40000 steps", F="decoder peak LR 0.0005",
                  G="encoder peak LR 0.0001", H="add class-dependent Tversky loss")
    result = dict(baseline="D", change=change[group], peak_lr=rates(group),
                  total_steps=steps, weight_decay=.1, warmup_fraction=.05,
                  scheduler="OneCycleLR", loss="CE + Lovasz", validation_every=4000)
    if group == "H":
        result.update(loss="CE + Lovasz + Tversky", tversky=dict(
            coefficient=TV_WEIGHT, alpha_fp={c: FP_WEIGHTS.get(c, .5) for c in LABELS},
            beta_fn="1 - alpha_fp", eps=EPS, ignore_index=-1,
            reduction="mean over foreground classes present in the crop"))
    return result


def tversky_loss(logits, labels):
    """One-vs-rest soft Tversky. Background is a negative, -1 is ignored.

    Absent classes have no overlap signal. Retain their CE supervision and
    return a differentiable zero for this term on a background-only crop.
    """
    if logits.ndim != 2 or logits.shape != (labels.numel(), len(LABELS) + 1) or labels.ndim != 1:
        raise ValueError("Expected [N,10] logits and [N] labels")
    p = logits.float().softmax(dim=1)[:, 1:]
    ids = torch.arange(1, len(LABELS) + 1, device=labels.device)
    y = labels[:, None] == ids
    valid = labels[:, None] != -1
    tp = (p * y).sum(0)
    fp = (p * (valid & ~y)).sum(0)
    fn = ((1. - p) * y).sum(0)
    alpha = p.new_tensor([FP_WEIGHTS.get(c, .5) for c in LABELS])
    losses = 1. - (tp + EPS) / (tp + alpha * fp + (1. - alpha) * fn + EPS)
    present = y.any(0)
    return (losses * present).sum() / present.sum().clamp_min(1)
