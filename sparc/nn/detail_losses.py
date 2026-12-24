"""Dense proposal supervision and matched image-lane objectives for the stride-4 feature path."""

from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn.functional as F


def _denominator(counts: torch.Tensor) -> torch.Tensor:
    """DDP averages rank-local gradients. Normalize each local sum by the mean count per rank."""
    if dist.is_available() and dist.is_initialized():
        counts = counts.clone()
        dist.all_reduce(counts)
        return counts.clamp_min(1) / dist.get_world_size()
    return counts.clamp_min(1)


def center_focal(logits: torch.Tensor, batch: dict) -> torch.Tensor:
    """Focal BCE at all stride-4 centers. Hard top-k indices carry no gradient to their scores."""
    z = logits.float()
    b, _, h, w = z.shape
    use = batch["label_mask"]["elements"]
    classes = batch["el_vocab"].to(z.device) & use.to(z.device)[:, None]
    valid = classes[:, :, None, None]
    if "valid_bounds" in batch:
        xmin, ymin, xmax, ymax = batch["valid_bounds"].to(z.device).unbind(1)
        u = (torch.arange(w, device=z.device) + 0.5) / w
        v = (torch.arange(h, device=z.device) + 0.5) / h
        in_x = (u >= xmin[:, None]) & (u <= xmax[:, None])
        in_y = (v >= ymin[:, None]) & (v <= ymax[:, None])
        valid = valid & in_x[:, None, None, :] & in_y[:, None, :, None]

    target = torch.zeros_like(z)
    for i in range(b):
        if not use[i]:
            continue
        xy = batch["el_boxes"][i][:, :2].to(z.device)
        cls = batch["el_cls"][i].to(z.device)
        x = (xy[:, 0] * w).long().clamp(0, w - 1)
        y = (xy[:, 1] * h).long().clamp(0, h - 1)
        target[i, cls, y, x] = 1  # multiple targets in one cell need only one positive
    # A box clipped to the edge is still a known positive when the cell center lies in padding.
    valid = valid | target.bool()
    bce = F.binary_cross_entropy_with_logits(z, target, reduction="none")
    return (bce * (z.sigmoid() - target).square() * valid).sum() / _denominator(target.sum())


def lane_image_cost(rows: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """Pairwise normalized shape and extent cost [queries, lanes], including disjoint spans.

    Compare relative positions along each span during assignment so that queries with no
    overlap still get a sensible match. Regression uses the predicted absolute rows instead.
    """
    k = torch.linspace(0, gt.shape[1] - 1, rows.shape[1], device=gt.device).round().long()
    x = gt[:, k, 0]
    valid = torch.isfinite(x)
    shape = ((rows[:, None, :, 0] - x.nan_to_num()[None]).abs() * valid[None]).sum(-1)
    extent = (rows[:, None, [0, -1], 1] - gt[None, :, [0, -1], 1].nan_to_num()).abs().mean(-1)
    return (shape / valid.sum(-1).clamp_min(1)[None] + extent) * valid.any(-1)[None]


def lane_image_losses(rows: torch.Tensor, gt: torch.Tensor, hw: tuple) -> dict:
    """Supervise matched [N,R,3] normalized xy/visibility logits from [N,S,2] uniform-row targets.

    NaN y marks a lane lacking a usable image span. NaN x inside a span marks an unknown
    segment. Outside the annotated span the row visibility target is zero. The endpoint
    objective remains active for disjoint predictions. One-pixel Huber radii and normalized
    residuals keep the loss scale stable when changing input resolution.
    """
    h, w = hw
    rows = rows.float()
    ends = gt[:, [0, -1], 1]
    known = torch.isfinite(ends).all(-1, keepdim=True)
    ends = ends.nan_to_num()
    span_loss = F.smooth_l1_loss(rows[:, [0, -1], 1], ends, beta=1. / h, reduction="none")
    y = rows[..., 1].detach()
    t = (y - ends[:, :1]) / (ends[:, 1:] - ends[:, :1]).clamp_min(1.e-6)
    inside = (t >= 0) & (t <= 1)
    # Gradient can reach endpoint predictions through the sampler, never via GT lookup.
    p = t.clamp(0, 1) * (gt.shape[1] - 1)
    lo, hi = p.floor().long(), p.ceil().long()
    a, b = gt[:, :, 0].gather(1, lo), gt[:, :, 0].gather(1, hi)
    visible = inside & torch.isfinite(a) & torch.isfinite(b) & known
    target = torch.lerp(a.nan_to_num(), b.nan_to_num(), p - lo)
    err = F.smooth_l1_loss(rows[..., 0], target, beta=1. / w, reduction="none")
    vis_valid = known & (visible | ~inside)
    conf = F.binary_cross_entropy_with_logits(rows[..., 2], visible.float(), reduction="none")
    counts = _denominator(torch.stack([2 * known.sum(), visible.sum(), vis_valid.sum()]).float())
    return {"lane_span": (span_loss * known).sum() / counts[0],
            "lane_row": (err * visible).sum() / counts[1],
            "lane_row_vis": (conf * vis_valid).sum() / counts[2]}
