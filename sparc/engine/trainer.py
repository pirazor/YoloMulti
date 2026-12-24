"""Lean trainer for SPARC (stage A onward): multi-source sampling, AMP, EMA, DDP, resume, per-source metrics.

    python -m sparc train --cfg sparc/cfg/stage_a.yaml --data sparc/cfg/data_stage_a.yaml --out runs/sparc/stage_a
    torchrun --nproc_per_node 4 -m sparc train ...        (DDP: the sampler splits each epoch across ranks)

Writes ``<out>/signs.json`` (the fine-sign vocabulary), ``run.yaml`` (effective config), ``results.csv`` (one row
per epoch with every per-source metric), ``weights/last.pt`` / ``best.pt`` (model, EMA, optimizer, scaler, schedule,
epoch, vocabulary). Selecting ``best.pt`` requires every weighted validation metric. An explicit
``train_only`` run writes only ``last.pt``. Epoch seeds reproduce the sampler and worker streams on resume.
"""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import logging
import math
import os
import random
import tempfile
import time
from collections import Counter
from dataclasses import fields
from datetime import timedelta
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

from adas_mt.data.masks import unpack_masks
from sparc.data.dataset import AugCfg, MixedDataset, SparcDataset, WeightedSourceSampler, collate
from sparc.data.schema import (AGENT_CLASSES, DA_CLASSES, ELEMENT_ATTRS, ELEMENT_CLASSES, EL_SIGN, LANE_CONTINUITY,
                               LANE_DIRECTIONS, LANE_MASK_CLASSES, LANE_TYPES, LANE_X_ANCHORS, Sample)
from sparc.data.virtual_camera import VirtualCamera
from sparc.data.vocab import SignVocab
from sparc.engine.config import DataCfg, TrainCfg
from sparc.engine.evaluators import SourceEvaluator
from sparc.engine.postprocess import postprocess
from sparc.nn.criterion import Criterion, LossGains, sign_prefix_ids
from sparc.nn.decoder import DecoderCfg
from sparc.nn.model import SparcCfg, SparcNet

LOG = logging.getLogger("sparc.train")


class ModelEMA:
    """Exponential moving average with the Ultralytics decay ramp (short warm-up, full decay later)."""

    def __init__(self, model: nn.Module, decay: float = 0.9998, tau: int = 2000):
        self.ema = copy.deepcopy(_unwrap(model)).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay, self.tau, self.updates = decay, tau, 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = self.decay * (1 - math.exp(-self.updates / self.tau))
        msd = _unwrap(model).state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1 - d)
            else:
                v.copy_(msd[k])


def _unwrap(m: nn.Module) -> nn.Module:
    return m.module if hasattr(m, "module") else m


def build_model(cfg: TrainCfg, n_sign: int, *, from_checkpoint: bool = False) -> SparcNet:
    m = cfg.model
    dec = DecoderCfg(d=m.width, ffn=4 * m.width, layers=m.decoder_layers, n_agents=m.n_agents,
                     n_elements=m.n_elements, n_lanes=m.n_lanes, n_sign=n_sign, attn_mode=m.attn_mode,
                     local_elements=m.local_elements, element_priors=m.element_priors, image_lanes=m.image_lanes, lane_fan=m.lane_fan,
                     shared_values=m.shared_values, merged_attention=m.merged_attention, fixed_lane_refs=m.fixed_lane_refs)
    return SparcNet(SparcCfg(backbone=m.backbone, imgsz=tuple(m.imgsz), pretrained=m.pretrained and not from_checkpoint,
                             decoder=dec, enc_depth=m.enc_depth, bev=m.bev, stereo=False, lane_aux=m.lane_aux,
                             cheap_fusion=m.cheap_fusion, norm_mode=m.norm_mode))


def fitness_of(metrics: Dict[str, float], weights: Dict[str, float], *, strict: bool = False) -> float:
    """Accept exact source/metric keys and legacy suffix averages. Selection always uses strict mode."""
    total, wsum = 0.0, 0.0
    missing = []
    for key, w in weights.items():
        if not math.isfinite(w) or w < 0:
            raise ValueError(f"invalid fitness weight for {key}: {w}")
        if not w:
            continue
        vals = [v for k, v in metrics.items() if (k == key if "/" in key else k.endswith("/" + key))]
        if vals:
            if not all(math.isfinite(v) for v in vals):
                raise ValueError(f"nonfinite metric for {key}")
            total += w * float(np.mean(vals))
            wsum += w
        else:
            missing.append(key)
    if strict and (missing or not wsum):
        raise ValueError(f"fitness requires metrics with validation labels: {missing or 'no positive weights'}")
    return total / wsum if wsum else 0.0


def _amp_dtype(cfg: TrainCfg, device: torch.device):
    if cfg.amp not in ("bf16", "fp16", "none"):
        raise ValueError(f"unknown precision {cfg.amp!r}")
    if device.type != "cuda":
        return None
    if cfg.amp == "bf16":
        with torch.cuda.device(device):
            try:
                supported = torch.cuda.is_bf16_supported(including_emulation=False)
            except TypeError:  # older PyTorch
                supported = torch.cuda.is_bf16_supported()
            if not supported:
                LOG.warning("native BF16 unavailable on %s, using FP16", device)
                return torch.float16
    return {"bf16": torch.bfloat16, "fp16": torch.float16}.get(cfg.amp)


def _validation_sets(cfg, data, vocab, camera):
    if not data.val:
        raise ValueError("no validation sources, set train_only: true for a run without checkpoint selection")
    sets = [SparcDataset(s.root, s.split or "val", vocab, camera, None, limit=s.limit,
                         image_lanes=cfg.model.image_lanes) for s in data.val]
    if len({ds.source for ds in sets}) != len(sets):
        raise ValueError("validation source names must be unique")
    return sets


@torch.no_grad()
def validate_model(model, vocab, cfg, data, device=None, *, strict_fitness=False):
    """Validate just a checkpoint and its vocabulary. Partial diagnostic runs omit fitness."""
    device = torch.device(device or next(model.parameters()).device)
    camera = VirtualCamera(tuple(cfg.model.imgsz), cfg.model.hfov)
    datasets = _validation_sets(cfg, data, vocab, camera)
    return _evaluate(model, vocab, cfg, datasets, device, strict_fitness)


@torch.no_grad()
def _evaluate(model, vocab, cfg, datasets, device, strict_fitness):
    model.eval()
    results, supported = {}, {}
    amp_dtype = _amp_dtype(cfg, device)
    for ds in datasets:
        ev = SourceEvaluator(ds.source, device)
        loader = DataLoader(ds, batch_size=cfg.val_batch or cfg.batch, shuffle=False, num_workers=cfg.workers,
                            collate_fn=collate, pin_memory=device.type == "cuda")
        for batch in loader:
            image = batch["image"].to(device).float() / 255.0
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                out = model(image, K=batch["K"].to(device), cam2ego=batch["cam2ego"].to(device))
            out = {k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in out.items()}
            finite = [torch.isfinite(v).all() for v in out.values() if torch.is_tensor(v) and v.is_floating_point()]
            if not torch.stack(finite).all():
                raise FloatingPointError(f"nonfinite validation output on {ds.source}")
            batch["vocab"] = vocab
            preds = postprocess(out, batch, cfg.min_score)
            samples = [Sample.load(m["path"]) for m in batch["meta"]]
            da_t, _ = unpack_masks(batch["mask"].to(device), len(DA_CLASSES), len(LANE_MASK_CLASSES))
            has_da = batch["label_mask"]["da"].any()
            ev.update(preds, samples, batch, out["da_logits"] if has_da else None, da_t if has_da else None)
        metrics = ev.results()
        if not all(math.isfinite(v) for v in metrics.values()):
            raise FloatingPointError(f"nonfinite validation metric on {ds.source}")
        # A valid zero AP/F1 differs from an evaluator with no positive ground truth.
        fg = ev.seg.conf.mat[1:].sum(1).cpu().tolist()
        counts = {"agents": sum(map(len, ev.agents.tcls)), "elements": sum(map(len, ev.elements.tcls)),
                  "bdd10": sum(map(len, ev.bdd.tcls)), "lanes": ev.lanes.tp + ev.lanes.fn,
                  "da_foreground": sum(fg), "samples": len(ds)}
        results.update({f"{ds.source}/n_{name}": value for name, value in counts.items()})
        results.update(metrics)
        support = {"agents": counts["agents"], "elements": counts["elements"], "bdd10": counts["bdd10"],
                   "lane": counts["lanes"], "da": sum(fg), "el": counts["elements"]}
        for name, value in metrics.items():
            key = name.split("/", 1)[-1]
            positive = support.get(key.split("_", 1)[0], 1)
            if key == "da_mIoU" and ds.source != "synthetic":
                positive = min(fg)  # the two-class mean needs both direct and alternative labels
            if positive:
                supported[name] = value
    try:
        results["fitness"] = fitness_of(supported, cfg.fitness, strict=True)
    except ValueError as exc:
        if strict_fitness:
            raise
        LOG.warning("validation reported without fitness: %s", exc)
    return results


def _cap_distillation(supervised, teacher, feature, ratio):
    """Scale the teacher to at most ratio times the shared P4 gradient norm. No second-order graph."""
    def norm(loss):
        grad, = torch.autograd.grad(loss, feature, retain_graph=True, allow_unused=True)
        return grad.float().norm() if grad is not None else loss.new_zeros(())

    weight = (ratio * norm(supervised) / norm(teacher).clamp_min(1e-12)).clamp_max(1.0)
    return teacher * weight, weight


def _dataset_id(ds):
    """Stable metadata and ordered split identity. Conversion time is not part of the data."""
    path = ds.root / "manifest.json"
    manifest = json.loads(path.read_text()) if path.exists() else {}
    manifest.pop("created", None)
    if "stats" in manifest:
        manifest["stats"].pop("seconds", None)
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode())
    for f in ds.files:
        digest.update(f.name.encode() + b"\0")
    return ds.source, ds.split, digest.hexdigest()


def _schema():
    return (AGENT_CLASSES, ELEMENT_CLASSES, ELEMENT_ATTRS, LANE_TYPES, LANE_CONTINUITY,
            LANE_DIRECTIONS, DA_CLASSES, LANE_MASK_CLASSES, LANE_X_ANCHORS.tolist())


_LANE_ATTRIBUTES = ("lane_order", "lane_dir", "lane_cont", "lane_type")
_SUPERVISION = ("agents", "box3d", "elements", "el_attr", "el_sign", "lane_geom", "lane_3d", "image_lanes",
                *_LANE_ATTRIBUTES, "lane_mask", "da")


def _count_supervision(batch, lane_aux):
    """Count frames with positive targets after augmentation. Repeated draws count individually.

    This is label exposure, not a count of correct predictions or of Hungarian matches. For
    dense masks count only real foreground pixels, avoiding a second int64 decode of each map.
    """
    counts = Counter()
    flags = batch["label_mask"]
    for i, boxes in enumerate(batch["boxes"]):
        if flags["agents"][i] and len(boxes):
            counts["agents"] += 1
            if flags["box3d"][i] and torch.isfinite(batch["box3d"][i]).all(-1).any():
                counts["box3d"] += 1
        if flags["elements"][i] and len(batch["el_boxes"][i]):
            counts["elements"] += 1
            if flags["el_attr"][i] and (batch["el_attr"][i] >= 0).any():
                counts["el_attr"] += 1
            if flags["el_sign"][i] and ((batch["el_sign"][i] >= 0) & (batch["el_cls"][i] == EL_SIGN)).any():
                counts["el_sign"] += 1
        if flags["lane_geom"][i] and len(batch["lane_vis"][i]):
            counts["lane_geom"] += 1
            if flags["lane_3d"][i] and not batch["nominal"][i] and batch["lane_vis"][i].any():
                counts["lane_3d"] += 1
            if "lane_rows" in batch and torch.isfinite(batch["lane_rows"][i][:, 0, 1]).any():
                counts["image_lanes"] += 1
            for j, name in enumerate(_LANE_ATTRIBUTES):
                if flags[name][i] and (batch["lane_attr"][i][:, j] >= 0).any():
                    counts[name] += 1
        if flags["da"][i] or (lane_aux and flags["lane_mask"][i]):
            packed = batch["mask"][i].numpy()
            base = len(DA_CLASSES) + 1
            if flags["da"][i]:
                da = packed % base
                if ((da > 0) & (da < len(DA_CLASSES)) & (packed != 255)).any():
                    counts["da"] += 1
            if lane_aux and flags["lane_mask"][i] and ((packed >= base) & (packed < base * len(LANE_MASK_CLASSES))).any():
                counts["lane_mask"] += 1
    return counts


class Trainer:
    def __init__(self, cfg: TrainCfg, data: DataCfg, out: str | Path, device: Optional[str] = None,
                 resume: Optional[str | Path] = None):
        self.cfg, self.data, self.out = cfg, data, Path(out)
        if cfg.train_only and (self.out / "weights" / "best.pt").exists():
            raise ValueError("train_only requires an output directory without a previous best.pt")
        if cfg.epochs <= 0 or cfg.batch <= 0 or cfg.log_every <= 0 or cfg.workers < 0:
            raise ValueError("epochs, batch and log_every must be positive and workers nonnegative")
        if cfg.epoch_size is not None and cfg.epoch_size <= 0:
            raise ValueError("epoch_size must be positive")
        if not all(math.isfinite(x) and x > 0 for x in (cfg.grad_clip, cfg.lr)):
            raise ValueError("grad_clip and lr must be finite and positive")
        if not data.train or not all(math.isfinite(s.weight) and s.weight >= 0 for s in data.train) or not any(
                s.weight > 0 for s in data.train):
            raise ValueError("training source weights must be finite and nonnegative, with at least one positive")
        if cfg.model.bev:
            raise ValueError("Stage A training has no depth input for BEV")
        ratio = cfg.distill.max_grad_ratio
        if ratio is not None and (not math.isfinite(ratio) or ratio <= 0):
            raise ValueError("distill.max_grad_ratio must be finite and positive")
        self.rank = int(os.environ.get("RANK", 0))
        self.world = int(os.environ.get("WORLD_SIZE", 1))
        self.distributed = self.world > 1
        if self.distributed:
            # Other ranks wait for rank zero to validate full datasets at the epoch boundary.
            torch.distributed.init_process_group("nccl" if torch.cuda.is_available() else "gloo",
                                                 timeout=timedelta(minutes=90))
            local = int(os.environ.get("LOCAL_RANK", 0))
            if torch.cuda.is_available():
                torch.cuda.set_device(local)
            self.device = torch.device("cuda", local) if torch.cuda.is_available() else torch.device("cpu")
        else:
            self.device = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
        self.main = self.rank == 0
        if self.device.type == "cuda":  # TF32 matmuls / convs (Ampere+) for the fp32 parts; fixed input size -> cuDNN autotune
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True
        torch.manual_seed(cfg.seed + self.rank)
        np.random.seed(cfg.seed + self.rank)
        self.camera = VirtualCamera(tuple(cfg.model.imgsz), cfg.model.hfov)
        # vocabulary
        roots = [s.root for s in data.train]
        self.vocab = SignVocab.load(data.signs) if data.signs else SignVocab.from_manifests(roots)
        # data
        aug = AugCfg(**{f.name: (tuple(getattr(cfg.aug, f.name)) if f.name == "scale" else getattr(cfg.aug, f.name)) for f in fields(cfg.aug)})
        self.train_sets = [SparcDataset(s.root, s.split or "train", self.vocab, self.camera, aug, seed=cfg.seed,
                                        limit=s.limit, image_lanes=cfg.model.image_lanes)
                           for s in data.train]
        self.mixed = MixedDataset(self.train_sets, [s.weight for s in data.train])
        self.sampler = WeightedSourceSampler(self.mixed, cfg.epoch_size, cfg.seed, self.rank, self.world)
        self.train_loader = DataLoader(self.mixed, batch_size=cfg.batch, sampler=self.sampler, num_workers=cfg.workers,
                                       collate_fn=collate, pin_memory=self.device.type == "cuda", drop_last=True,
                                       prefetch_factor=4 if cfg.workers > 0 else None)
        if not len(self.train_loader):
            raise ValueError(f"zero training batches per rank (epoch_size={self.sampler.epoch_size}, "
                             f"world={self.world}, batch={cfg.batch}), increase epoch_size or reduce the batch")
        self.val_sets = [] if cfg.train_only else _validation_sets(cfg, data, self.vocab, self.camera)
        if {ds.sample_dir.resolve() for ds in self.train_sets} & {ds.sample_dir.resolve() for ds in self.val_sets}:
            raise ValueError("a validation split is also used for training")
        if self.val_sets:
            # Reject impossible source names before spending an epoch on a long training job.
            sources = {ds.source for ds in self.val_sets}
            for key, weight in cfg.fitness.items():
                if weight and "/" in key and key.split("/", 1)[0] not in sources:
                    raise ValueError(f"fitness metric {key} has no matching validation source in {sorted(sources)}")
            if not any(cfg.fitness.values()) or any(not math.isfinite(w) or w < 0 for w in cfg.fitness.values()):
                raise ValueError("fitness weights must be finite and nonnegative with a positive sum")
        self.data_id = {"train": [_dataset_id(ds) for ds in self.train_sets],
                        "val": [_dataset_id(ds) for ds in self.val_sets], "weights": self.mixed.weights}
        # model, loss, optimiser
        self.model = build_model(cfg, len(self.vocab), from_checkpoint=bool(resume)).to(self.device)
        gains = LossGains(**cfg.gains)
        self.criterion = Criterion(gains, sign_prefix_ids(self.vocab.names)).to(self.device)
        self.distill = None
        if cfg.distill.enabled:
            from sparc.distill import DistillHook

            self.distill = DistillHook(cfg.distill.teacher, cfg.distill.checkpoint, c_student=cfg.model.width, weight=cfg.distill.weight,
                                       affinity=cfg.distill.affinity, dtype=cfg.distill.dtype).to(self.device)
        self.optimizer = self._optimizer()
        self.steps_per_epoch = len(self.train_loader)
        self.total_steps = cfg.epochs * self.steps_per_epoch
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, self._lr_lambda)
        self.amp_dtype = _amp_dtype(cfg, self.device)
        self.scaler = torch.amp.GradScaler(enabled=self.amp_dtype == torch.float16)
        if self.distributed:
            ids = [self.device.index] if self.device.type == "cuda" else None
            self.model = nn.parallel.DistributedDataParallel(self.model, device_ids=ids, find_unused_parameters=True)
            if self.distill is not None:  # the projector is trained too: its gradients must be all-reduced
                self.distill.proj = nn.parallel.DistributedDataParallel(self.distill.proj, device_ids=ids)
        self.ema = ModelEMA(self.model, cfg.ema)
        self.epoch, self.step, self.best = 0, 0, -1.0
        self.supervision_counts = dict.fromkeys(_SUPERVISION, 0)
        self.history: List[Dict[str, float]] = []
        if resume:
            self.load(resume)
        if self.main:
            (self.out / "weights").mkdir(parents=True, exist_ok=True)
            self.vocab.save(self.out / "signs.json")
            (self.out / "run.yaml").write_text(yaml.safe_dump({"train": cfg.to_dict(), "data": data.to_dict()}, sort_keys=False))

    # ------------------------------------------------------------------ pieces
    def _optimizer(self):
        cfg = self.cfg
        # Only the transferred timm / YOLO trunk gets the multiplier. Newly initialized pyramid,
        # normalization and adapter weights share the head learning rate.
        groups_p = {}
        for name, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            part = "backbone" if name.startswith("backbone.") else "rest"
            if cfg.model.pretrained and name.startswith(("backbone.vit.", "backbone.trunk.", "backbone.layers.")):
                part = "pretrained"
            decay = not (p.ndim <= 1 or name.endswith(".bias"))
            groups_p.setdefault((part, decay), []).append(p)
        groups = [{"params": params, "lr": cfg.lr * (cfg.backbone_lr_mult if part == "pretrained" else 1.0),
                   "weight_decay": cfg.weight_decay if decay else 0.0}
                  for (part, decay), params in groups_p.items()]
        if self.distill is not None:
            groups.append({"params": list(self.distill.proj.parameters()), "lr": cfg.lr, "weight_decay": cfg.weight_decay})
        for g in groups:
            g["initial_lr"] = g["lr"]
        return torch.optim.AdamW(groups, lr=cfg.lr, betas=(0.9, 0.999))

    def _lr_lambda(self, step: int) -> float:
        cfg = self.cfg
        if step < cfg.warmup_iters:
            return (step + 1) / cfg.warmup_iters
        t = (step - cfg.warmup_iters) / max(1, self.total_steps - cfg.warmup_iters)
        return cfg.lr_min_ratio + (1 - cfg.lr_min_ratio) * 0.5 * (1 + math.cos(math.pi * min(t, 1.0)))

    def _forward(self, batch: Dict):
        image = batch["image"].to(self.device, non_blocking=True).float() / 255.0
        K, T = batch["K"].to(self.device), batch["cam2ego"].to(self.device)
        # DDP can wrap multiple outputs in sibling autograd nodes. Measure derivatives at
        # the shared activation itself, before any wrapping, when adaptive KD is enabled.
        p4 = []
        if self.distributed and self.distill is not None and self.cfg.distill.max_grad_ratio is not None:
            hook = _unwrap(self.model).encoder.register_forward_hook(lambda _, args, features: p4.append(features[1]))
        else:
            hook = None
        try:
            with torch.autocast(self.device.type, dtype=self.amp_dtype, enabled=self.amp_dtype is not None):
                out = self.model(image, K=K, cam2ego=T)
        finally:
            if hook is not None:
                hook.remove()
        if p4:
            out["enc_feats"][1] = p4[0]
        return image, out

    def _train_step(self, batch):
        self.optimizer.zero_grad(set_to_none=True)
        image, out = self._forward(batch)
        out = {k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in out.items()}
        if "aux" in out:
            out["aux"] = [{k: v.float() for k, v in a.items()} for a in out["aux"]]
        loss, items = self.criterion(out, batch)
        if self.distill is not None:
            feature = out["enc_feats"][1]
            with torch.autocast(self.device.type, dtype=self.amp_dtype, enabled=self.amp_dtype is not None):
                kd = self.distill(image, feature.float(), self.step / max(1, self.total_steps - 1))
            teacher = kd["kd"].float()
            ratio = self.cfg.distill.max_grad_ratio
            factor = 1.0
            if ratio is not None:
                teacher, cap = _cap_distillation(loss, teacher, feature, ratio)
                factor = float(cap)
            loss = loss + teacher
            items.update(kd=float(teacher.detach()), kd_cos=float(kd["kd_cos"].detach()),
                         kd_weight=float(kd["kd_weight"]) * factor, kd_skipped=float("kd_aff" not in kd),
                         total=float(loss.detach()))
        if not math.isfinite(items["total"]):
            raise FloatingPointError(f"nonfinite training loss at step {self.step}")
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.optimizer)
        params = [p for g in self.optimizer.param_groups for p in g["params"]]
        gn = float(torch.nn.utils.clip_grad_norm_(params, self.cfg.grad_clip))
        if not math.isfinite(gn):
            # unscale_ has recorded the overflow. Never apply the invalid gradients.
            if not self.scaler.is_enabled():
                raise FloatingPointError(f"nonfinite gradient norm at step {self.step}")
            scale = self.scaler.get_scale()
            self.scaler.update()
            if self.scaler.get_scale() >= scale:
                raise FloatingPointError(f"gradient norm overflow at step {self.step}")
            return None
        if gn == 0:
            # Clear the scaler's UNSCALED state without counting a successful update.
            if self.scaler.is_enabled():
                self.scaler.update(new_scale=self.scaler.get_scale())
            return None
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.scheduler.step()
        self.ema.update(self.model)
        self.step += 1
        items.update(grad_norm=gn, clipped=float(gn > self.cfg.grad_clip))
        return items

    # ------------------------------------------------------------------ training
    def train_epoch(self) -> Dict[str, float]:
        self.model.train()
        self.sampler.set_epoch(self.epoch)
        # Derive model and worker RNG streams from the epoch, independent of prior validation runs.
        seed = self.cfg.seed + self.epoch * self.world + self.rank
        random.seed(seed)
        np.random.seed(seed % (2 ** 32))
        torch.manual_seed(seed)
        sums: Dict[str, float] = {}
        draws = Counter()
        exposure = Counter()
        n = 0
        t0 = time.time()
        wait = 0.0
        t_ready = time.time()
        for i, batch in enumerate(self.train_loader):
            wait += time.time() - t_ready
            draws.update(m["source"] for m in batch["meta"])
            items = self._train_step(batch)
            if items is None:
                LOG.warning("skipped step with zero or overflowed gradients at epoch %d batch %d", self.epoch, i)
                t_ready = time.time()
                continue
            n += 1
            exposure.update(_count_supervision(batch, self.cfg.model.lane_aux))
            for k, v in items.items():
                sums[k] = sums.get(k, 0.0) + v
            if self.main and (i + 1) % self.cfg.log_every == 0:
                el = time.time() - t0
                LOG.info("epoch %d  it %d/%d  loss %.3f  (cls %.3f l1 %.3f giou %.3f lane_y %.3f da %.3f)  gn %.2f  lr %.2e  "
                         "%.1f img/s  data wait %.0f%%", self.epoch, i + 1, self.steps_per_epoch, items["total"], items["cls"],
                         items["l1"], items["giou"], items["lane_y"], items.get("da_ce", 0.0), items["grad_norm"],
                         self.optimizer.param_groups[0]["lr"], (i + 1) * self.cfg.batch / el, 100 * wait / max(el, 1e-9))
            t_ready = time.time()
        if n == 0:
            raise RuntimeError("zero optimizer updates this epoch, refusing validation and checkpointing")
        el = time.time() - t0
        out = {f"train/{k}": v / n for k, v in sums.items()}
        out["train/updates"] = n
        out["train/skipped"] = self.steps_per_epoch - n
        out["train/img_per_s"] = n * self.cfg.batch * self.world / max(el, 1e-9)
        out["train/data_wait_frac"] = wait / max(el, 1e-9)
        out["train/epoch_min"] = el / 60
        sources = sorted(set(self.mixed.sources))
        counts = torch.tensor([draws[s] for s in sources] + [exposure[k] for k in _SUPERVISION], device=self.device)
        if self.distributed:
            torch.distributed.all_reduce(counts)
        totals = counts.tolist()
        for source, count in zip(sources, totals):
            out[f"train/draws_{source}"] = count
        for key, count in zip(_SUPERVISION, totals[len(sources):]):
            out[f"train/labeled_{key}"] = count
            if self.supervision_counts is not None:
                self.supervision_counts[key] += count
        if self.device.type == "cuda":
            out["train/gpu_mem_gb"] = torch.cuda.max_memory_allocated(self.device) / 2 ** 30
        return out

    # ------------------------------------------------------------------ validation
    def validate(self, model: Optional[nn.Module] = None) -> Dict[str, float]:
        return _evaluate(model or self.ema.ema, self.vocab, self.cfg, self.val_sets, self.device, strict_fitness=True)

    # ------------------------------------------------------------------ loop
    def fit(self) -> Dict[str, float]:
        cfg = self.cfg
        last = {}
        if self.epoch >= cfg.epochs:
            raise ValueError(f"resume starts at epoch {self.epoch}, set epochs greater than that to continue")
        while self.epoch < cfg.epochs:
            t0 = time.time()
            train_items = self.train_epoch()
            self.epoch += 1
            # Propagate failed validation or checkpoint writes to every rank. A blind
            # barrier on non-main ranks could leave them waiting until the DDP timeout.
            if self.distributed:
                failed = torch.zeros((), device=self.device, dtype=torch.int32)
            try:
                if self.main:
                    last = self._finish_epoch(train_items, t0)
            except Exception:
                if self.distributed:
                    failed.fill_(1)
                raise
            finally:
                if self.distributed:
                    torch.distributed.broadcast(failed, src=0)
            if self.distributed and failed.item():
                raise RuntimeError("validation or checkpointing failed on rank zero")
        return last

    def _finish_epoch(self, train_items, t0):
        cfg = self.cfg
        row = {"epoch": self.epoch, **train_items}
        do_val = not cfg.train_only and (self.epoch == cfg.epochs or
                                         (cfg.val_every > 0 and self.epoch % cfg.val_every == 0))
        val = self.validate() if do_val else {}
        row.update(val)
        row["time_s"] = time.time() - t0
        self.history.append(row)
        self._write_results(row)
        improved = do_val and val["fitness"] > self.best
        if do_val:
            self.best = max(self.best, val["fitness"])
        if improved:
            self.save(self.out / "weights" / "best.pt")
        self.save(self.out / "weights" / "last.pt")
        if do_val:
            LOG.info("epoch %d/%d  train loss %.3f  %.0f img/s  fitness %.4f (best %.4f)  %s", self.epoch, cfg.epochs,
                     train_items.get("train/total", 0.0), train_items["train/img_per_s"], val["fitness"], self.best,
                     "  ".join(f"{k}={v:.3f}" for k, v in sorted(val.items()) if "/" in k and ("mAP50-95" in k or k.endswith("mIoU") or k.endswith("lane_F1"))))
        else:
            LOG.info("epoch %d/%d  train loss %.3f  %.0f img/s  (no validation this epoch)", self.epoch, cfg.epochs,
                     train_items.get("train/total", 0.0), train_items["train/img_per_s"])
        return row

    def _write_results(self, row: Dict[str, float]) -> None:
        path = self.out / "results.csv"
        keys = sorted(set(k for r in self.history for k in r), key=lambda k: (k != "epoch", k))
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in self.history:
                w.writerow({k: r.get(k, "") for k in keys})

    # ------------------------------------------------------------------ checkpoints
    def save(self, path: Path) -> None:
        state = {"model": _unwrap(self.model).state_dict(), "ema": self.ema.ema.state_dict(), "ema_updates": self.ema.updates,
                 "data_id": self.data_id, "schema": _schema(), "world": self.world,
                 "supervision_counts": self.supervision_counts,
                 "optimizer": self.optimizer.state_dict(), "scheduler": self.scheduler.state_dict(), "scaler": self.scaler.state_dict(),
                 "epoch": self.epoch, "step": self.step, "best": self.best, "history": self.history,
                 "cfg": self.cfg.to_dict(), "data": self.data.to_dict(), "vocab": self.vocab.names, "aliases": self.vocab.aliases}
        if self.distill is not None:
            state["distill_proj"] = _unwrap(self.distill.proj).state_dict()
        # Publish complete files only. A failed write leaves the previous checkpoint intact.
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as tmp:
            temporary = Path(tmp.name)
        try:
            torch.save(state, temporary)
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    def load(self, path: str | Path) -> None:
        ck = torch.load(path, map_location="cpu", weights_only=True)
        if ck["vocab"] != self.vocab.names or ck.get("aliases", {}) != self.vocab.aliases:
            raise ValueError("checkpoint sign vocabulary or aliases differ, pass --signs <run>/signs.json")
        if ck.get("schema") != _schema() or ck.get("data_id") != self.data_id:
            raise ValueError("checkpoint label schema or source manifests differ or are missing, cannot safely resume")
        if ck.get("world") != self.world:
            raise ValueError("checkpoint world size differs, cannot preserve optimizer schedule")
        # Allow longer runs and operational changes. Changing heads, losses, sampling or the
        # optimizer in place would make old parameter groups or best fitness incomparable.
        ignored = {"epochs", "workers", "val_batch", "val_every", "log_every"}
        changed = [k for k, v in self.cfg.to_dict().items() if k not in ignored and ck["cfg"].get(k) != v]
        if changed:
            raise ValueError(f"resume configuration differs from checkpoint: {changed}")
        if ck["epoch"] >= self.cfg.epochs:
            raise ValueError("resume requires epochs greater than the completed epoch count")
        _unwrap(self.model).load_state_dict(ck["model"])
        self.ema.ema.load_state_dict(ck["ema"])
        self.ema.updates = ck["ema_updates"]
        self.optimizer.load_state_dict(ck["optimizer"])
        self.scheduler.load_state_dict(ck["scheduler"])
        self.scaler.load_state_dict(ck["scaler"])
        if self.distill is not None:
            _unwrap(self.distill.proj).load_state_dict(ck["distill_proj"])
        self.epoch, self.step, self.best, self.history = ck["epoch"], ck["step"], ck["best"], ck.get("history", [])
        self.supervision_counts = ck.get("supervision_counts")
        LOG.info("resumed %s at epoch %d (step %d, best %.4f)", path, self.epoch, self.step, self.best)


def load_for_eval(weights: str | Path, device: str = "cpu", ema: bool = True):
    """(model, vocab, cfg) from a checkpoint, for validation / export."""
    ck = torch.load(weights, map_location="cpu", weights_only=True)
    if "schema" in ck and ck["schema"] != _schema():
        raise ValueError("checkpoint label schema differs from this installation")
    cfg = TrainCfg.from_dict(ck["cfg"])
    if "norm_mode" not in ck["cfg"].get("model", {}):
        cfg.model.norm_mode = "imagenet"  # previous releases normalized all backbones identically
    cfg.model.pretrained = False  # the checkpoint carries the weights
    cfg.distill.enabled = False
    vocab = SignVocab(ck["vocab"], ck.get("aliases"))
    model = build_model(cfg, len(vocab))
    model.load_state_dict(ck["ema"] if ema else ck["model"])
    model.supervision_counts = ck.get("supervision_counts")
    return model.to(device).eval(), vocab, cfg
