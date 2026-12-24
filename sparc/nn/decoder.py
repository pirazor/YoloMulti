"""One deformable-attention decoder with typed queries: road users (agents), traffic elements and lanes.

The three query types share the decoder layers: one self-attention over all queries (with a learnt type
embedding, so lanes and agents can inform each other), one multi-scale deformable cross-attention over the
encoder maps (one value projection, three query sets), one FFN. They differ in reference geometry and heads:

* agent queries (``n_agents``): selected from encoder tokens (RT-DETR query selection over the agent classes),
  reference **box** refined per layer; heads: class (8), box, 3D state (log-depth, sin/cos yaw, log l/w/h), ID
  embedding;
* element queries (``n_elements``): selected over the element classes (light / sign), reference box; heads:
  class (2), attribute (13: colour or meaning), fine sign class (vocabulary size);
* lane queries (``n_lanes``): learnt, reference **point**; heads: lateral offset ``y`` and height ``z`` (metres,
  ego frame) at the forward anchors, per-anchor visibility, existence, order relative to ego, travel direction,
  continuity, type. Optionally an independent image curve predicts normalized (x, y) and visibility logits.

The optional stride-4 path replaces some element slots with local proposals. Its center logits receive dense
supervision, while global proposals keep their original encoder losses. The same map supplies sparse patches
for element recognition and lane refinement. All new features are off by default for checkpoint compatibility.

Metric outputs (lane offsets in metres, 3D depth / size) depend on the camera: a :class:`CameraEmbed` of the
intrinsics and the mount (``K``, ``cam2ego``) is added to every query's positional embedding, so the same pixels
under a different focal length, principal point, height or pitch map to the right metric targets (scale and
translation augmentation change ``K``; height jitter and the mirrored camera change ``cam2ego``).

In training mode ``forward`` also returns every layer's outputs (``aux``) and the encoder's top-k proposals
(``enc_logits`` over the 10 agent + element classes, ``enc_box``; RT-DETR's query-selection loss).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from sparc.data.schema import (AGENT_CLASSES, ELEMENT_ATTRS, ELEMENT_CLASSES, LANE_CONTINUITY, LANE_DIRECTIONS,
                               LANE_ORDER_RANGE, LANE_TYPES, LANE_X_ANCHORS)
from sparc.nn.common import MLP, bias_init_with_prob, inverse_sigmoid, l2_normalize
from sparc.nn.deform_attn import MSDeformAttn, ms_deform_attn
from sparc.nn.detail import LocalEvidence

N_ORDER = 2 * LANE_ORDER_RANGE  # -3..-1, 1..3
Y_RANGE = 40.0                  # lateral range of the lane head (m): a 60 deg camera sees +-35 m at 60 m


@dataclass
class DecoderCfg:
    d: int = 256
    layers: int = 3
    heads: int = 8
    points: int = 4
    ffn: int = 1024
    n_agents: int = 200
    n_elements: int = 50
    n_lanes: int = 24
    n_anchors: int = len(LANE_X_ANCHORS)
    n_cls: int = len(AGENT_CLASSES)
    n_el_cls: int = len(ELEMENT_CLASSES)
    n_attr: int = len(ELEMENT_ATTRS)
    n_sign: int = 1              # fine sign vocabulary size (set from the data manifest)
    id_dim: int = 64
    attn_mode: str = "grid_sample"
    local_elements: int = 0      # included in n_elements
    element_priors: bool = False  # 12/24/48 pixel squares on the global feature levels
    image_lanes: bool = False
    lane_fan: bool = False
    shared_values: bool = False
    merged_attention: bool = False
    fixed_lane_refs: bool = False  # reuse the learned points instead of per-layer point deltas


class CameraEmbed(nn.Module):
    """(K, cam2ego, image size) -> (B, d): normalised focal lengths / principal point, mount height, pitch, roll."""

    def __init__(self, d: int):
        super().__init__()
        self.mlp = MLP(7, d, d, 2)

    @staticmethod
    def features(K: torch.Tensor, cam2ego: torch.Tensor, hw: Tuple[int, int]) -> torch.Tensor:
        h, w = hw
        fx, fy, cx, cy = K[:, 0, 0] / w, K[:, 1, 1] / h, K[:, 0, 2] / w - 0.5, K[:, 1, 2] / h - 0.5
        R, t = cam2ego[:, :3, :3], cam2ego[:, :3, 3]
        # atan (not atan2 / hypot: those have no ONNX symbolic); a forward camera has axis_x > 0
        axis = R[:, :, 2]                                         # optical axis in the ego frame
        pitch = torch.atan(-axis[:, 2] / axis[:, 0].clamp(min=1e-3))  # > 0 looks down
        xaxis = R[:, :, 0]                                        # camera x in the ego frame (mirrored when flipped)
        roll = torch.atan(xaxis[:, 2] / torch.sqrt(xaxis[:, 0] ** 2 + xaxis[:, 1] ** 2).clamp(min=1e-3))
        return torch.stack([fx, fy, cx, cy, t[:, 2] / 2.0, pitch, roll], -1)

    def forward(self, K: torch.Tensor, cam2ego: torch.Tensor, hw: Tuple[int, int]) -> torch.Tensor:
        return self.mlp(self.features(K, cam2ego, hw).to(self.mlp.layers[0].weight.dtype))


class DecoderLayer(nn.Module):
    def __init__(self, c: DecoderCfg, levels: int):
        super().__init__()
        self.merged = c.merged_attention
        self.sa = nn.MultiheadAttention(c.d, c.heads, batch_first=True)
        self.ca = MSDeformAttn(c.d, c.heads, levels, c.points, c.attn_mode)
        self.n1, self.n2, self.n3 = nn.LayerNorm(c.d), nn.LayerNorm(c.d), nn.LayerNorm(c.d)
        self.ffn = nn.Sequential(nn.Linear(c.d, c.ffn), nn.ReLU(inplace=True), nn.Linear(c.ffn, c.d))

    def _merged_attention(self, q, refs, value, shapes):
        """Scale offsets per reference geometry, then sample all query types together."""
        a = self.ca
        b, n = q.shape[:2]
        offsets = a.offsets(q).view(b, n, a.heads, a.levels, a.points, 2)
        weights = a.weights(q).view(b, n, a.heads, -1).softmax(-1).view(b, n, a.heads, a.levels, a.points)
        boxes, points = torch.cat(refs[:2], 1), refs[2]
        k = boxes.shape[1]
        box_loc = boxes[:, :, None, None, None, :2] + offsets[:, :k] / a.points * boxes[:, :, None, None, None, 2:] * 0.5
        scale = q.new_tensor([[w, h] for h, w in shapes])
        point_loc = points[:, :, None, None, None, :] + offsets[:, k:] / scale[None, None, None, :, None, :]
        return a.out(ms_deform_attn(value, shapes, torch.cat((box_loc, point_loc), 1), weights, a.mode))

    def forward(self, x, pos, refs: Sequence[torch.Tensor], value, shapes):
        """``refs``: one reference tensor per query group, in the order the groups are concatenated in ``x``."""
        q = x + pos
        x = self.n1(x + self.sa(q, q, x, need_weights=False)[0])
        q = x + pos
        if self.merged:
            attended = self._merged_attention(q, refs, value, shapes)
        else:
            parts, start = [], 0
            for r in refs:
                n = r.shape[1]
                parts.append(self.ca.attend(q[:, start:start + n], r, value, shapes))
                start += n
            attended = torch.cat(parts, 1)
        x = self.n2(x + attended)
        return self.n3(x + self.ffn(x))


class TypedQueryDecoder(nn.Module):
    def __init__(self, cfg: DecoderCfg = DecoderCfg(), levels: int = 3):
        super().__init__()
        c = self.cfg = cfg
        if not 0 <= c.local_elements < c.n_elements:
            raise ValueError("local_elements must leave at least one global element slot")
        if c.lane_fan and not c.image_lanes:
            raise ValueError('lane_fan requires image_lanes')
        if c.layers < 1:
            raise ValueError("decoder needs at least one layer")
        n_sel = c.n_cls + c.n_el_cls
        # query selection (RT-DETR): class logits + box proposal per encoder token
        self.enc_out = nn.Sequential(nn.Linear(c.d, c.d), nn.LayerNorm(c.d))
        self.enc_cls = nn.Linear(c.d, n_sel)
        self.enc_box = MLP(c.d, c.d, 4, 3)
        # lane queries
        self.lane_content = nn.Embedding(c.n_lanes, c.d)
        self.lane_ref = nn.Embedding(c.n_lanes, 2)
        self.type_emb = nn.Embedding(3, c.d)
        self.camera = CameraEmbed(c.d)
        self.pos_box = MLP(4, 2 * c.d, c.d, 2)
        self.pos_pt = MLP(2, 2 * c.d, c.d, 2)
        self.layers = nn.ModuleList(DecoderLayer(c, levels) for _ in range(c.layers))
        if c.shared_values:
            # Only the first layer owns the projection. Offsets and attention weights remain independent.
            for layer in self.layers[1:]:
                layer.ca.value = nn.Identity()
        self.box_delta = nn.ModuleList(MLP(c.d, c.d, 4, 3) for _ in range(c.layers))
        self.pt_delta = nn.ModuleList(MLP(c.d, c.d, 2, 2) for _ in range(0 if c.fixed_lane_refs else c.layers))
        # agent heads
        self.cls = nn.Linear(c.d, c.n_cls)
        self.box3d = MLP(c.d, c.d, 6, 2)
        self.id_emb = MLP(c.d, c.d, c.id_dim, 2)
        # element heads
        self.el_cls = nn.Linear(c.d, c.n_el_cls)
        self.el_attr = nn.Linear(c.d, c.n_attr)
        self.el_sign = nn.Linear(c.d, max(1, c.n_sign))
        # lane heads
        self.lane_y = MLP(c.d, c.d, c.n_anchors, 3)
        self.lane_z = MLP(c.d, c.d, c.n_anchors, 2)
        self.lane_vis = nn.Linear(c.d, c.n_anchors)
        self.lane_exist = nn.Linear(c.d, 1)
        self.lane_order = nn.Linear(c.d, N_ORDER)
        self.lane_dir = nn.Linear(c.d, len(LANE_DIRECTIONS))
        self.lane_cont = nn.Linear(c.d, len(LANE_CONTINUITY))
        self.lane_type = nn.Linear(c.d, len(LANE_TYPES))
        self.local = (LocalEvidence(c.d, c.local_elements, c.n_el_cls, c.image_lanes, c.attn_mode,
                                    fan_slots=c.n_lanes if c.lane_fan else 0)
                      if c.local_elements or c.image_lanes else None)
        self._reset()

    def _reset(self):
        b = bias_init_with_prob(0.01)
        for l in (self.enc_cls, self.cls, self.el_cls, self.lane_exist):
            nn.init.constant_(l.bias, b)
        for m in list(self.box_delta) + list(self.pt_delta) + [self.enc_box, self.lane_z]:
            nn.init.zeros_(m.layers[-1].weight)
            nn.init.zeros_(m.layers[-1].bias)
        with torch.no_grad():  # lane references spread across the lower image
            n = self.cfg.n_lanes
            self.lane_ref.weight[:, 0] = inverse_sigmoid(torch.linspace(0.05, 0.95, n))
            self.lane_ref.weight[:, 1] = inverse_sigmoid(torch.full((n,), 0.75))
            nn.init.zeros_(self.lane_y.layers[-1].weight)
            self.lane_y.layers[-1].bias.fill_(0.0)

    @staticmethod
    def anchors(shapes: Sequence[Tuple[int, int]], device, dtype, square_hw=None) -> torch.Tensor:
        """(1, S, 4) anchor boxes in logit space, one per encoder token (RT-DETR)."""
        out = []
        for lvl, (h, w) in enumerate(shapes):
            gy, gx = torch.meshgrid(torch.arange(h, device=device, dtype=dtype),
                                    torch.arange(w, device=device, dtype=dtype), indexing="ij")
            xy = torch.stack([(gx + 0.5) / w, (gy + 0.5) / h], -1).flatten(0, 1)
            if square_hw is None:
                wh = torch.full_like(xy, 0.05 * 2.0 ** lvl)
            else:
                size = 12.0 * 2 ** lvl
                wh = xy.new_tensor([size / square_hw[1], size / square_hw[0]]).expand_as(xy)
            out.append(torch.cat([xy, wh], -1))
        return inverse_sigmoid(torch.cat(out, 0).float())[None]

    def _select(self, enc, enc_logits, anchors, scores, k):
        """Top-k tokens by ``scores`` (B, S) -> (content (B, k, d), reference boxes (B, k, 4) sigmoid, indices)."""
        topk = scores.topk(k, dim=1).indices
        sel = torch.gather(enc, 1, topk[..., None].expand(-1, -1, enc.shape[-1]))
        box = self.enc_box(sel) + torch.gather(anchors, 1, topk[..., None].expand(-1, -1, 4))
        return sel.detach(), box.sigmoid().detach(), box, topk

    def forward(self, feats: List[torch.Tensor], K: Optional[torch.Tensor] = None,
                cam2ego: Optional[torch.Tensor] = None, hw: Optional[Tuple[int, int]] = None,
                detail: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        c = self.cfg
        shapes = [tuple(f.shape[-2:]) for f in feats]
        hw = hw or (shapes[0][0] * 8, shapes[0][1] * 8)
        if self.local is not None and (detail is None or detail.shape[1:] != (32, hw[0] // 4, hw[1] // 4)):
            raise ValueError("local elements and image lanes require a 32-channel stride-4 detail map")
        memory = torch.cat([f.flatten(2).transpose(1, 2) for f in feats], 1)  # (B, S, d)
        b = memory.shape[0]
        enc = self.enc_out(memory)
        enc_logits = self.enc_cls(enc)
        # Keep reference geometry in FP32. The upper logit clamp rounds to 1 in FP16 and BF16.
        anchors = self.anchors(shapes, memory.device, torch.float32).expand(b, -1, -1)
        x_agent, ref_a, box_a, topk_a = self._select(enc, enc_logits, anchors, enc_logits[..., :c.n_cls].max(-1).values, c.n_agents)
        if c.element_priors:
            anchors = self.anchors(shapes, memory.device, torch.float32, square_hw=hw).expand(b, -1, -1)
        x_el, ref_e, box_e, topk_e = self._select(enc, enc_logits, anchors, enc_logits[..., c.n_cls:].max(-1).values,
                                                   c.n_elements - c.local_elements)
        if c.local_elements:
            local_x, local_box, center_logits, local_indices = self.local.select(detail)
            x_el = torch.cat((x_el, local_x), 1)
            ref_e = torch.cat((ref_e, local_box), 1)
        element_proposals = ref_e
        x_lane = self.lane_content.weight[None].expand(b, -1, -1)
        ref_l = self.lane_ref.weight[None].expand(b, -1, -1).sigmoid()
        x = torch.cat([x_agent, x_el, x_lane], 1)
        type_pos = torch.cat([self.type_emb.weight[0:1].expand(c.n_agents, -1), self.type_emb.weight[1:2].expand(c.n_elements, -1),
                              self.type_emb.weight[2:3].expand(c.n_lanes, -1)], 0)[None]
        if K is not None and cam2ego is not None:
            type_pos = type_pos + self.camera(K, cam2ego, hw)[:, None, :]
        na, ne = c.n_agents, c.n_elements
        outs = []
        if c.shared_values:
            value = self.layers[0].ca.project_value(memory)
        for i, layer in enumerate(self.layers):
            boxes = torch.cat((ref_a, ref_e), 1)
            pos = torch.cat([self.pos_box(boxes), self.pos_pt(ref_l)], 1) + type_pos
            if not c.shared_values:
                value = layer.ca.project_value(memory)
            x = layer(x, pos, (ref_a, ref_e, ref_l), value, shapes)
            xa, xe, xl = x[:, :na], x[:, na:na + ne], x[:, na + ne:]
            updated = (self.box_delta[i](x[:, :na + ne]) + inverse_sigmoid(boxes.float())).sigmoid()
            new_a, new_e = updated[:, :na], updated[:, na:]
            new_l = ref_l if c.fixed_lane_refs else (self.pt_delta[i](xl) + inverse_sigmoid(ref_l.float())).sigmoid()
            last = i == len(self.layers) - 1
            if self.training or last:
                attr, rows = xe, None
                if last and self.local is not None:
                    attr, rows = self.local(detail, xe, new_e, xl)
                heads = self._heads(xa, xe, xl, new_a, new_e, new_l, attr)
                if rows is not None:
                    heads["rows"] = rows
                outs.append(heads)
            ref_a, ref_e = (new_a.detach(), new_e.detach()) if self.training else (new_a, new_e)
            if not c.fixed_lane_refs:
                ref_l = new_l.detach() if self.training else new_l
        out = outs[-1]
        if not self.training:
            out["el_proposals"] = element_proposals  # validation-only top-k diagnostic
        if self.training:
            out["aux"] = outs[:-1]
            idx = torch.cat([topk_a, topk_e], 1)
            out["enc_logits"] = torch.gather(enc_logits, 1, idx[..., None].expand(-1, -1, enc_logits.shape[-1]))
            out["enc_box"] = torch.cat([box_a, box_e], 1).sigmoid()  # the selected proposals (query-selection loss)
            out["topk"] = (topk_a, topk_e)
            if c.local_elements:
                out["center_logits"] = center_logits
                out["local_indices"] = local_indices
        return out

    def _heads(self, xa, xe, xl, box_a, box_e, pt_l, attr=None) -> Dict[str, torch.Tensor]:
        attr = xe if attr is None else attr
        return {
            "logits": self.cls(xa), "boxes": box_a, "box3d": self.box3d(xa), "id_emb": l2_normalize(self.id_emb(xa)),
            "el_logits": self.el_cls(xe), "el_boxes": box_e, "el_attr_logits": self.el_attr(attr),
            "el_sign_logits": self.el_sign(attr),
            "lane_y": Y_RANGE * torch.tanh(self.lane_y(xl) / Y_RANGE), "lane_z": self.lane_z(xl),
            "lane_vis_logits": self.lane_vis(xl), "lane_exist_logits": self.lane_exist(xl).squeeze(-1), "lane_ref": pt_l,
            "lane_order_logits": self.lane_order(xl), "lane_dir_logits": self.lane_dir(xl),
            "lane_cont_logits": self.lane_cont(xl), "lane_type_logits": self.lane_type(xl),
        }
