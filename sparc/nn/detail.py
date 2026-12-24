"""Sparse reads of the shared stride-4 road features for traffic elements and image-space lanes."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from sparc.nn.common import bias_init_with_prob, inverse_sigmoid
from sparc.nn.deform_attn import _bilinear_gather


class LocalEvidence(nn.Module):
    """Allocate just the active heads. The fine feature map never enters the attention memory."""

    def __init__(self, d: int, n_local: int, n_el_cls: int, image_lanes: bool, mode: str,
                 channels: int = 32, rows: int = 12, fan_slots: int = 0):
        super().__init__()
        self.n_local, self.image_lanes, self.mode, self.rows = n_local, image_lanes, mode, rows
        if n_local:
            self.score = nn.Conv2d(channels, n_el_cls, 1)
            nn.init.constant_(self.score.bias, bias_init_with_prob(0.01))
            self.seed = nn.Linear(channels, d)
            self.delta = nn.Linear(channels, 4)
            nn.init.zeros_(self.delta.weight)
            nn.init.zeros_(self.delta.bias)
            self.attr = nn.Linear(9 * channels, d)
            gy, gx = torch.meshgrid(torch.linspace(-0.4, 0.4, 3), torch.linspace(-0.4, 0.4, 3), indexing="ij")
            self.register_buffer("patch", torch.stack([gx, gy], -1).reshape(1, 1, 9, 2), persistent=False)
        if image_lanes:
            self.endpoint = nn.Linear(d, 2)
            self.coarse = nn.Linear(d, rows)
            self.refine = nn.Sequential(nn.Linear(3 * channels, channels), nn.SiLU(), nn.Linear(channels, 2))
            self.register_buffer("fractions", torch.linspace(0., 1., rows), persistent=False)
            self.register_buffer("side", torch.tensor([-1., 0., 1.]), persistent=False)

            self.register_buffer("fan", None, persistent=False)
            if fan_slots:
                # Initialize slots as distinct, nearly straight lines. Each row remains
                # independently movable. No lane annotations or camera pose enter the prior.
                dx = (torch.arange(fan_slots) + 0.5) / fan_slots - 0.5
                rays = 0.5 + dx[:, None] * (0.10 + 0.85 * self.fractions)
                self.fan = inverse_sigmoid(rays)[None]
                with torch.no_grad():
                    self.coarse.weight.mul_(0.015)
                    self.coarse.bias.zero_()
                    self.endpoint.weight.mul_(0.05)
                    self.endpoint.bias.copy_(torch.tensor([0.43, 1.85]))
                    self.refine[-1].weight.mul_(0.05)
                    self.refine[-1].bias.copy_(torch.tensor([0., 1.]))

    def select(self, detail: torch.Tensor):
        """Select one candidate per 8x8 image tile and rank the tiles.

        Only the indices go through top-k. All center logits need a separate dense loss.
        The returned boxes start at the centers of the winning stride-4 cells at 8x8 pixels.
        """
        b, _, h, w = detail.shape
        if h % 2 or w % 2 or self.n_local > (h // 2) * (w // 2):
            raise ValueError("local_elements requires enough complete 2x2 tiles in the stride-4 map")
        # In mixed precision a large negative bias can erase the small ranking differences.
        with torch.autocast(device_type=detail.device.type, enabled=False):
            logits = self.score(detail.to(self.score.weight.dtype))
        scores = logits.float().amax(1).reshape(b, h // 2, 2, w // 2, 2).transpose(2, 3).reshape(b, -1, 4)
        confidence = scores.amax(2)
        best, tiles = confidence.topk(self.n_local, dim=1)
        # On nearly flat tiles, convolution rounding in different runtimes used to
        # move a box by 4 pixels. Prefer the first phase within 4e-6 logit units
        # of the maximum. The tile ranking and the supervised logits stay exact.
        tile_scores = scores.gather(1, tiles[..., None].expand(-1, -1, 4))
        phase = (tile_scores >= best[..., None] - 4e-6).float().argmax(2)
        # The tile-to-flat map and priors fold into the exported graph at fixed input size.
        cells = torch.arange(h * w, device=detail.device).view(h // 2, 2, w // 2, 2).transpose(1, 2).reshape(-1)
        idx = cells[4 * tiles + phase]
        values = detail.flatten(2).transpose(1, 2)
        chosen = values.gather(1, idx[..., None].expand(-1, -1, values.shape[-1]))
        gy, gx = torch.meshgrid(torch.arange(h, device=detail.device, dtype=torch.float32),
                                torch.arange(w, device=detail.device, dtype=torch.float32), indexing="ij")
        centers = torch.stack(((gx + 0.5) / w, (gy + 0.5) / h), -1).reshape(-1, 2)
        wh = centers.new_tensor([2.0 / w, 2.0 / h]).expand_as(centers)
        priors = inverse_sigmoid(torch.cat((centers, wh), 1))
        boxes = (priors[idx] + self.delta(chosen)).sigmoid()
        return self.seed(chosen), boxes, logits, idx

    def _sample(self, detail, grid):
        # Normalize the pixel-edge coordinates for align_corners=False. Clip the fallback to the
        # centers of the outer cells so its zero padding is equivalent to border padding.
        grid = grid.unsqueeze(1)
        if self.mode == "gather":
            h, w = detail.shape[-2:]
            margin = grid.new_tensor([0.5 / w, 0.5 / h])
            grid = torch.minimum(torch.maximum(grid, margin), 1 - margin)
            features = _bilinear_gather(detail, 2 * grid - 1)
        else:
            features = F.grid_sample(detail, 2 * grid - 1, padding_mode="border", align_corners=False)
        return features.squeeze(2).transpose(1, 2)

    def forward(self, detail, elements, boxes, lanes):
        """Read 3x3 element patches and three samples per lane knot with a single sampler."""
        b, n, _ = elements.shape
        grids = []
        if self.n_local:
            patch = boxes[:, :, None, :2] + self.patch * boxes[:, :, None, 2:]
            grids.append(patch.flatten(1, 2))
        if self.image_lanes:
            # Visible interval in increasing normalized image y. Predict at least 10% of the
            # remaining height below the first point, even if the endpoint logits saturate.
            limits = self.endpoint(lanes).float().sigmoid()
            top = limits[..., :1] * 0.85
            bottom = top + (0.1 + 0.9 * limits[..., 1:]) * (1 - top)
            y = top + (bottom - top) * self.fractions
            raw = self.coarse(lanes).float()
            x = (raw if self.fan is None else raw + self.fan).sigmoid()
            # One stride-4 cell on either side at every sampled row.
            u = x[..., None] + self.side / detail.shape[-1]
            lane_grid = torch.stack((u, y[..., None].expand_as(u)), -1)
            grids.append(lane_grid.flatten(1, 3))

        features = self._sample(detail, torch.cat(grids, 1))
        if self.n_local:
            elements = elements + self.attr(features[:, :n * 9].reshape(b, n, -1))
            features = features[:, n * 9:]
        rows = None
        if self.image_lanes:
            refine = self.refine(features.reshape(b, lanes.shape[1], self.rows, -1))
            x = (x + refine[..., 0].tanh() * (2.0 / detail.shape[-1])).clamp(0, 1)
            rows = torch.stack((x, y, refine[..., 1]), -1)
        return elements, rows
