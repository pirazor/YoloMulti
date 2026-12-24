"""Learning signals for small traffic elements and image-space lanes."""

import json

import numpy as np
import pytest
import torch

from sparc.data.dataset import AugCfg, SparcDataset, collate, image_lane_target
from sparc.data.schema import EL_SIGN, LabelMask, LaneInstance, Sample, ground_cam2ego
from sparc.data.synthetic import make_dataset
from sparc.data.virtual_camera import VirtualCamera
from sparc.data.vocab import SignVocab
from sparc.nn.criterion import Criterion, LossGains, mal_loss
from sparc.nn.decoder import DecoderCfg
from sparc.nn.detail_losses import center_focal, lane_image_losses
from sparc.nn.model import SparcCfg, SparcNet


def test_openlane_requires_extrinsic_only_conversion(tmp_path):
    samples = tmp_path / "train" / "samples"
    samples.mkdir(parents=True)
    (samples / "frame.npz").touch()
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"source": "openlane"}))
    with pytest.raises(ValueError, match="stale OpenLane"):
        SparcDataset(tmp_path, "train", SignVocab())
    manifest.write_text(json.dumps({"source": "openlane", "camera_source": "openlane_extrinsic_v1"}))
    assert len(SparcDataset(tmp_path, "train", SignVocab())) == 1


def test_center_masks_classes_padding_empty_images_and_duplicates():
    z = torch.full((3, 2, 4, 8), -4., requires_grad=True)
    batch = {"label_mask": {"elements": torch.tensor([True, True, False])},
             "el_vocab": torch.tensor([[False, True], [True, True], [False, False]]),
             "el_boxes": [torch.tensor([[.51, .30, .1, .1]] * 2), torch.empty(0, 4), torch.empty(0, 4)],
             "el_cls": [torch.tensor([EL_SIGN, EL_SIGN]), torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long)],
             "valid_bounds": torch.tensor([[.125, 0, 1, 1]] * 3)}
    center_focal(z, batch).backward()
    assert z.grad[0, EL_SIGN, 1, 4] < 0 and (z.grad < 0).sum() == 1
    assert not z.grad[0, 0].any() and not z.grad[2].any()
    assert not z.grad[:, :, :, 0].any()
    assert (z.grad[1, :, :, 1:] > 0).all()  # an annotated, genuinely empty image
    batch["label_mask"]["elements"][:] = False
    assert center_focal(z, batch) == 0


def test_row_interpolation_uses_detached_predicted_rows():
    gt = torch.tensor([[[.1, .1], [.9, .9]]])
    v = torch.linspace(.2, .8, 12)
    rows = torch.stack([v, v, torch.ones_like(v) * 8], -1)[None].requires_grad_()
    terms = lane_image_losses(rows, gt, (192, 320))
    assert terms["lane_span"] > 0 and terms["lane_row"] < 1e-8
    assert terms["lane_row_vis"] < .001
    shifted = (rows.detach() + torch.tensor([.03, 0., 0.])).requires_grad_()
    lane_image_losses(shifted, gt, (192, 320))["lane_row"].backward()
    assert (shifted.grad[..., 0] > 0).all()
    assert not shifted.grad[..., 1:].any()  # the curve cannot improve x by sliding y
    disjoint = torch.tensor([[[.2, .02, 0.], [.21, .05, 0.]]], requires_grad=True)
    terms = lane_image_losses(disjoint, gt, (192, 320))
    assert terms["lane_row"] == 0
    sum(terms.values()).backward()
    assert (disjoint.grad[..., 1] < 0).all() and (disjoint.grad[..., 2] > 0).all()
    for missing in (gt[:0], gt * torch.nan):
        losses = lane_image_losses(rows[:len(missing)], missing, (192, 320))
        assert all(v == 0 for v in losses.values())


def test_clipped_curve_exact_crossings_and_gaps():
    bounds = np.array([0, 0, 99, 99])
    pts = np.array([[110., 90.], [-10., 30.]])
    xy = image_lane_target(pts, bounds, (100, 100))
    np.testing.assert_allclose(xy[[0, -1]], [[0, .35], [.99, .845]], atol=1.e-6)
    # A portion outside the frame cannot become an interpolated on-road segment.
    gap = image_lane_target(np.array([[60., 90.], [120., 50.], [60., 10.]]), bounds, (100, 100))
    assert np.isnan(gap[len(gap) // 2, 0])
    pred = torch.from_numpy(np.nan_to_num(gap))[None]
    pred = torch.cat([pred, torch.ones_like(pred[..., :1])], 2).requires_grad_()
    losses = lane_image_losses(pred, torch.from_numpy(gap)[None], (100, 100))
    sum(losses.values()).backward()
    assert not pred.grad[0, len(gap) // 2].any()


def test_image_only_lane_survives_flip_and_carries_no_metric_loss(tmp_path):
    import cv2

    cam = VirtualCamera((96, 160))
    samples = tmp_path / "train" / "samples"
    samples.mkdir(parents=True)
    assert cv2.imwrite(str(samples / "f.png"), np.zeros((*cam.hw, 3), np.uint8))
    # Entirely above the nominal horizon, so the ground-plane lift produces no anchors.
    s = Sample(image="f.png", hw=cam.hw, K=cam.K, cam2ego=ground_cam2ego(1.4), source="test",
               licence="own", label_mask=LabelMask(lane_geom=True), calib="nominal",
               lanes=[LaneInstance(np.array([[40., 40.], [80., 10.]]))])
    s.save(samples / "f.npz")
    aug = AugCfg(scale=(1., 1.), translate=0., hflip=1., hsv_h=0, hsv_s=0, hsv_v=0)
    ds = SparcDataset(tmp_path, "train", SignVocab(), cam, augment=aug, image_lanes=True)
    batch = collate([ds[0]])
    assert batch["lane_vis"][0].shape[0] == 1 and not batch["lane_vis"][0].any()
    gt = batch["lane_rows"][0]
    torch.testing.assert_close(gt[0, [0, -1]], torch.tensor([[79/160, 10/96], [119/160, 40/96]]))
    pred = torch.tensor([[[[.50, .15, 0.], [.60, .35, 0.]]]], requires_grad=True)
    out = {"rows": pred, "lane_y": torch.randn(1, 1, 20), "lane_z": torch.randn(1, 1, 20),
           "lane_vis_logits": torch.randn(1, 1, 20), "lane_exist_logits": torch.zeros(1, 1)}
    items = {}
    Criterion()._lane_losses(out, batch, "", items)
    assert all(items[k] == 0 for k in ["lane_y", "lane_z", "lane_vis"])
    sum(items.values()).backward()
    assert pred.grad.isfinite().all() and pred.grad.abs().sum() > 0


def test_lane_assignment_respects_calibration_and_image_only_targets():
    crit = Criterion()
    # The two coordinate systems deliberately recommend opposite assignments.
    py = torch.tensor([[-8.] * 20, [8.] * 20])
    y = torch.linspace(.2, .7, 12)
    rows = torch.stack([torch.stack([torch.full_like(y, x), y, y * 0], 1) for x in [.2, .8]])
    gt = rows.flip(0)[..., :2]
    args = py, torch.zeros(2), py.clone(), torch.ones_like(py).bool(), rows, gt
    assert crit.match_lanes(*args, trusted_metric=False)[1].tolist() == [1, 0]
    assert crit.match_lanes(*args, trusted_metric=True)[1].tolist() == [0, 1]


def test_global_ce_and_empty_vocab():
    z = torch.tensor([[[1., 0., 2.]]], requires_grad=True)
    out = {"el_sign_logits": z, "el_attr_logits": torch.zeros(1, 1, 13)}
    batch = {"label_mask": {"el_sign": [True], "el_attr": [False]},
             "el_sign": [torch.tensor([0])], "el_cls": [torch.tensor([EL_SIGN])]}
    pi = [(0, torch.tensor([0]))]
    gi = [torch.tensor([0])]
    items = {}
    crit = Criterion(LossGains(global_sign=True), [0, 0, 1])
    crit._element_extras(out, batch, items, "")(pi, gi, 1)
    items["el_sign"].backward()
    assert z.grad[0, 0, 2] > 0 and z.grad[0, 0, 0] < 0
    batch["el_sign"][0][0] = -1
    crit._element_extras(out, batch, items, "")(pi, gi, 1)
    assert items["el_sign"] == 0
    out["el_sign_logits"] = torch.ones((1, 1, 1))
    Criterion(LossGains(global_sign=True), [])._element_extras(out, batch, items, "")(pi, gi, 1)
    assert items["el_sign"] == 0


def test_mal_detach_and_encoder_duplicate_tokens():
    z = torch.zeros(1, requires_grad=True)
    mal_loss(z, torch.zeros(1), torch.ones(1), 1.5, detach=True).backward()
    assert z.grad.item() == pytest.approx(.5 ** 2.5)
    logits = torch.zeros((1, 2, 10), requires_grad=True)
    boxes = torch.tensor([[[.5, .5, .1, .1]] * 2])
    out = {"enc_logits": logits, "enc_box": boxes, "topk": (torch.tensor([[7]]), torch.tensor([[7]]))}
    batch = {"label_mask": {"agents": [True], "elements": [True]},
             "boxes": [boxes[0, :1]], "cls": [torch.tensor([2])], "cls_vocab": torch.ones(1, 8).bool(),
             "el_boxes": [boxes[0, :1]], "el_cls": [torch.tensor([1])], "el_vocab": torch.ones(1, 2).bool()}
    batch["label_mask"] = {k: torch.tensor(v) for k, v in batch["label_mask"].items()}
    losses = Criterion().enc_losses(out, batch)
    sum(losses.values()).backward()
    assert logits.grad[0, 0, 2] < 0 and logits.grad[0, 1, 9] < 0
    assert not logits.grad[0, 0, 8:].any() and not logits.grad[0, 1, :8].any()


@torch.random.fork_rng(devices=[])
def test_detail_backward_and_update_on_partially_labeled_batch(tmp_path):
    torch.manual_seed(119)
    make_dataset(tmp_path, n_train=3, n_val=1, seed=21, partial=False)
    vocab = SignVocab.from_manifests([tmp_path])
    cam = VirtualCamera((128, 192))
    ds = SparcDataset(tmp_path, "train", vocab, camera=cam, image_lanes=True)
    batch = collate([ds[i] for i in range(len(ds))])
    batch["label_mask"]["lane_geom"][2] = False
    batch["label_mask"]["elements"][2] = False
    cfg = DecoderCfg(d=64, ffn=256, n_agents=20, n_elements=12, n_lanes=6, n_sign=len(vocab), layers=2,
                     local_elements=6, element_priors=True, image_lanes=True,
                     shared_values=True, merged_attention=True, fixed_lane_refs=True)
    net = SparcNet(SparcCfg(backbone="yolo26s", imgsz=cam.hw, bev=False, decoder=cfg)).train()
    crit = Criterion(LossGains(mal_detach=True, global_sign=True), [0] * len(vocab))
    local = net.decoder.local
    before = {k: p.detach().clone() for k, p in local.named_parameters()}
    optimizer = torch.optim.AdamW(local.parameters(), lr=.001, weight_decay=0)
    out = net(batch["image"].float() / 255, batch["K"], batch["cam2ego"])
    out["center_logits"].retain_grad()
    out["rows"].retain_grad()
    total, logs = crit(out, batch)
    assert {"lane_row", "lane_row_vis", "lane_span", "center", "aux0_lane_exist", "enc_el_cls"} <= logs.keys()
    assert np.isfinite(list(logs.values())).all()
    total.backward()
    assert not out["center_logits"].grad[2].any() and not out["rows"].grad[2].any()
    optimizer.step()
    for key, p in local.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), key
        assert not torch.equal(before[key], p.detach()), key


def test_empty_rank_labels_and_missing_curve_config():
    empty = {"label_mask": {"lane_geom": torch.tensor([False])},
             "lane_rows": [torch.empty(0, 64, 2)], "image": torch.zeros(1, 3, 96, 160)}
    pred = torch.rand(1, 3, 12, 3, requires_grad=True)
    out = {"rows": pred, "lane_y": torch.randn(1, 3, 20), "lane_z": torch.randn(1, 3, 20),
           "lane_vis_logits": torch.randn(1, 3, 20), "lane_exist_logits": torch.zeros(1, 3)}
    items = {}
    Criterion()._lane_losses(out, empty, "", items)
    assert all(v == 0 for v in items.values())
    sum(items.values()).backward()
    assert pred.grad is not None and not pred.grad.any()
    empty.pop("lane_rows")
    with pytest.raises(ValueError, match="image_lanes=True"):
        Criterion()._lane_losses(out, empty, "", {})


def test_rejects_nonfinite_hungarian_cost():
    with pytest.raises(FloatingPointError, match="Hungarian"):
        Criterion().match_boxes(torch.tensor([[float("nan")]]), torch.ones(1, 4),
                                torch.tensor([0]), torch.ones(1, 4))
