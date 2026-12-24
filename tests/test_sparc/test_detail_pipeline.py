"""End-to-end contracts for the enhanced Stage A recipe and the validation measurements."""
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from sparc.data.converters.base import Writer
from sparc.data.schema import EL_LIGHT, EL_SIGN, LabelMask, Sample, ground_cam2ego
from sparc.data.virtual_camera import nominal_K
from sparc.engine.config import TrainCfg
from sparc.engine.evaluators import ElementEvaluator, LaneEvaluator
from sparc.engine.postprocess import postprocess
from sparc.engine.trainer import build_model
from sparc.nn.common import inverse_sigmoid
from sparc.nn.model import SparcDeploy, example_inputs
from sparc.tools.prepare import Found, cache_key

CONFIG = Path(__file__).parents[2] / "sparc/cfg/stage_a_detail.yaml"


@pytest.mark.parametrize("cheap", [True, False])
@torch.no_grad()
def test_detail_export_and_empty_vocabulary(cheap):
    cfg = TrainCfg.load(CONFIG, {"model.imgsz": [128, 192], "model.pretrained": False,
                                "model.cheap_fusion": cheap})
    model = build_model(cfg, n_sign=0).eval()
    assert isinstance(model.norm, torch.nn.Identity)
    assert not model.decoder.pt_delta
    inputs = example_inputs(model)
    seen = []
    h = model.da_head.fuse.register_forward_hook(lambda *args: seen.append(1))
    deploy = SparcDeploy(model)
    pred = dict(zip(deploy.output_names(), deploy(*inputs.values()), strict=True))
    h.remove()
    assert seen == [1]
    assert pred["image_lanes"].shape == (1, 24, 12, 3)
    assert pred["agents"].shape == (1, 120, 14) and pred["elements"].shape == (1, 40, 10)
    assert (pred["elements"][..., 8] == -1).all() and not pred["elements"][..., 9].any()
    assert (pred["image_lanes"].diff(dim=2)[..., 1] > 0).all()
    assert all(torch.isfinite(t).all() for t in pred.values())


def test_image_lane_inverse_and_occluded_gap():
    cfg = TrainCfg.load(CONFIG, {"model.imgsz": [128, 192], "model.pretrained": False})
    net = build_model(cfg, n_sign=0).eval()
    batch = example_inputs(net)
    with torch.no_grad():
        output = net(**batch)
    batch["meta"] = [{"hw": (256, 384), "A": np.diag([.5, .5, 1.]), "K_native": nominal_K((256, 384)),
                      "cam2ego_native": ground_cam2ego(1.4)}]
    output["lane_exist_logits"].fill_(-20.)
    output["lane_exist_logits"][0, 0] = 20.
    rows = output["rows"][0, 0]
    rows[:, 0] = .25
    rows[:, 1] = torch.linspace(.2, .8, len(rows))
    rows[:, 2] = 10
    rows[4:7, 2] = -10
    pred = postprocess(output, batch, min_score=0)[0]
    assert (pred["elements"]["sign"] == -1).all()
    lane, = pred["lanes"]
    assert [len(s) for s in lane["segments"]] == [4, 5]
    assert all(np.all(np.diff(s[:, 1]) < 0) and np.allclose(s[:, 0], 96) for s in lane["segments"])
    assert len(pred["elements"]["proposals"]) == 40


def test_element_diagnostics_count_missed_and_unknown():
    ev = ElementEvaluator()
    boxes = np.array([[0, 0, 12, 12], [1, 0, 13, 12], [20, 10, 26, 20]], float)
    ev.proposals(boxes[:1], boxes)
    ev.update(boxes[:1], [1.], [EL_SIGN], [-1], [4], boxes, [EL_SIGN, EL_SIGN, EL_LIGHT], [-1, -1, 2], [4, 1, -1])
    metrics = ev.results("")
    assert metrics["el_proposal_recall30"] == metrics["el_proposal_recall50"] == 1 / 3
    assert metrics["sign_top1"] == 1 and metrics["sign_end_to_end"] == .5
    assert metrics["light_end_to_end"] == 0 and "light_color_acc" not in metrics
    ev.update([], [], [], [], [], boxes[:1], [EL_SIGN], [-1], [-1])
    assert ev.results("")["n_sign_known"] == 2


def test_lane_f1_two_iou_levels():
    ev = LaneEvaluator()
    from types import SimpleNamespace
    xy = np.array([[60, 5], [60, 125]])
    gt = SimpleNamespace(hw=(128, 640), lanes=[SimpleNamespace(points=xy, order=1, weak=True, direction=-1)])
    ev.update([{"points": xy + [3, 0]}], gt)
    assert ev.results("")["lane_F1"] == 1 and ev.results("")["lane_F1_75"] == 0
    assert ev.results("")["n_lane_predictions"] == 1
    assert 0.50 <= ev.results("")["lane_mean_best_iou"] < 0.75


def test_dotted_ids_and_stale_annotations(tmp_path):
    path = tmp_path / "a.jpg"
    assert cv2.imwrite(str(path), np.zeros((32, 32, 3), np.uint8))
    out = tmp_path / "data"
    writer = Writer(out, "demo", "own")
    for suffix in ["001", "002"]:
        writer.add("train", "frame." + suffix, path, LabelMask(), K=nominal_K((32, 32)),
                   cam2ego=ground_cam2ego(1.4), calib="nominal")
        assert Sample.load(out / f"train/samples/frame.{suffix}.npz").source == "demo"
    with pytest.raises(FileExistsError, match="duplicate"):
        writer.add("train", "frame.001", path, LabelMask())
    ann = tmp_path / "labels.json"
    ann.write_text("[0]")
    source = Found("tt100k", tmp_path, unpacked=True)
    key = cache_key(source, [])
    ann.write_text("[1]")
    assert key != cache_key(source, [])


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_low_precision_references(dtype):
    x = torch.tensor([0., .5, .9999], dtype=dtype, requires_grad=True)
    y = inverse_sigmoid(x)
    y.sum().backward()
    assert y.dtype == torch.float32 and torch.isfinite(y).all() and torch.isfinite(x.grad).all()
