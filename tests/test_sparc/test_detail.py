"""Decoder controls and the sparse detail branch, with no backbone downloads."""

import pytest
import torch

from sparc.nn.decoder import DecoderCfg, TypedQueryDecoder


def _decoder(**options):
    return TypedQueryDecoder(DecoderCfg(d=32, layers=2, heads=4, ffn=64, n_agents=12, n_elements=8,
                                        n_lanes=4, n_sign=3, **options))


def _inputs(height=96, width=160):
    feats = [torch.randn(2, 32, height // s, width // s) for s in (8, 16, 32)]
    return feats, torch.randn(2, 32, height // 4, width // 4)


@pytest.mark.parametrize("hw", [(96, 160), (128, 192)])
def test_local_elements_exclusive_tiles_and_typed_priors(hw):
    torch.manual_seed(42)
    net = _decoder(local_elements=5, element_priors=True)
    feats, detail = _inputs(*hw)
    out = net(feats, detail=detail)
    assert "rows" not in out
    assert out["center_logits"].shape == (2, 2, *detail.shape[2:])
    torch.testing.assert_close(net.local.score.bias.sigmoid(), torch.full((2,), 0.01))
    assert [v.shape[1] for v in out["topk"]] == [12, 3]
    assert out["enc_box"].shape == (2, 15, 4)
    assert out["enc_logits"].shape == (2, 15, 10)
    assert out["aux"][0]["el_boxes"].shape == (2, 8, 4)
    scale = torch.tensor([hw[1], hw[0]])
    boxes = out["el_boxes"]
    global_wh = boxes[:, :3, 2:] * scale
    torch.testing.assert_close(global_wh[..., 0], global_wh[..., 1])
    assert set(global_wh.round().flatten().tolist()) <= {12, 24, 48}
    local_wh = boxes[:, 3:, 2:] * scale
    torch.testing.assert_close(local_wh, torch.full_like(local_wh, 8.0))
    idx = out["local_indices"]
    h, w = detail.shape[-2:]
    xy = torch.stack([idx % w, idx // w], -1)
    torch.testing.assert_close(boxes[:, 3:, :2] * scale, (xy + 0.5) * 4)
    tiles = (idx // w // 2) * (w // 2) + (idx % w // 2)
    assert all(len(v.unique()) == 5 for v in tiles)
    # A slow independent max pool checks both the winning tile and the winning cell.
    scores = out["center_logits"].amax(1)
    want = torch.nn.functional.max_pool2d(scores, 2).flatten(1).topk(5).values
    torch.testing.assert_close(scores.flatten(1).gather(1, idx), want)


@pytest.mark.parametrize("amp", [False, True])
def test_shared_detail_gradients_and_geometry(amp):
    torch.manual_seed(43)
    net = _decoder(local_elements=5, image_lanes=True, element_priors=True, shared_values=True,
                   merged_attention=True, fixed_lane_refs=True)
    feats, detail = _inputs()
    detail.requires_grad_()
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
        out = net(feats, detail=detail)
        rows = out["rows"]
        assert rows.shape == (2, 4, 12, 3)
        assert (rows[..., 1].diff() > 0).all()
        assert ((rows[..., :2] >= 0) & (rows[..., :2] <= 1)).all()
        assert out["boxes"].dtype == out["el_boxes"].dtype == torch.float32
        assert not net.pt_delta and isinstance(net.layers[1].ca.value, torch.nn.Identity)
        tasks = rows.square().mean() + out["el_attr_logits"].float().square().mean()
        tasks = tasks + out["aux"][0]["el_boxes"].sum()
        # Hard selection carries no ranking gradient without the center objective.
        assert torch.autograd.grad(tasks, net.local.score.weight, retain_graph=True, allow_unused=True)[0] is None
        loss = tasks + out["center_logits"].float().square().mean()
    loss.backward()
    for name, param in net.named_parameters():
        if name.startswith(("local.", "lane_ref.", "layers.0.ca.value.")):
            assert param.grad is not None and torch.isfinite(param.grad).all() and param.grad.abs().sum() > 0, name
    assert detail.grad is not None and torch.isfinite(detail.grad).all()
    raw = net.eval()(feats, detail=detail)
    assert "rows" in raw and not {"aux", "center_logits", "local_indices", "enc_logits"} & raw.keys()


def test_image_only_and_gather_fallback():
    torch.manual_seed(44)
    feats, detail = _inputs()
    ref = _decoder(image_lanes=True).eval()
    alt = _decoder(image_lanes=True, attn_mode="gather", merged_attention=True).eval()
    alt.load_state_dict(ref.state_dict())
    # Force sampling over the left edge to exercise border padding.
    with torch.no_grad():
        for net in (ref, alt):
            net.local.coarse.bias.fill_(-12.)
        expected = ref(feats, detail=detail)
        actual = alt(feats, detail=detail)
    assert not hasattr(alt.local, "score")
    for key in expected:
        torch.testing.assert_close(actual[key], expected[key], atol=3e-5, rtol=3e-5)


def test_invalid_local_config():
    with pytest.raises(ValueError, match="local_elements"):
        _decoder(local_elements=8)
    feats, detail = _inputs()
    for bad in (None, detail[..., ::2]):
        with pytest.raises(ValueError, match="stride-4"):
            _decoder(image_lanes=True)(feats, detail=bad)


def test_tile_roundoff_does_not_move_a_box_by_four_pixels():
    local = _decoder(local_elements=1).local
    detail = torch.zeros(1, 32, 4, 4)
    with torch.no_grad():
        local.score.weight.zero_()
        local.score.bias.fill_(-4.5)
        local.score.weight[:, 0] = 1
        detail[:, 0, 0, 0] = 0.25
        detail[:, 0, 1, 0] = 0.25 + 5e-7
        with torch.autocast("cpu", dtype=torch.bfloat16):
            _, _, logits, idx = local.select(detail)
        assert logits.dtype == torch.float32 and idx.item() == 0
        assert logits[0, 0, 0, 0] < logits[0, 0, 1, 0]
        detail[:, 0, 1, 0] += 1e-4
        assert local.select(detail)[3].item() == 4


def test_lane_fan_initializes_distinct_slots_without_restricting_residuals():
    torch.manual_seed(47)
    local = _decoder(image_lanes=True, lane_fan=True).local
    _, rows = local(torch.zeros(1, 32, 24, 40), torch.zeros(1, 8, 32),
                    torch.full((1, 8, 4), 0.5), torch.zeros(1, 4, 32))
    x, y, visibility = rows[0].unbind(-1)
    assert (x[:, -1].diff() > 0).all()
    assert x[:, 0].std() < x[:, -1].std()
    torch.testing.assert_close(x.diff(n=2), torch.zeros_like(x[:, 2:]), atol=1e-6, rtol=0)
    assert torch.all(y.diff() > 0) and torch.all(visibility > 0)
    rows.sum().backward()
    assert local.coarse.bias.grad.abs().min() > 0
    with pytest.raises(ValueError, match="requires image_lanes"):
        _decoder(lane_fan=True)
