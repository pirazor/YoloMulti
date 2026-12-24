"""Targeted Stage A checks. No downloads, external datasets or GPU required."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from sparc.data.synthetic import make_dataset
from sparc.engine.config import DataCfg, ModelCfg, SourceCfg, TrainCfg
from sparc.engine.trainer import Trainer, _cap_distillation, fitness_of
from sparc.nn.backbone import YoloBackbone


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    root = tmp_path_factory.mktemp("guardrails")
    make_dataset(root, n_train=2, n_val=2, seed=8, hw=(192, 320), partial=False)
    return SourceCfg(str(root))


def _config(**kwargs):
    model = ModelCfg(backbone="yolo26s", pretrained=False, imgsz=[96, 160], width=32, decoder_layers=1,
                     n_agents=8, n_elements=6, n_lanes=4)
    return TrainCfg(model=model, epochs=1, batch=2, workers=0, **kwargs)


def test_invalid_runs_fail_before_metadata(source, tmp_path):
    data = DataCfg([source], [source])
    with pytest.raises(ValueError, match="zero training batches"):
        Trainer(_config(epoch_size=1), data, tmp_path, "cpu")
    with pytest.raises(ValueError, match="no validation sources"):
        Trainer(_config(), DataCfg([source], []), tmp_path, "cpu")
    with pytest.raises(ValueError, match="also used for training"):
        Trainer(_config(), DataCfg([source], [SourceCfg(source.root, split="train")]), tmp_path, "cpu")
    with pytest.raises(ValueError, match="source weights"):
        Trainer(_config(), DataCfg([SourceCfg(source.root, weight=float("nan"))], [source]), tmp_path, "cpu")
    assert not (tmp_path / "run.yaml").exists()


def test_fitness_is_source_specific_and_complete():
    metrics = {"A/lane_F1": .6, "B/lane_F1": .9}
    assert fitness_of(metrics, {"A/lane_F1": 1, "missing": 0}, strict=True) == pytest.approx(.6)
    with pytest.raises(ValueError, match="da_mIoU"):
        fitness_of(metrics, {"A/lane_F1": 1, "B/da_mIoU": 1}, strict=True)
    with pytest.raises(ValueError, match="nonfinite"):
        fitness_of({"A/lane_F1": float("nan")}, {"lane_F1": 1}, strict=True)


def test_trunk_transfer_preserves_bn_and_learning_rates(monkeypatch):
    from ultralytics.nn import tasks

    # Mimic the 80-class checkpoint while avoiding a download. Detect head shapes differ.
    src = tasks.DetectionModel("yolo26s.yaml", nc=80, verbose=False).eval()
    src.model[0].bn.running_mean.fill_(.2)
    monkeypatch.setattr(tasks, "load_checkpoint", lambda _: (src, None))
    yolo = YoloBackbone({"cfg": "yolo26s.yaml"}, pretrained=True)
    assert yolo.layers.training and yolo.layers[0].bn.training
    trunk = nn.ModuleList(list(src.model)[:11])
    torch.testing.assert_close(yolo.layers.state_dict(), trunk.state_dict(), atol=0, rtol=0)
    model = nn.Module()
    model.backbone = yolo
    cfg = _config()
    cfg.model.pretrained = True
    opt = Trainer._optimizer(SimpleNamespace(cfg=cfg, model=model, distill=None))
    rates = {id(p): group["lr"] for group in opt.param_groups for p in group["params"]}
    assert all(rates[id(p)] == cfg.lr for p in yolo.p2.parameters())
    assert all(rates[id(p)] == cfg.lr * cfg.backbone_lr_mult for p in yolo.layers.parameters())


def test_gradient_cap_limits_kd_without_changing_supervised_derivative():
    x = torch.randn(8, requires_grad=True)
    supervised = x.sum()
    kd, factor = _cap_distillation(supervised, 10 * x.sum(), x, .25)
    assert factor.item() == pytest.approx(.025) and not factor.requires_grad
    (supervised + kd).backward()
    torch.testing.assert_close(x.grad, torch.full_like(x, 1.25))


def test_train_only_step_and_atomic_failure(monkeypatch, source, tmp_path):
    tr = Trainer(_config(train_only=True), DataCfg([source], []), tmp_path, "cpu")
    paths = []
    with monkeypatch.context() as patch:
        patch.setattr(tr, "save", paths.append)
        row = tr.fit()
    assert "fitness" not in row and tr.step == tr.ema.updates == tr.scheduler.last_epoch == 1
    assert row["train/draws_synthetic"] == 2 and row["train/updates"] == 1
    assert [p.name for p in paths] == ["last.pt"]
    previous = paths[0]
    previous.write_bytes(b"previous")

    def fail_save(_, path):
        path.write_bytes(b"incomplete")
        raise OSError("simulated disk full")

    monkeypatch.setattr(torch, "save", fail_save)
    with pytest.raises(OSError, match="disk full"):
        tr.save(previous)
    assert previous.read_bytes() == b"previous"
    assert list(previous.parent.iterdir()) == [previous]


def test_zero_updates_and_resume_mismatch_are_rejected(monkeypatch, source, tmp_path):
    cfg = _config(train_only=True)
    data = DataCfg([source], [])
    tr = Trainer(cfg, data, tmp_path, "cpu")
    monkeypatch.setattr(tr, "_train_step", lambda batch: None)
    with pytest.raises(RuntimeError, match="zero optimizer updates"):
        tr.fit()
    assert tr.step == tr.ema.updates == tr.scheduler.last_epoch == 0
    assert not (tmp_path / "weights" / "last.pt").exists()
    torch.save({"vocab": tr.vocab.names, "aliases": {"a": "b"}}, tmp_path / "wrong.pt")
    (tmp_path / "run.yaml").write_text("previous run")
    with pytest.raises(ValueError, match="aliases"):
        Trainer(cfg, data, tmp_path, "cpu", resume=tmp_path / "wrong.pt")
    assert (tmp_path / "run.yaml").read_text() == "previous run"


class _TinyStudent(nn.Module):
    """Exercise the real trainer control flow with a one-parameter checkpoint."""
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.zeros(()))

    def forward(self, image, K, cam2ego):
        return {"scale": self.scale, "draw": image.mean() + torch.rand(())}


def _tiny_loss(out, batch):
    loss = (out["scale"] - out["draw"]).square()
    return loss, {"total": float(loss.detach())}


def test_resume_reproduces_next_step_and_carries_exposure(monkeypatch, source, tmp_path):
    from sparc.engine import trainer

    monkeypatch.setattr(trainer, "build_model", lambda *a, **kw: _TinyStudent())
    cfg = _config(train_only=True)
    cfg.epochs = 2
    data = DataCfg([source], [])
    live = Trainer(cfg, data, tmp_path / "a", device="cpu")
    live.criterion = _tiny_loss
    live.train_epoch()
    live.epoch = 1
    interrupted = tmp_path / "interrupt.pt"
    live.save(interrupted)
    restored = Trainer(cfg, data, tmp_path / "b", device="cpu", resume=interrupted)
    restored.criterion = _tiny_loss
    expected = live.fit()
    resumed = restored.fit()
    assert expected["train/total"] == resumed["train/total"]
    assert resumed["train/labeled_da"] > 0
    assert resumed["train/labeled_agents"] > 0
    torch.testing.assert_close(live.model.scale, restored.model.scale, atol=0, rtol=0)
    torch.testing.assert_close(live.ema.ema.scale, restored.ema.ema.scale, atol=0, rtol=0)
    assert live.supervision_counts == restored.supervision_counts
    model, _, _ = trainer.load_for_eval(tmp_path / "b" / "weights" / "last.pt")
    assert model.supervision_counts == live.supervision_counts
    cfg.model.hfov += 1
    with pytest.raises(ValueError, match="configuration differs"):
        Trainer(cfg, data, tmp_path / "b", device="cpu", resume=interrupted)


def test_scaler_overflow_and_empty_gradients_skip_ema_and_schedule(monkeypatch, source, tmp_path):
    from sparc.engine import trainer

    monkeypatch.setattr(trainer, "build_model", lambda *a, **kw: _TinyStudent())
    tr = Trainer(_config(train_only=True), DataCfg([source], []), tmp_path, "cpu")
    batch = next(iter(tr.train_loader))
    tr.scaler = torch.amp.GradScaler("cpu", init_scale=2.0)
    # Finite forward at scale=0. Multiplying the derivative by 2 overflows float32.
    tr.criterion = lambda out, _: (out["scale"] * 3e38, {"total": 0.0})
    assert tr._train_step(batch) is None
    assert tr.scaler.get_scale() == 1.0
    tr.criterion = lambda out, _: (out["scale"] * 0, {"total": 0.0})
    assert tr._train_step(batch) is None
    assert tr.step == tr.ema.updates == tr.scheduler.last_epoch == 0
    tr.criterion = _tiny_loss
    assert tr._train_step(batch)["grad_norm"] > 0
    assert tr.step == tr.ema.updates == tr.scheduler.last_epoch == 1
