# SPARC Stage A detail model

[Stage A](stage_a.md) describes the data layout. The new [configuration](../../sparc/cfg/stage_a_detail.yaml) opts into a compact decoder and an extra lane output. The original configuration remains available for comparisons.

## Model

One YOLO26s trunk feeds stride-8, 16 and 32 features to a 192-channel encoder. The decoder spends 120 queries on agents, 40 on lights and signs, and 24 on lanes. Three layers share the projected memory values. Offsets and attention weights stay independent. Merging the spatial samples saves sampler calls. The dense road path fuses stride-4 and stride-8 features once and supplies its 32-channel features to both new heads.

* **Elements** use 16 encoder proposals with square 12, 24 or 48 pixel priors and 24 local proposals initialized at 8 pixels. Each 8×8 tile contributes at most one local candidate from four cells. A masked focal objective trains the center scores since hard selection has no ranking gradient. A 3×3 feature read around each refined element box conditions final attribute and sign predictions. No full-resolution attention memory is added.
* **Image lanes** use a predicted visible interval, 12 knots and three feature samples per knot. The x targets are interpolated at predicted rows. Unlabelled gaps are excluded and separated when rendering. The optional `model.lane_fan` starts the queries as lines diverging towards the bottom of the image. It assumes a forward-facing camera. Each knot can move independently.
* **Metric lanes** retain the existing 20 forward anchors. The same lane assignment supervises both heads and the auxiliary layers. Nominal-camera offsets receive less weight. The image curves are the primary 2D output when enabled. A physical 3D evaluation requires calibrated labels.
* **Vocabulary** uses a global fine-sign objective in this recipe. Merge synonyms with an explicit aliases table or keep sources separate for the initial experiment. Freeze names using training data only, pass the resulting JSON via `signs` in the manifest and keep it with the checkpoint. Horizontal flips default to off because opaque sign IDs may change meaning under reflection.

## Run

Install PyTorch for the device, then run `python -m pip install -r requirements_train.txt`. The pretrained option requires the matching Ultralytics YOLO26s weights. Place `yolo26s.pt` in the working directory for offline use. With a fresh checkout, generate the uploadable Colab notebook with

```bash
python colab/build_train_sparc.py /tmp/SPARC_Colab.ipynb --embed-source
```

The portable notebook includes the Python source, configs and license. The default smoke preset uses synthetic frames and local storage. The quick and full presets require BDD100K and CULane and write checkpoints to Drive. Check the source licenses and available space first. Set a separate run name for each variant. The repository notebook without embedded source needs the matching checkout.

A CPU smoke test can run without downloading weights. Use a fresh output directory for these commands.

```bash
mkdir -p runs/detail-check
python -m sparc synth -- --dst runs/detail-check/syn --n-train 8 --n-val 4 --no-partial --seed 11 --hw 384 640
python - <<'PY'
from pathlib import Path
import yaml
d = Path("runs/detail-check")
cfg = yaml.safe_load(Path("sparc/cfg/stage_a_detail.yaml").read_text())
cfg.update(batch=2, epochs=2, epoch_size=4, workers=0, amp="none", warmup_iters=1)
cfg["model"]["pretrained"] = False
cfg["fitness"] = {"synthetic/agents_mAP50-95": .35, "synthetic/elements_mAP50-95": .25,
                  "synthetic/da_mIoU": .2, "synthetic/lane_F1": .2}
(d / "cfg.yaml").write_text(yaml.safe_dump(cfg))
(d / "data.yaml").write_text(yaml.safe_dump({"train": [str((d / "syn").resolve())], "val": [str((d / "syn").resolve())]}))
PY
d=runs/detail-check
python -m sparc train --cfg "$d/cfg.yaml" --data "$d/data.yaml" --out "$d/run" --device cpu
python -m sparc val --weights "$d/run/weights/last.pt" --data "$d/data.yaml" --out "$d/val" --device cpu
python -m sparc export --weights "$d/run/weights/last.pt" --image "$d/syn/val/images/val_00000.jpg" --out "$d/sparc.onnx"
```

For a prepared real dataset, use the [preparation instructions](stage_a.md#pipeline) and run

```bash
python -m sparc train --cfg sparc/cfg/stage_a_detail.yaml --data /data/sparc/data_train.yaml --out runs/sparc/detail
python -m sparc val --weights runs/sparc/detail/weights/best.pt --data /data/sparc/data_val_full.yaml --out runs/sparc/detail/val
```

For an interrupted run, add `--resume runs/sparc/detail/weights/last.pt` to the original training command. The epoch target must exceed completed epochs. Keep the model, optimizer, source splits, vocabulary, aliases, sampler settings and world size consistent. Legacy checkpoints can be evaluated with their original normalization. Resume requires the saved schema and data identity. Runs without validation require `--train-only` and write only the latest checkpoint. Keep the official TT100K test split out of model selection.

## Evaluate the tradeoffs

| Question | Switches or measurements |
|---|---|
| Do smaller priors help before adding local features? | Start with `model.local_elements: 0`, toggle `element_priors`, then try 24 local slots. Compare `el_proposal_recall30`, `el_proposal_recall50`, `el_recall50` and element AP. |
| Are the extra boxes readable? | Check `n_sign_known`, `n_sign_matched`, `sign_top1` and `sign_end_to_end`. The last metric includes missed known signs. Light metrics follow the same convention. |
| Are lanes missing or misaligned? | Compare `n_lane_predictions`, `lane_mean_best_iou`, `lane_F1` and `lane_F1_75`. Mean best overlap allows reuse of predictions and is diagnostic only. Use the official CULane scorer for external results. |
| Is the shared map hurting segmentation? | Track direct and alternative IoUs separately. Compare the original fusion against `--cheap-fusion`. Check agent AP and the road-only control too. |
| Does the model meet the device budget? | Compare `shared_values` and `merged_attention` separately. Measure on the target GPU at batch one with identical precision, input, warmup and postprocessing. |

## Deployment

The ONNX sidecar records the model settings, vocabulary, camera, named outputs, frame supervision counts, unverified fields and parity measurements. Missing attribute IDs use -1 with probability 0. The optional eighth output `image_lanes[B,24,12,3]` contains normalized x, y and visibility probability. Combine it with existence in `lane_meta`, multiply by the virtual width and height, then invert the input warp. Keep gaps between visible segments. Existing metric outputs retain their shapes.

A positive exposure count only records that the trainer saw labels. Validate each output separately, particularly tracking embeddings, 3D attributes and metric lanes. The ONNX operator audit still requires a device test for GridSample. The [device procedure](phase0.md) covers the runtime checks.
