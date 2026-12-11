# AE-KDLight: Attention-Enhanced Knowledge Distillation with CBAM and RoPE for Brain Tumor Classification

PyTorch implementation of **AE-KDLight**, a teacher–student knowledge-distillation framework for 4-class brain-tumour MRI classification (glioma, meningioma, pituitary, no tumour).

* **Teacher**: RegNetY-8GF backbone + Squeeze-and-Excitation after every stage + a parallel RoPE self-attention branch on stage 4 + Efficient Channel Attention, followed by GAP → FC(256)+GELU → BN → Dropout(0.3) → FC.
* **Student (AE-KDLight-CBAM-RoPE)**: a lightweight CNN (~0.37 M parameters) with CBAM, a 1×1 channel-reduction layer, and 2-D RoPE self-attention.
* **Multi-level distillation**: `L_total = α_ce·L_CE + α_kd·L_KD + α_feat·L_feat`, which combines cross-entropy, temperature-scaled KL divergence and feature alignment.

```
                 ┌──────────────── Teacher (frozen) ────────────────┐
  MRI ─► preprocess ─► RegNetY stem ─► [Stage1+SE]─►[Stage2+SE]─►[Stage3+SE]─►[Stage4 ─► SE ∥ RoPE ─► ECA] ─► GAP ─► FC ─► softmax(z_t/T)
                 │                                     │  14×14 map                                   │ 256-d embed
                 │                              L_feat (spatial)                                L_feat (embed)      L_KD
                 │                                     │                                              │               │
                 └─► Student: Conv blocks ─► CBAM ─► 1×1 reduce ─► RoPE attn ─► Conv ─► CBAM ─► GAP ─► FC ─► softmax(z_s/T)
                                                                                    14×14×64        64-d             + L_CE
```

---

## Repository layout

```
AE-KDLight/
├── aekdlight/
│   ├── models/
│   │   ├── attention.py     # SE, ECA, CBAM, 2-D RoPE multi-head self-attention
│   │   ├── teacher.py       # RegNetYTeacher (proposed), MobileNetV2Teacher (baseline)
│   │   ├── student.py       # AEKDLightStudent (Table 4), with CBAM/RoPE toggles
│   │   └── __init__.py      # model registry / build_model()
│   ├── data.py              # ImageFolder loaders, transforms, val split, weighted sampler
│   ├── losses.py            # DistillationLoss (CE + KD + feature alignment)
│   ├── engine.py            # training loop, evaluation, TTA, final test report
│   ├── metrics.py           # accuracy, precision, recall, F1, specificity, AUC
│   ├── visualize.py         # confusion matrix, ROC, PR, t-SNE, training curves
│   ├── gradcam.py           # Grad-CAM
│   └── utils.py             # config, seeding, checkpoints, logging
├── configs/
│   ├── benchmark.yaml       # Kaggle benchmark dataset (70/30 split)
│   └── epic_cscr.yaml       # Epic & CSCR Hospital dataset (official 80/20 split)
├── scripts/
│   ├── prepare_data.py      # build train/test folders from the raw datasets
│   ├── train_teacher.py     # stage 1: train teacher
│   ├── train_student.py     # stage 2: distil into the student
│   ├── evaluate.py          # evaluate any checkpoint on a test folder
│   ├── gradcam.py           # teacher / student Grad-CAM grid
│   ├── benchmark.py         # params, size, FLOPs, latency, speed-up
│   └── ablation.py          # Table 10 ablation (KD → +CBAM → +RoPE → +feature alignment)
├── tests/test_models.py     # shape / gradient / RoPE tests (pytest)
├── requirements.txt
└── LICENSE
```

## Installation

```bash
git clone https://github.com/<your-user>/AE-KDLight.git
cd AE-KDLight
python -m venv .venv && source .venv/bin/activate   # optional
pip install -r requirements.txt                     # install a CUDA build of torch first if you have a GPU
pytest -q tests                                     # sanity check (CPU, ~5 s)
```

## Datasets

| Dataset | Source | Images | Split used |
|---|---|---|---|
| Benchmark Brain Tumor MRI | [Kaggle – masoudnickparvar/brain-tumor-mri-dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) | 5,600 (1,400 / class) | 70 % train / 30 % test, stratified |
| Epic & CSCR Hospital Brain MRI | [Mendeley Data – zwr4ntf94j/4](https://data.mendeley.com/datasets/zwr4ntf94j/4) | 12,064 | official train (9,650) / test (2,414) |

Download them, then build the folder layout:

```bash
# Benchmark: pool Kaggle Training+Testing, sample 1,400 per class, split 70/30
python scripts/prepare_data.py benchmark \
    --src raw/brain-tumor-mri-dataset/Training raw/brain-tumor-mri-dataset/Testing \
    --dst data/benchmark --per-class 1400 --train-ratio 0.7

# Epic & CSCR: keep the provided partition (adjust the folder names to the download)
python scripts/prepare_data.py presplit \
    --train-src raw/epic_cscr/Train --test-src raw/epic_cscr/Test --dst data/epic_cscr
```

The result is `data/<name>/{train,test}/{glioma,meningioma,notumor,pituitary}/`. Class folders are recognised by name (`glioma*`, `mening*`, `pituit*`, `no*`/`normal`). Add `--link` to symlink files instead of copying them.

## Training

Training happens in two stages. The teacher is trained first and then frozen while the student learns from it.

```bash
# 1) Teacher (RegNetY-8GF + SE + RoPE + ECA, ImageNet-pretrained backbone)
python scripts/train_teacher.py --config configs/benchmark.yaml

# 2) Student with multi-level KD from outputs/benchmark/teacher/best.pt
python scripts/train_student.py --config configs/benchmark.yaml
```

Swap in `configs/epic_cscr.yaml` for the clinical dataset. You can change any config value from the command line:

```bash
python scripts/train_student.py --config configs/benchmark.yaml \
    --override kd.temperature=3 kd.alpha_feat=0.2 student.train.epochs=50 data.num_workers=8
```

Each run writes to `outputs/<experiment>/<teacher|student>/`:

| File | Contents |
|---|---|
| `best.pt`, `last.pt` | checkpoints. `best.pt` is selected by validation macro-F1 and stores the architecture, class names and image size |
| `history.csv`, `training_curves.png` | per-epoch losses (total / CE / KD / feat), accuracy, macro-F1, LR |
| `test_metrics.json` | accuracy, macro / weighted F1, precision, recall, specificity, per-class AUC, micro-AUC, confusion matrix |
| `test_confusion.png`, `test_roc.png`, `test_pr.png`, `test_tsne.png` | evaluation figures |
| `test_predictions.npz` | labels, probabilities and embeddings, for custom analysis |

### Default hyper-parameters

| | Teacher | Student |
|---|---|---|
| Optimizer | AdamW, wd 1e-4 | AdamW, lr 1e-3, wd 1e-4 (paper) |
| LR | 3e-4 head / 3e-5 backbone | 1e-3 |
| Epochs / batch | 30 / 32 | 30 / 32 (paper) |
| Scheduler | ReduceLROnPlateau on val macro-F1 (factor 0.5, patience 3) | same |
| Regularisation | label smoothing 0.1, dropout 0.3, class-balanced sampling | label smoothing 0.1, dropout 0.1–0.5, class-balanced sampling |
| Augmentation | random resized crop, h-flip, ±15° rotation, light brightness/contrast | same |
| Inference | TTA (image + horizontal flip) | same |
| KD | — | T = 4, α_ce = 0.5, α_kd = 0.5, α_feat = 0.1, feature mode `both` |

## Evaluation, Grad-CAM and efficiency

```bash
# evaluate any checkpoint
python scripts/evaluate.py --checkpoint outputs/benchmark/student/best.pt \
    --test-dir data/benchmark/test --out outputs/benchmark/eval_student

# Grad-CAM grid: image | teacher | student
python scripts/gradcam.py --test-dir data/benchmark/test \
    --teacher outputs/benchmark/teacher/best.pt --student outputs/benchmark/student/best.pt \
    --per-class 2 --out outputs/benchmark/gradcam.png

# parameters, size, FLOPs, latency and speed-up (use --device cpu for edge-style numbers)
python scripts/benchmark.py --teacher outputs/benchmark/teacher/best.pt \
    --student outputs/benchmark/student/best.pt --out outputs/benchmark/efficiency.json
```

## Ablation study (Table 10)

```bash
# optional: the paper's ablation distils from a MobileNet teacher
python scripts/train_teacher.py --config configs/benchmark.yaml \
    --override teacher.arch=mobilenet_v2 output_dir=outputs/benchmark_mbv2

python scripts/ablation.py --config configs/benchmark.yaml \
    --teacher-ckpt outputs/benchmark_mbv2/teacher/best.pt
```

| Variant | Student | Loss |
|---|---|---|
| `baseline` | simple CNN (no CBAM / RoPE) | CE |
| `plus_kd` | simple CNN | CE + KD |
| `plus_cbam` | + CBAM | CE + KD |
| `plus_rope` | + CBAM + RoPE | CE + KD |
| `full` | + CBAM + RoPE | CE + KD + feature alignment |

Results are collected in `outputs/benchmark/ablation/ablation_results.csv`.

## Implementation notes

The paper does not specify every detail. These are the choices made here; all of them can be changed in the config files or in the code.

* **RoPE attention** uses axial 2-D rotary encoding: half of each head encodes the row and half encodes the column. It is applied to Q and K of a pre-norm multi-head self-attention block with a learnable residual scale. In the teacher, it runs at 512 internal width on the 7×7×2016 stage-4 map, in parallel with the SE branch, and the two branches are summed before ECA (as in Fig. 2).
* **Feature alignment** (`L_feat = ||F_t − F_s||²`). The student and teacher widths differ, so small 1×1-conv / linear projectors map student features to the teacher's width. Both sides are L2-normalised. Two levels are aligned: the student 14×14×64 map against the teacher stage-3 14×14×896 map, and the student 64-d GAP vector against the teacher 256-d embedding. The projectors are used only for training and are not part of the deployed student.
* **KD loss** is `KL(softmax(z_t/T) ‖ softmax(z_s/T))·T²`, following Hinton et al. The paper does not report T or the α weights, so the defaults above are reasonable starting points rather than the authors' values.
* **Validation split.** The paper only describes train and test splits. Here, 10 % of the training set (stratified) is held out for checkpoint selection and the LR scheduler, so the test set is never used during training. Set `data.val_fraction=0` to use the test set as validation, but note that this leaks test information.
* **Preprocessing.** The paper's figure lists skull stripping. The code instead uses an intensity-threshold crop (`CropBrain`) that removes the black background. This is not true skull stripping. Disable it with `data.crop_brain=false`.
* **Parameter counts.** The student has about 0.37 M parameters. RegNetY-8GF with the added attention modules has about 42.7 M. The paper reports an 8.0 M → 0.5 M reduction, which does not match a RegNetY-8GF backbone. If you want a teacher closer to 8 M parameters, set `teacher.model.backbone=regnet_y_1_6gf`; `regnet_y_3_2gf` is also available.

## Citation

```bibtex
@article{noreen2026aekdlight,
  title   = {AE-KDLight: Attention-enhanced knowledge with CBAM and RoPE for brain tumor classification},
  author  = {Noreen, Muniba and Adnan, Syed Muhammad and Ahmad, Wakeel and Ghaffar, Abid and Kiani, Vinza},
  journal = {PLOS ONE (under review)},
  year    = {2026}
}
```

## License

MIT. See `LICENSE`. The datasets are subject to their own licences on Kaggle and Mendeley Data.

> This code is for research use only and is not a medical device.
