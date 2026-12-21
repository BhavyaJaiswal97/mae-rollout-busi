## Run on Your PC (Quickstart)

Requires Python 3.10+. Works on Windows, macOS, and Linux (CPU or NVIDIA GPU).

- **macOS / Linux / WSL2:** `git clone https://github.com/BhavyaJaiswal97/mae-xai.git && cd mae-xai && python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt && streamlit run app/dashboard.py`
- **Windows (PowerShell):** `git clone https://github.com/BhavyaJaiswal97/mae-xai.git; cd mae-xai; python -m venv .venv; .venv\Scripts\Activate.ps1; pip install -r requirements.txt; streamlit run app/dashboard.py`

Open `http://localhost:8501`. Upload any ultrasound image immediately, or run `python run_data_prep.py` to download BUSI and unlock the full dataset browser. Prefix commands with `HF_HUB_DISABLE_XET=1` if Hugging Face downloads stall.

---

# MAE-Rollout-BUSI: Robustness and Faithfulness of Vision Transformer Explanations in Breast Ultrasound

A reproducible Explainable AI (XAI) course project evaluating whether self-supervised Masked Autoencoder (MAE) pretraining improves the stability, faithfulness, and lesion alignment of Attention Rollout explanations compared with supervised ImageNet pretraining under progressive occlusion on breast ultrasound images.

> **Scope and Disclaimer:** All heatmaps, metrics, and visualizations produced by this repository are investigative tools for studying post-hoc model explanations. Nothing in this project supports clinical diagnostic claims or medical decision-making.

## Research Question

Does Masked Autoencoder (MAE) pretraining make Vision Transformer (ViT-B/16) Attention Rollout explanations more **stable**, **faithful**, and **aligned with ground-truth lesions** than supervised ImageNet pretraining when breast ultrasound images are progressively occluded?

## Models (Identical ViT-B/16 Architecture and Split)

| Identifier | Checkpoint | Pooling / Head | Normalization Stats | Fine-Tuning LR |
| :--- | :--- | :--- | :--- | :--- |
| Model A (Supervised) | `timm` `vit_base_patch16_224` (`augreg2_in21k_ft_in1k`) | CLS token (default) | `(0.5, 0.5, 0.5)` | Flat LR (val-tuned) |
| Model B (MAE) | HF `facebook/vit-mae-base` | CLS + `LayerNorm` + `Linear(768, 3)` | ImageNet mean/std | LLRD `0.65` (val-tuned) |

Key implementation controls:
- `mask_ratio=0.0` enforced on `backbone.config` and `backbone.embeddings.config`, verified at runtime (`197` tokens = CLS + `196` patches).
- Eager attention extraction: Model A disables `fused_attn` and hooks pre-dropout softmax probabilities; Model B loads with `attn_implementation="eager"` and `output_attentions=True`. Verified shape `(B, 12, 197, 197)` and row sums within `1e-3` of `1.0`.
- LLRD compatibility for `transformers 5.x`: regex `(?:encoder\.layers?|layers)\.(\d+)\.` verified to yield all `28` parameter groups.
- Identical recipe: `AdamW` (weight decay `0.05`, excluded on bias/norm/positional params), linear warmup + cosine schedule, label smoothing `0.1`, mixed precision on CUDA, anatomy-safe ultrasound augmentations (grayscale replicated to 3 channels, horizontal flips, mild affine, mild brightness/contrast; no vertical flips or hue/saturation jitter).

## Explanation Methods and Contributions

- **E1 (Model A + Standard Attention Rollout):** Head-averaged attention per layer, `A_hat = 0.5 * A + 0.5 * I` (row-normalized), multiplied across layers `L..1`, CLS-to-patch row reshaped to `14x14` (Abnar and Zuidema, 2020).
- **E2 (Model B + Standard Attention Rollout):** Same rollout applied to the MAE-pretrained encoder.
- **E3 (Model B + OC-WAR, Proposed Method):** Generate `K` mildly occluded variants (`10-30%` random patch masking; `K=5` val, `K=10` final test). Compute normalized rollout per variant. Per patch `i`, compute mean `R_bar_i` and variance `V_i` strictly over variants where patch `i` is visible (mask-aware). Final score `S_i = R_bar_i * exp(-lambda * V_i)` normalized to `[0, 1]`. Ablations: plain mean (`lambda=0.0`) and `lambda in {0.1, 0.5, 1.0}` chosen on validation only. Standard rollout is class-agnostic; OC-WAR promotes consistency, not causal faithfulness.
- **C2 (Fill-Sensitive Faithfulness with Shared MAE Inpainting):** Deletion and insertion curves (vs. random-order baseline) using mean/zero fill, Gaussian blur, and a frozen `facebook/vit-mae-base` `ViTMAEForPreTraining` decoder inpainter. Model A tensors convert between `(0.5, 0.5, 0.5)` and ImageNet stats so both models receive physically identical inpainting. Rankings are compared across all three fills, with information-leakage risk noted explicitly.
- **C3 (Explanation Instability as Error Detector):** Per-image instability = mean OC-WAR variance `V_i` over the top-20% patches ranked by pre-penalty `R_bar_i`. Evaluates AUROC for detecting misclassified test images vs. `1 - max_softmax`, predictive entropy, and a leak-free val-standardized combination with bootstrap 95% CIs.

## Dataset Audit: BUSI (Al-Dhabyani et al., 2020)

| Property | Count |
| :--- | ---: |
| Total images | 780 |
| Classes: benign / malignant / normal | 437 / 210 / 133 |
| Multi-mask images merged by union | 17 (16 with 2 masks, 1 with 3) |
| Lesion images with non-empty masks (localization-eligible) | 647 |
| Normal images with empty masks (excluded from localization only) | 133 |
| Unique duplicate clusters (`sha256` + 64-bit `pHash`, Hamming <= 6) | 606 |
| Duplicate clusters with conflicting class labels | 8 groups (18 images) |

Stratified group split (`StratifiedGroupKFold(n_splits=20)`, seed `42`, zero duplicate leakage across splits):

| Split | Benign | Malignant | Normal | Total | Localization-Eligible |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Train | 302 | 148 | 94 | 544 | 450 |
| Val | 67 | 36 | 17 | 120 | 103 |
| Test | 68 | 26 | 22 | 116 | 94 |

Lesion masks are reserved strictly for evaluation (`BUSIDataset` raises `ValueError` if masks are requested on `train`).

## Evaluation Protocol

- **Classification:** Accuracy, macro P/R/F1, confusion matrix, OvR macro ROC-AUC with bootstrap 95% CIs.
- **Stability (20/40/60/70% occlusion):** Spearman correlation, top-20% overlap (recall, Jaccard), prediction match rate, confidence delta.
- **Localization (lesion images only, n=94 test):** IoU/Dice at fixed top-k budgets (`10/20/30%`), threshold sweep (`0.1-0.9`), Pointing Game.
- **Faithfulness (C2):** Deletion AUC (lower better) and insertion AUC (higher better) vs. random baseline across mean, blur, and MAE inpainting.
- **Statistics:** Bootstrap 95% CIs (`2000` resamples) and paired two-sided Wilcoxon signed-rank tests.

## Results Status

All final test metrics are **TBD** pending full 25-epoch fine-tuning and evaluation on Google Colab T4. Smoke-test outputs (`outputs/results_smoke/`) are gitignored.

| Metric | E1 (Model A) | E2 (Model B) | Mean (lambda=0) | E3 (OC-WAR) |
| :--- | ---: | ---: | ---: | ---: |
| Classification Macro F1 [95% CI] | TBD | TBD | N/A | N/A |
| Stability Spearman @40% [95% CI] | TBD | TBD | TBD | TBD |
| Localization Dice @Top-20% (n=94) | TBD | TBD | TBD | TBD |
| Deletion AUC (mean / blur / MAE) | TBD | TBD | TBD | TBD |
| Insertion AUC (mean / blur / MAE) | TBD | TBD | TBD | TBD |
| C3 Error-Detection AUROC | N/A | N/A | N/A | TBD |

## Repository Structure

- `app/dashboard.py` — Interactive Streamlit app (Workbench, custom image/mask upload, signed `E3 - E2` diff map, live occlusion sweep, BUSI Data Audit, Benchmark Results).
- `app/theme.py` — Editorial red-and-white clinical stylesheet.
- `src/utils.py`, `src/data_prep.py`, `src/dataset.py` — Config, BUSI audit/dedupe/split, DataLoaders.
- `src/models.py`, `src/rollout.py`, `src/ocwar.py` — ViT-B/16 wrappers, Attention Rollout, mask-aware OC-WAR.
- `src/metrics.py`, `src/mae_inpainter.py`, `src/error_detector.py`, `src/plotting.py` — Metrics, stats, C2 MAE inpainter, C3 error detector, figures.
- `run_data_prep.py`, `run_finetune.py`, `run_experiments.py` — CLI entrypoints.

## Setup and Usage

1. Install: `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`
2. Data prep: `python run_data_prep.py`
3. Smoke verification: `python -u run_finetune.py --model both --smoke-test`, `python -u run_rollout_check.py`, `python -u run_ocwar_check.py`, `python -u run_metrics_check.py`, `python -u run_c2_check.py`, `python -u run_experiments.py --smoke-test`
4. Interactive app: `streamlit run app/dashboard.py`
5. Full GPU runs (Colab T4): tune LR with `run_finetune.py --tune-lr --epochs 25 --batch-size 16` (`--layer-decay 0.65` for Model B; `--resume` supported), copy best val checkpoints to `outputs/checkpoints/model_{a,b}/best.pt`, then run `run_experiments.py --k-val 5 --k-test 10 --n-faith-steps 14 --n-boot 2000`.
6. Prefix Hugging Face downloads with `HF_HUB_DISABLE_XET=1` if Xet downloads stall.

## Limitations

1. BUSI has no patient IDs; duplicate clustering prevents near-duplicate leakage but not distinct views from the same patient.
2. Eight duplicate clusters (18 images) carry conflicting labels (`--exclude-conflicts` enables sensitivity runs).
3. Test set size is small (116 images, 94 lesion images), producing wide bootstrap CIs especially for C3.
4. Standard Attention Rollout is class-agnostic.
5. C2 MAE inpainting can partially reconstruct masked lesion evidence from surrounding tissue, softening deletion drops.

## References

- He, K., Chen, X., Xie, S., Li, Y., Dollar, P., and Girshick, R. (2022). *Masked Autoencoders Are Scalable Vision Learners*. CVPR.
- Abnar, S., and Zuidema, W. (2020). *Quantifying Attention Flow in Transformers*. ACL.
- Hu et al. (2024). *Faithful ViT*. ICML. (Verify exact title and author list before final submission.)
- Al-Dhabyani, W., Gomaa, M., Khaled, H., and Fahmy, A. (2020). *Dataset of breast ultrasound images*. Data in Brief, 28, 104863.

## Data Notice

Raw BUSI images are not redistributed here. Download from the original source and cite Al-Dhabyani et al. (2020).
