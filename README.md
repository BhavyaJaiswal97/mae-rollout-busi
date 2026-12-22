## Run on Your PC (Quickstart)

Requires Python 3.10+ (and Git, or download the ZIP from GitHub). Works on Windows, macOS, and Linux (CPU or NVIDIA GPU).

- **macOS / Linux / WSL2:** `git clone https://github.com/BhavyaJaiswal97/mae-rollout-busi.git && cd mae-rollout-busi && python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt && streamlit run app/dashboard.py`
- **Windows (PowerShell):** `git clone https://github.com/BhavyaJaiswal97/mae-rollout-busi.git; cd mae-rollout-busi; python -m venv .venv; .venv\Scripts\Activate.ps1; pip install -r requirements.txt; streamlit run app/dashboard.py`

Open `http://localhost:8501`. Upload any ultrasound image immediately, or run `python run_data_prep.py` to download BUSI and unlock the full dataset browser. Prefix commands with `HF_HUB_DISABLE_XET=1` if Hugging Face downloads stall.

---

# MAE-Rollout-BUSI: Robustness and Faithfulness of Vision Transformer Explanations in Breast Ultrasound

A reproducible Explainable AI (XAI) course project evaluating whether self-supervised Masked Autoencoder (MAE) pretraining improves the stability, faithfulness, and lesion alignment of Attention Rollout explanations compared with supervised ImageNet pretraining under progressive occlusion on breast ultrasound images.

> **Scope and Disclaimer:** All heatmaps, metrics, and visualizations produced by this repository are investigative tools for studying post-hoc model explanations. Nothing in this project supports clinical diagnostic claims or medical decision-making.

## Plain-English Guide

### What is a Masked Autoencoder (MAE)?
A Masked Autoencoder is a way to train a Vision Transformer without class labels, similar to a visual fill-in-the-blanks exercise. During pretraining, 75% of an image's square patches are hidden, the encoder sees only the remaining 25%, and a lightweight decoder learns to reconstruct the missing patches. Afterward, the decoder is discarded and the encoder is fine-tuned on breast ultrasound classification. Unlike a supervised ImageNet model trained only to predict labels, MAE is forced to learn how surrounding image regions relate to one another. In this project, `mask_ratio=0.0` is set during fine-tuning and explanation so all 196 patches are kept.

### What is Attention Rollout?
A Vision Transformer processes an image through 12 layers of self-attention, deciding how much each patch influences every other patch. Attention Rollout averages attention across heads in each layer, adds a residual identity term so information carried straight through is preserved, and multiplies these matrices across all layers. Reading the final row for the classification token (`CLS`) gives a `14x14` map showing which ultrasound patches contributed most to the network's representation.

### How This Project Works (Step by Step)
1. **Audit and split the data:** Load the 780 BUSI breast ultrasound images, merge multiple lesion masks by union, cluster exact and near-duplicate scans (flagging 8 conflicting-label groups), and create a leak-free 70/15/15 split.
2. **Train two matched models:** Fine-tune a supervised ImageNet ViT-B/16 (Model A) and an MAE-pretrained ViT-B/16 (Model B) using the same split, augmentations, and CLS-token pooling, with validation-only learning-rate tuning and layer-wise LR decay for MAE.
3. **Generate explanations:** Produce standard Attention Rollout maps for both models (E1 and E2), plus **OC-WAR** (E3), which hides mild random patches (10-30%) across `K` copies, measures each patch's mean relevance and variance strictly when that patch is visible, and downweights unstable patches.
4. **Test thoroughly instead of guessing:** Hide 20% to 70% of patches to measure explanation stability; compare heatmaps against radiologist lesion masks (`IoU`, `Dice`, `Pointing Game`); run deletion and insertion curves using three fills (mean, blur, and shared frozen MAE decoder inpainting); and test whether OC-WAR variance helps flag misclassified images.
5. **Explore interactively:** Launch the Streamlit dashboard to inspect any BUSI scan (or upload a custom ultrasound image), drag the variance penalty `lambda`, compare `E3 - E2` differences, and run live MAE inpainting.

### How This Project Is Different and Helpful
- **Not just heatmaps:** Many student projects stop at showing visual overlays. This study quantitatively tests stability, localization, and faithfulness with bootstrap 95% confidence intervals and paired Wilcoxon tests.
- **Controlled comparison:** Both models share the same ViT-B/16 architecture, dataset split, augmentations, and rollout formula, isolating the effect of pretraining.
- **Mask-aware stability (OC-WAR):** Variance is computed only over variants where a patch is actually visible, so the occlusion mask itself does not corrupt the instability score.
- **Fill-sensitive faithfulness (C2):** Using zero/mean, blur, and the same frozen MAE decoder inpainter for both models checks whether conclusions depend on artificial square-box artifacts, while openly noting reconstruction leakage risk.
- **Practical error warning (C3):** Tests whether unstable explanations provide a useful signal for catching wrong predictions alongside standard softmax confidence.
- **Rigorous data hygiene:** Explicitly documents BUSI near-duplicates, multi-mask merging, and 8 conflicting-label clusters before model training.

Nothing in this repository replaces clinical judgment or supports diagnostic claims; it is an investigative benchmark for understanding how Vision Transformer explanations behave under perturbation.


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

## Exact Run Order (train -> app -> benchmark)

1. Train real checkpoints (saves `checkpoints/sup_vit_busi.pth`, `checkpoints/mae_vit_busi.pth`, and `*_metrics.json`):
   `source .venv/bin/activate && python -u train_busi.py --model sup --epochs 6 --batch-size 8 --patience 3 --layer-decay 0.65 --freeze-blocks 8 && python -u train_busi.py --model mae --epochs 6 --batch-size 8 --patience 3 --layer-decay 0.65 --freeze-blocks 8`
2. Launch the interactive dashboard (automatically loads the trained checkpoints and removes `DEMO WEIGHTS`):
   `source .venv/bin/activate && streamlit run app/dashboard.py`
3. Run the full statistical benchmark (116 test images, 5 mask seeds, 20/40/60% occlusion, 1000-resample 95% bootstrap CI, paired Wilcoxon tests, deletion/insertion AUC and AOPC):
   `source .venv/bin/activate && python -u benchmark.py --max-images 116 --n-seeds 5 --n-boot 1000`
4. Verify reproducibility tests:
   `source .venv/bin/activate && python -m pytest -v tests/test_determinism.py`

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
