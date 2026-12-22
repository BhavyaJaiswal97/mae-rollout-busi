"""Problem 5: Deterministic reproducibility tests (assert identical to 6 decimals)."""
from __future__ import annotations

import numpy as np
import torch

from src.artifact_detector import artifact_report, auto_crop_borders_and_bars
from src.faithfulness import run_faithfulness_eval
from src.metrics import compute_stability_metrics
from src.models import build_model
from src.ocwar import apply_patch_mask_to_tensor, ocwar_explain, sample_patch_masks
from src.rollout import attention_rollout, upsample_map
from src.utils import set_seed


def _run_once(seed: int = 42):
    set_seed(seed, deterministic=True)
    device = torch.device("cpu")
    ma = build_model("model_a", num_classes=3, pretrained=False).to(device).eval()
    mb = build_model("model_b", num_classes=3, pretrained=False).to(device).eval()

    x = torch.randn(3, 224, 224, device=device)
    vm = sample_patch_masks(1, 14, (0.40, 0.40), base_seed=seed)
    xo = apply_patch_mask_to_tensor(x, vm, 16, 0.0)[0]

    with torch.no_grad():
        lga, rma = attention_rollout(ma, x.unsqueeze(0), normalize=True)
        lga_o, rma_o = attention_rollout(ma, xo.unsqueeze(0), normalize=True)
    e1_st = compute_stability_metrics(rma[0].numpy(), rma_o[0].numpy(), torch.softmax(lga, -1)[0].numpy(), torch.softmax(lga_o, -1)[0].numpy())

    oc0 = ocwar_explain(mb, x, k=4, lam=0.5, seed=seed)
    oc1 = ocwar_explain(mb, xo, k=4, lam=0.5, seed=seed + 99)
    e2_st = compute_stability_metrics(oc0["orig_map"], oc1["orig_map"])
    e3_st = compute_stability_metrics(oc0["score_map"], oc1["score_map"])
    f3 = run_faithfulness_eval(mb, x, oc0["score_map"], int(oc0["target_class"]), del_fill="mean", ins_fill="blur", step_pct=25, chunk_size=5)
    return {
        "e1_rho": e1_st["spearman"], "e1_t20": e1_st["topk_recall"],
        "e2_rho": e2_st["spearman"], "e2_t20": e2_st["topk_recall"],
        "e3_rho": e3_st["spearman"], "e3_t20": e3_st["topk_recall"],
        "e3_var_mean": float(oc0["var_map"].mean()),
        "e3_del_auc": f3["del_auc"], "e3_del_aopc": f3["del_aopc"],
    }


def test_same_seed_reproducible_to_6_decimals():
    r1 = _run_once(seed=42)
    r2 = _run_once(seed=42)
    for k in r1:
        assert abs(r1[k] - r2[k]) < 1e-6, f"Nondeterministic {k}: {r1[k]:.8f} vs {r2[k]:.8f}"


def test_per_mask_seed_invariance():
    m_k3 = sample_patch_masks(3, 14, (0.1, 0.3), base_seed=42)
    m_k5 = sample_patch_masks(5, 14, (0.1, 0.3), base_seed=42)
    assert np.array_equal(m_k3, m_k5[:3]), "Masks 0..2 changed when K changed!"


def test_auto_crop_strips_bright_bar_and_dark_border():
    img = np.full((224, 224), 0.35, dtype=np.float32)
    img[:, -16:] = 0.98   # bright right scale bar
    img[-12:, :] = 0.01   # dark bottom border
    msk = np.zeros((224, 224), dtype=np.uint8)
    msk[100:130, 80:110] = 1
    out_img, out_msk, (t, b, l, r) = auto_crop_borders_and_bars(img, mask=msk, out_size=224)
    assert b <= 212 and r <= 208, f"Expected right/bottom bar cropped, got {(t, b, l, r)}"
    assert out_img.shape == (224, 224) and out_msk.shape == (224, 224) and out_msk.any()
    # Artifact report flags border-heavy map > 30%
    hm = np.zeros((224, 224), dtype=np.float32); hm[:, -8:] = 1.0
    rep = artifact_report(hm, img, flag_threshold_pct=30.0)
    assert rep["flagged"] and rep["border_pct"] > 99.0


def test_model_b_no_token_shuffle_in_eval():
    """Guard against HF ViTMAEEmbeddings shuffling patches when mask_ratio=0.0."""
    from src.models import ordered_mae_noise
    from src.rollout import extract_attentions
    from scipy.stats import spearmanr

    mb = build_model("model_b", num_classes=3, pretrained=False).eval()
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        noise = ordered_mae_noise(1, 196, device=x.device)
        out = mb.backbone(pixel_values=x, noise=noise, output_attentions=True, return_dict=True)
        assert out.ids_restore is not None and torch.equal(out.ids_restore[0], torch.arange(196))
        # Call twice WITHOUT resetting RNG seed!
        _, a1 = extract_attentions(mb, x)
        _, a2 = extract_attentions(mb, x)
        max_diff = (a1[-1] - a2[-1]).abs().max().item()
        assert max_diff < 1e-6, f"Model B attention changed across identical calls: max_diff={max_diff}"
        _, r1 = attention_rollout(mb, x, normalize=True)
        _, r2 = attention_rollout(mb, x, normalize=True)
        rho = float(spearmanr(r1[0].numpy().ravel(), r2[0].numpy().ravel()).statistic)
        assert abs(rho - 1.0) < 1e-6, f"Model B 0% occlusion Spearman={rho} != 1.0"
