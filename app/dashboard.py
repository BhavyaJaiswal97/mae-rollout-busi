"""MAE-XAI Clinical Research Platform — Interactive Red & White Streamlit App."""
from __future__ import annotations

import hashlib
import io
import json
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.theme import THEME_CSS
from src.data_prep import find_busi_root, load_merged_mask
from src.data_prep_brain import find_brain_image_root
from src.dataset_registry import get_class_names, get_dataset_spec
from src.dataset import BUSIDataset, build_transforms
from src.error_detector import topk_instability_score
from src.mae_inpainter import MAEInpainter
from src.metrics import compute_localization_metrics, compute_stability_metrics, make_fill_baseline
from src.models import build_model
from src.ocwar import apply_patch_mask_to_tensor, apply_variance_penalty, ocwar_explain, sample_patch_masks
from src.attributions import compute_attribution
from src.agreement import compute_agreement_matrices
from src.artifact_detector import artifact_report, auto_crop_borders_and_bars, crop_borders_and_resize, score_artifact_attribution
from src.localization_ext import evaluate_lesion_localization
from src.mae_recon_error import compute_mae_recon_error_map
from src.reporting import build_pdf_report, compute_all_class_attributions, compute_ece, run_batch_benchmark
from src.usf_mae import USFMAENotFoundError, load_usf_mae_model
from src.head_analysis import run_with_head_ablation, score_all_heads
from src.faithfulness import run_faithfulness_eval
from src.rollout import attention_rollout, upsample_map
from src.utils import PROJECT_ROOT, get_device, set_seed

st.set_page_config(page_title="MAE-Rollout XAI | BUSI & Brain MRI", layout="wide", initial_sidebar_state="expanded")
st.markdown(THEME_CSS, unsafe_allow_html=True)

# Active dataset resolved inside sidebar switcher below
METHOD_LABELS = {
    "E1_model_a_rollout": "E1: Model A (Sup.) Rollout",
    "E2_model_b_rollout": "E2: Model B (MAE) Rollout",
    "E3_model_b_ocwar": "E3: Model B OC-WAR",
    "E3_ablation_mean": "Ablation: Mean (λ=0)",
    "random": "Random Baseline",
}


def _file_sha256_short(path: Optional[Path]) -> str:
    if path is None or not path.exists():
        return "none"
    st_info = path.stat()
    raw = f"{path}:{st_info.st_size}:{int(st_info.st_mtime)}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:12]


def _resolve_ckpt(ckpt_root: Path, kind: str, dataset_key: str = "busi") -> Tuple[Optional[Path], str]:
    if dataset_key == "busi":
        primary = PROJECT_ROOT / "checkpoints" / ("sup_vit_busi.pth" if kind == "model_a" else "mae_vit_busi.pth")
        if primary.exists():
            return primary, "full"
    full_p = ckpt_root / kind / "best.pt"
    if full_p.exists():
        return full_p, "full"
    smoke_p = ckpt_root / f"{kind}_smoke" / "best.pt"
    if smoke_p.exists():
        return smoke_p, "smoke"
    return None, "pretrained"


@st.cache_resource(show_spinner="Loading ViT-B/16 models...")
def load_both_models(dataset_key: str, num_classes: int):
    spec_l = get_dataset_spec(dataset_key)
    device = get_device()
    out = {}
    for kind in ("model_a", "model_b"):
        ckpt_p, tier = _resolve_ckpt(spec_l.ckpt_dir, kind, dataset_key=dataset_key)
        model = build_model(kind, num_classes=num_classes, pretrained=(ckpt_p is None)).to(device)
        best_f1 = None
        if ckpt_p is not None:
            ck = torch.load(ckpt_p, map_location=device, weights_only=False)
            sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
            head_key = "backbone.head.weight" if kind == "model_a" else "head.weight"
            if head_key in sd:
                assert sd[head_key].shape[0] == num_classes, (
                    f"Head shape mismatch for {kind}: ckpt has {sd[head_key].shape[0]} classes, expected {num_classes}"
                )
            model.load_state_dict(sd, strict=True)
            best_f1 = ck.get("best_val_f1") if isinstance(ck, dict) else None
        model.eval()
        out[kind] = {
            "model": model,
            "norm": model.get_norm_stats(),
            "tier": tier,
            "best_val_f1": float(best_f1) if best_f1 is not None else None,
            "ckpt_path": str(ckpt_p) if ckpt_p else "pretrained",
            "weights_hash": _file_sha256_short(ckpt_p),
        }
    return out, device



@st.cache_data(show_spinner=False)
def _cached_e3_and_metrics(
    img_hash: str,
    seed: int,
    occ_pct: int,
    k_vars: int,
    lam_val: float,
    weights_hash: str,
    crop_flag: bool,
    r_bar_o: np.ndarray,
    var_o: np.ndarray,
    r_bar_c: np.ndarray,
    var_c: np.ndarray,
    prb: np.ndarray,
    prb_o: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, Dict, float]:
    e3_o = apply_variance_penalty(r_bar_o, var_o, lam=lam_val, normalize=True)
    e3_c = apply_variance_penalty(r_bar_c, var_c, lam=lam_val, normalize=True)
    st3_d = compute_stability_metrics(e3_o, e3_c, prb, prb_o, top_k_frac=0.20)
    inst = topk_instability_score(r_bar_o, var_o, top_k_frac=0.20)
    return e3_o, e3_c, st3_d, float(inst)


def _fmt_all_probs(probs: np.ndarray, class_names) -> str:
    txt = " · ".join(f"{c[:3]} {float(probs[i]):.2f}" for i, c in enumerate(class_names))
    if float(probs.max()) < 0.60:
        return f"{txt} [low confidence]"
    return txt


@st.cache_resource(show_spinner="Loading frozen MAE decoder...")
def load_inpainter():
    return MAEInpainter("facebook/vit-mae-base", device=get_device())


def kpi_html(label: str, val: str, sub: str, accent: str = "#991b1b") -> str:
    return (
        f'<div class="kpi" style="--accent:{accent};">'
        f'<div class="kpi-k">{label}</div>'
        f'<div class="kpi-v">{val}</div>'
        f'<div class="kpi-s">{sub}</div></div>'
    )


def sec_bar(title: str, hint: str = "") -> None:
    st.markdown(f'<div class="sec-bar"><span class="sec-title">{title}</span><span class="sec-hint">{hint}</span></div>', unsafe_allow_html=True)


def image_card(
    col,
    head: str,
    sub: str,
    base: np.ndarray,
    overlay: Optional[np.ndarray] = None,
    mask: Optional[np.ndarray] = None,
    mask_style: str = "contour",
    cmap: str = "turbo",
    alpha: float = 0.46,
    vlim: Optional[Tuple[float, float]] = None,
    cbar: bool = False,
) -> None:
    with col:
        with st.container(border=True):
            st.markdown(f'<p class="panel-head">{head}</p><p class="panel-sub">{sub}</p>', unsafe_allow_html=True)
            fig, ax = plt.subplots(figsize=(3.0, 3.0), facecolor="#ffffff")
            vmin, vmax = vlim if vlim is not None else (0.0, 1.0)
            if overlay is None and mask is None and cmap != "gray":
                im = ax.imshow(base, cmap=cmap, vmin=vmin, vmax=vmax)
            else:
                ax.imshow(base, cmap="gray", vmin=0.0, vmax=1.0)
                im = ax.imshow(overlay, cmap=cmap, alpha=alpha, vmin=vmin, vmax=vmax) if overlay is not None else None
            if mask is not None and mask.any():
                if mask_style == "contour":
                    ax.contour(mask, levels=[0.5], colors=["#b91c1c"], linewidths=1.9)
                elif mask_style == "fill":
                    ax.imshow(np.ma.masked_where(mask < 0.5, mask), cmap="Reds", alpha=0.42, vmin=0, vmax=1)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#e5e7eb"); sp.set_linewidth(0.8)
            if cbar and im is not None:
                cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
                cb.ax.tick_params(labelsize=6.5, colors="#4b5563")
                cb.outline.set_edgecolor("#d1d5db")
            plt.tight_layout(pad=0.1)
            st.pyplot(fig, width="stretch")
            plt.close(fig)


def prob_shift_fig(pra, pra_o, prb, prb_o, occ_pct: int) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(5.8, 2.55), facecolor="#ffffff")
    x = np.arange(len(CLASS_NAMES)); w = 0.2
    ax.bar(x - 1.5 * w, pra, w, label="Model A (orig)", color="#1f2937")
    ax.bar(x - 0.5 * w, pra_o, w, label=f"Model A ({occ_pct}%)", color="#1f2937", alpha=0.34, edgecolor="#1f2937")
    ax.bar(x + 0.5 * w, prb, w, label="Model B (orig)", color="#991b1b")
    ax.bar(x + 1.5 * w, prb_o, w, label=f"Model B ({occ_pct}%)", color="#991b1b", alpha=0.34, edgecolor="#991b1b")
    ax.set_xticks(x); ax.set_xticklabels([c.capitalize() for c in CLASS_NAMES], fontsize=8.8, color="#111827")
    ax.set_ylim(0, 1.05); ax.set_ylabel("Probability", fontsize=8.2, color="#4b5563")
    ax.tick_params(axis="y", labelsize=8, colors="#4b5563")
    ax.set_title("Class Probability Shift Under Occlusion", fontsize=9.5, fontweight="bold", color="#111827", pad=8)
    ax.grid(axis="y", color="#e5e7eb", linewidth=0.8)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.spines["left"].set_edgecolor("#d1d5db"); ax.spines["bottom"].set_edgecolor("#d1d5db")
    ax.legend(ncol=4, fontsize=7.0, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.24))
    plt.tight_layout(pad=0.35)
    return fig


def export_figure_png(lc: Dict, e3_orig: np.ndarray, e3_occ: np.ndarray, lam_val: float, cmap: str, alpha: float, mask_style: str) -> bytes:
    fig, axes = plt.subplots(2, 4, figsize=(13.2, 6.8), facecolor="#ffffff")
    gt = lc["gt_mask"] if lc["has_mask"] else None
    rows = [
        [(lc["img_raw"], None, gt, f"Input: {lc['sample_id']}", "gray"),
         (lc["img_raw"], upsample_map(lc["e1_orig"]), gt, "E1: Model A Rollout", cmap),
         (lc["img_raw"], upsample_map(lc["oc_orig"]["orig_map"]), gt, "E2: Model B Rollout", cmap),
         (lc["img_raw"], upsample_map(e3_orig), gt, f"E3: OC-WAR (λ={lam_val:.1f})", cmap)],
        [(lc["img_occ"], None, None, f"Occluded ({lc['occ_pct']}%)", "gray"),
         (lc["img_occ"], upsample_map(lc["e1_occ"]), None, "E1 Occluded", cmap),
         (lc["img_occ"], upsample_map(lc["oc_occ"]["orig_map"]), None, "E2 Occluded", cmap),
         (lc["img_occ"], upsample_map(e3_occ), None, f"E3 Occluded (λ={lam_val:.1f})", cmap)],
    ]
    for r in range(2):
        for c in range(4):
            base, ov, mk, t, cm = rows[r][c]
            ax = axes[r, c]
            ax.imshow(base, cmap="gray", vmin=0, vmax=1)
            if ov is not None:
                ax.imshow(ov, cmap=cm, alpha=alpha, vmin=0, vmax=1)
            if mk is not None and mk.any():
                if mask_style == "contour":
                    ax.contour(mk, levels=[0.5], colors=["#b91c1c"], linewidths=1.8)
                elif mask_style == "fill":
                    ax.imshow(np.ma.masked_where(mk < 0.5, mk), cmap="Reds", alpha=0.42, vmin=0, vmax=1)
            ax.set_title(t, fontsize=10, fontweight="bold", color="#111827")
            ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f"MAE-Rollout-BUSI  |  {lc['sample_id']}  |  Occlusion {lc['occ_pct']}%  |  K={lc['k_vars']}  |  λ={lam_val:.1f}",
                 fontsize=12, fontweight="bold", color="#111827", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, facecolor="#ffffff")
    plt.close(fig)
    return buf.getvalue()


def denorm_gray(t: torch.Tensor, mean, std) -> np.ndarray:
    m = torch.tensor(mean).view(3, 1, 1); s = torch.tensor(std).view(3, 1, 1)
    return (t.cpu() * s + m).clamp(0, 1)[0].numpy()


def fmt_ci(d: dict) -> str:
    est = d.get("estimate", d.get("diff", float("nan")))
    return "N/A" if not np.isfinite(est) else f"{est:.3f} [{d['ci_lo']:.3f}, {d['ci_hi']:.3f}]"


# ---------------- Sidebar ----------------
with st.sidebar:
    st.markdown("### Dataset / Modality")
    ds_label = st.radio(
        "Active modality",
        ["BUSI (Breast Ultrasound)", "Brain MRI (Tumor)"],
        index=0,
        label_visibility="collapsed",
    )
    DATASET_KEY = "busi" if ds_label.startswith("BUSI") else "brain_mri"
    SPEC = get_dataset_spec(DATASET_KEY)
    MANIFEST_CSV = SPEC.manifest_csv
    REAL_RES_DIR = SPEC.results_dir
    SMOKE_RES_DIR = SPEC.smoke_results_dir
    CLASS_NAMES = get_class_names(SPEC)
    NUM_CLASSES = len(CLASS_NAMES)
    DATA_IMG_ROOT = find_busi_root(SPEC.raw_dir) if DATASET_KEY == "busi" else find_brain_image_root(SPEC.raw_dir)
    st.markdown("### Display Controls")
    cmap_choice = st.selectbox("Attribution colormap", ["turbo", "inferno", "viridis", "magma"], index=0)
    alpha_val = st.slider("Heatmap opacity", 0.15, 0.85, 0.46, step=0.05)
    mask_style = st.radio("Lesion mask style", ["contour", "fill", "hidden"], index=0, horizontal=True)
    show_cbars = st.checkbox("Display colorbars", value=False)

    st.markdown("### Attribution Method (E1 & E2)")
    ATTR_LABELS = {
        "rollout": "Attention Rollout",
        "grad_rollout": "Grad Rollout (Chefer)",
        "gradcam": "ViT Grad-CAM",
    }
    attr_method = st.selectbox("Base method", list(ATTR_LABELS.keys()), format_func=lambda k: ATTR_LABELS[k], index=0)
    st.markdown("### OC-WAR Parameter")
    lam_val = st.slider("Variance penalty λ (instant)", 0.0, 2.0, 0.5, step=0.1,
                        help="S_i = R̄_i · exp(-λ V_i). Updates immediately from cached variance.")
    st.caption("Dragging λ re-weights the cached map instantly without re-running either ViT.")

    st.markdown("### Model B Pretraining")
    model_b_variant = st.selectbox("Model B weights", ["ImageNet MAE (facebook/vit-mae-base)", "USF-MAE (ultrasound-pretrained)"], index=0)
    usf_source = st.text_input("USF-MAE path / HF id", value="", placeholder="/path/to/usf_mae.pt or org/repo") if "USF-MAE" in model_b_variant else ""
    if "USF-MAE" in model_b_variant:
        try:
            _, _usf_info = load_usf_mae_model(usf_source, num_classes=NUM_CLASSES)
            st.success(f"USF-MAE ready ({_usf_info['kind']}, missing={_usf_info['missing_keys']}).")
        except USFMAENotFoundError as exc:
            st.warning(str(exc))
    st.markdown("### Scope Notice")
    st.caption("All heatmaps and scores are investigative research outputs for evaluating XAI methods. Nothing here supports clinical diagnostic claims.")


# ---------------- Masthead ----------------
busi_root = DATA_IMG_ROOT
ckpt_a_p, tier_a = _resolve_ckpt(SPEC.ckpt_dir, "model_a", dataset_key=DATASET_KEY)
ckpt_b_p, tier_b = _resolve_ckpt(SPEC.ckpt_dir, "model_b", dataset_key=DATASET_KEY)
w_hash = f"{_file_sha256_short(ckpt_a_p)}-{_file_sha256_short(ckpt_b_p)}"
def _read_f1_hint(ckpt_p: Optional[Path]) -> Optional[float]:
    if ckpt_p is None:
        return None
    m_json = ckpt_p.with_name(ckpt_p.stem + "_metrics.json")
    if m_json.exists():
        try:
            md = json.loads(m_json.read_text(encoding="utf-8"))
            return float(md.get("val_metrics", {}).get("macro_f1"))
        except Exception:
            pass
    return None

if tier_a == "full" and tier_b == "full":
    fa, fb = _read_f1_hint(ckpt_a_p), _read_f1_hint(ckpt_b_p)
    if fa is not None and fb is not None:
        chip = f'<span class="status-chip status-full">TRAINED: F1 {fa:.2f} / {fb:.2f}</span>'
    elif fa is not None:
        chip = f'<span class="status-chip status-full">TRAINED: F1 {fa:.2f}</span>'
    else:
        chip = '<span class="status-chip status-full">TRAINED CHECKPOINTS</span>'
else:
    chip = f'<span class="status-chip status-demo">DEMO WEIGHTS · {tier_a.upper()}/{tier_b.upper()}</span>'

st.markdown(
    '<div class="masthead"><div class="masthead-left">'
    '<div class="masthead-mark"><svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="white" stroke-width="2.4">'
    '<rect x="3" y="3" width="18" height="18" rx="1.5"/><path d="M12 7v10M7 12h10"/></svg></div>'
    '<div><p class="masthead-kicker">Explainable AI · Dual-Modality Study</p>'
    f'<p class="masthead-title">MAE-Rollout · {SPEC.modality_label}</p>'
    '<p class="masthead-desc">Supervised ImageNet vs. Masked Autoencoder ViT-B/16 Explanations Under Occlusion (BUSI &amp; Brain MRI)</p>'
    f'</div></div><div>{chip}</div></div>',
    unsafe_allow_html=True,
)

if not (tier_a == "full" and tier_b == "full"):
    st.warning("DEMO / SMOKE WEIGHTS LOADED — predictions are not meaningful. Run `python train_busi.py` on GPU (Colab T4) to save real checkpoints under `checkpoints/sup_vit_busi.pth` and `checkpoints/mae_vit_busi.pth`.")
tabs = st.tabs(["Workbench", "Comparison & Diff", f"{SPEC.modality_label} Data Audit", "Benchmark Results"])


# =====================================================================
# TAB 1: WORKBENCH
# =====================================================================
with tabs[0]:
    with st.container(border=True):
        c_src, c_main = st.columns([1.15, 2.85])
        ds_src_opt = f"{SPEC.modality_label} (val/test)"
        input_mode = c_src.radio("Image Source", [ds_src_opt, "Upload Image"], index=(0 if (MANIFEST_CSV.exists() and busi_root is not None) else 1), horizontal=True)

        raw_pil = None; gt_mask_up = None; upload_tok = None
        row_df = None; split_name = "upload"; true_label = "unknown"; has_mask = False; sample_id = ""

        if input_mode == ds_src_opt:
            if not MANIFEST_CSV.exists() or busi_root is None:
                prep_cmd = "python run_data_prep.py" if DATASET_KEY == "busi" else "python run_brain_prep.py --zip /path/to/brain_mri.zip"
                st.info(f"{SPEC.display_name} dataset not prepared yet. Switch to Upload Image or run `{prep_cmd}`.")
                st.stop()
            df_all = pd.read_csv(MANIFEST_CSV)
            eval_df = df_all[df_all["split"].isin(["val", "test"])].reset_index(drop=True)
            with c_main:
                f1, f2, f3, f4 = st.columns([1.0, 1.8, 0.9, 0.8])
                flt_opts = (["with mask"] if eval_df["has_nonempty_mask"].any() else []) + CLASS_NAMES
                flt = f1.selectbox("Class filter", flt_opts)
                pool = eval_df[eval_df["has_nonempty_mask"]] if flt == "with mask" else eval_df[eval_df["label_name"] == flt]
                sample_id = f2.selectbox("Image sample", pool["sample_id"].tolist())
                occ_pct = f3.slider("Occlusion %", 0, 70, 40, step=10)
                k_vars = f4.slider("OC-WAR K", 3, 8, 5, step=1)
            row = eval_df[eval_df["sample_id"] == sample_id].iloc[0]
            row_df = pd.DataFrame([row])
            split_name, true_label, has_mask = row["split"], row["label_name"], bool(row["has_nonempty_mask"])
        else:
            with c_main:
                u1, u2, u3, u4 = st.columns([1.45, 1.35, 0.9, 0.8])
                up_img = u1.file_uploader("Ultrasound file", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"])
                up_msk = u2.file_uploader("Optional mask (PNG)", type=["png", "jpg", "jpeg", "bmp"])
                occ_pct = u3.slider("Occlusion %", 0, 70, 40, step=10)
                k_vars = u4.slider("OC-WAR K", 3, 8, 5, step=1)
            if up_img is None:
                st.info("Upload a breast ultrasound image (PNG/JPG/BMP/TIFF) to compute E1, E2, E3, and C2 MAE inpainting live.")
                st.stop()
            ib = up_img.getvalue()
            raw_pil = Image.open(io.BytesIO(ib)).convert("L")
            sample_id = f"upload/{up_img.name}"
            upload_tok = (up_img.name, len(ib), up_msk.name if up_msk else None)
            if up_msk is not None:
                mp = Image.open(io.BytesIO(up_msk.getvalue())).convert("L").resize((224, 224), Image.NEAREST)
                gt_mask_up = (np.asarray(mp) > 127).astype(np.uint8)
                has_mask = bool(gt_mask_up.any())

        a1, a2, a3, a4, a5 = st.columns([1.25, 1.15, 1.15, 0.65, 1.0])
        run_live = a1.button("Run Analysis (E1 / E2 / E3)", type="primary", width="stretch")
        run_c2 = a2.button("Run C2 MAE Inpainting", width="stretch")
        crop_borders = a3.checkbox("Crop borders / artifacts", value=True, help="Automatically detect & crop dark borders and bright right/bottom scale bars.")
        seed_val = int(a4.number_input("Seed", min_value=0, max_value=9999, value=42, label_visibility="collapsed"))
        dl_slot = a5.empty()

    cache_key = (DATASET_KEY, attr_method, input_mode, sample_id, upload_tok, occ_pct, k_vars, seed_val, w_hash, bool(crop_borders))
    if run_live or "lc" not in st.session_state or st.session_state.get("lc_key") != cache_key:
        models, device = load_both_models(DATASET_KEY, NUM_CLASSES)
        ma, na = models["model_a"]["model"], models["model_a"]["norm"]
        mb, nb = models["model_b"]["model"], models["model_b"]["norm"]

        if input_mode == ds_src_opt:
            raw_it = BUSIDataset(row_df, busi_root, transform=build_transforms(224, (0, 0, 0), (1, 1, 1), False),
                                 return_mask=True, split_name=split_name)[0]
            xa = BUSIDataset(row_df, busi_root, transform=build_transforms(224, na[0], na[1], False),
                             split_name=split_name)[0]["image"].to(device)
            xb = BUSIDataset(row_df, busi_root, transform=build_transforms(224, nb[0], nb[1], False),
                             split_name=split_name)[0]["image"].to(device)
            raw_tensor, gt_mask = raw_it["image"], raw_it["mask"].numpy()
        else:
            rgb_pil = Image.merge("RGB", (raw_pil, raw_pil, raw_pil))
            raw_tensor = build_transforms(224, (0, 0, 0), (1, 1, 1), False)(rgb_pil)
            xa = build_transforms(224, na[0], na[1], False)(rgb_pil).to(device)
            xb = build_transforms(224, nb[0], nb[1], False)(rgb_pil).to(device)
            gt_mask = gt_mask_up if gt_mask_up is not None else np.zeros((224, 224), dtype=np.uint8)

        img_before_crop = raw_tensor[0].numpy()
        crop_box = (0, 224, 0, 224)
        if crop_borders:
            img_cropped, gt_cropped, crop_box = auto_crop_borders_and_bars(img_before_crop, mask=gt_mask, out_size=224)
            pil_c = Image.merge("RGB", (Image.fromarray(np.clip(img_cropped * 255.0, 0, 255).round().astype(np.uint8)),) * 3)
            raw_tensor = build_transforms(224, (0, 0, 0), (1, 1, 1), False)(pil_c)
            xa = build_transforms(224, na[0], na[1], False)(pil_c).to(device)
            xb = build_transforms(224, nb[0], nb[1], False)(pil_c).to(device)
            gt_mask = gt_cropped if gt_cropped is not None else gt_mask
            img_raw = img_cropped
        else:
            img_raw = img_before_crop

        img_hash = hashlib.sha256(np.round(img_raw, 4).tobytes()).hexdigest()[:12]
        try:
            _out_dbg = PROJECT_ROOT / "outputs"
            _out_dbg.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.clip(img_raw * 255.0, 0, 255).round().astype(np.uint8)).save(_out_dbg / "last_model_input.png")
            print(f"[TENSOR] sample={sample_id} crop={crop_borders} box={crop_box} xa={tuple(xa.shape)} xb={tuple(xb.shape)} img_hash={img_hash}", flush=True)
        except Exception:
            pass
        set_seed(seed_val, deterministic=True)
        ma.eval(); mb.eval()
        with st.spinner("Computing Attention Rollout & mask-aware OC-WAR..."):
            lga, e1_orig, _ = compute_attribution(ma, xa.unsqueeze(0), method=attr_method)
            lgb, e2_attr_orig, _ = compute_attribution(mb, xb.unsqueeze(0), method=attr_method)
            pra = torch.softmax(lga, dim=-1)[0].cpu().numpy()
            prb = torch.softmax(lgb, dim=-1)[0].cpu().numpy()
            oc_orig = ocwar_explain(mb, xb, k=k_vars, mask_ratio_range=(0.10, 0.30), lam=0.5, seed=seed_val)
            if attr_method != 'rollout':
                oc_orig['orig_map'] = e2_attr_orig

            if occ_pct > 0:
                vm = sample_patch_masks(1, 14, (occ_pct / 100.0, occ_pct / 100.0), base_seed=seed_val)
                xa_o = apply_patch_mask_to_tensor(xa, vm, 16, 0.0)[0]
                xb_o = apply_patch_mask_to_tensor(xb, vm, 16, 0.0)[0]
                img_occ = apply_patch_mask_to_tensor(raw_tensor, vm, 16, 0.38)[0][0].numpy()
                vis_14 = vm[0]
            else:
                xa_o, xb_o, img_occ, vis_14 = xa, xb, img_raw, np.ones((14, 14), dtype=bool)

            lga_o, e1_occ, _ = compute_attribution(ma, xa_o.unsqueeze(0), method=attr_method)
            lgb_o, e2_attr_occ, _ = compute_attribution(mb, xb_o.unsqueeze(0), method=attr_method)
            pra_o = torch.softmax(lga_o, dim=-1)[0].cpu().numpy()
            prb_o = torch.softmax(lgb_o, dim=-1)[0].cpu().numpy()
            oc_occ = ocwar_explain(mb, xb_o, k=k_vars, mask_ratio_range=(0.10, 0.30), lam=0.5, seed=seed_val + 99)
            if attr_method != 'rollout':
                oc_occ['orig_map'] = e2_attr_occ

        st.session_state["lc_key"] = cache_key
        st.session_state["lc"] = {
            "sample_id": sample_id, "split": split_name, "true_label": true_label,
            "has_mask": has_mask, "occ_pct": occ_pct, "k_vars": k_vars, "seed": seed_val,
            "img_raw": img_raw, "img_before_crop": img_before_crop, "crop_box": crop_box, "crop_on": bool(crop_borders), "img_hash": img_hash, "w_hash": w_hash, "img_occ": img_occ, "gt_mask": gt_mask, "vis_14": vis_14,
            "xa": xa.cpu(), "xb": xb.cpu(), "na": na, "nb": nb,
            "pra": pra, "pra_o": pra_o, "prb": prb, "prb_o": prb_o,
            "e1_orig": e1_orig, "e1_occ": e1_occ, "oc_orig": oc_orig, "oc_occ": oc_occ,
        }
        st.session_state.pop("c2_cache", None)
        st.session_state.pop("curve_cache", None)

    lc = st.session_state["lc"]
    e3_orig = apply_variance_penalty(lc["oc_orig"]["r_bar_raw"], lc["oc_orig"]["var_map"], lam=lam_val, normalize=True)
    e3_occ = apply_variance_penalty(lc["oc_occ"]["r_bar_raw"], lc["oc_occ"]["var_map"], lam=lam_val, normalize=True)
    inst_score = topk_instability_score(lc["oc_orig"]["r_bar_raw"], lc["oc_orig"]["var_map"], top_k_frac=0.20)
    st1 = compute_stability_metrics(lc["e1_orig"], lc["e1_occ"], lc["pra"], lc["pra_o"], top_k_frac=0.20)
    st2 = compute_stability_metrics(lc["oc_orig"]["orig_map"], lc["oc_occ"]["orig_map"], lc["prb"], lc["prb_o"], top_k_frac=0.20)
    st3 = compute_stability_metrics(e3_orig, e3_occ, lc["prb"], lc["prb_o"], top_k_frac=0.20)
    l1 = l2 = l3 = None
    if lc["has_mask"]:
        l1 = compute_localization_metrics(upsample_map(lc["e1_orig"]), lc["gt_mask"], topk_fracs=(0.20,), thresholds=(0.5,))
        l2 = compute_localization_metrics(upsample_map(lc["oc_orig"]["orig_map"]), lc["gt_mask"], topk_fracs=(0.20,), thresholds=(0.5,))
        l3 = compute_localization_metrics(upsample_map(e3_orig), lc["gt_mask"], topk_fracs=(0.20,), thresholds=(0.5,))

    dl_slot.download_button(
        "Export Figure PNG",
        data=export_figure_png(lc, e3_orig, e3_occ, lam_val, cmap_choice, alpha_val, mask_style),
        file_name=f"mae_xai_{lc['sample_id'].replace('/', '_').replace(' ', '')}.png",
        mime="image/png",
        width="stretch",
    )

    # KPI Row
    kc = st.columns(5)
    kc[0].markdown(kpi_html("E1 Stability (ρ)", f"{st1['spearman']:.3f}", f"T20 {st1['topk_recall']:.2f} · pred {CLASS_NAMES[int(lc['pra'].argmax())]}", "#1f2937"), unsafe_allow_html=True)
    kc[1].markdown(kpi_html("E2 Stability (ρ)", f"{st2['spearman']:.3f}", f"T20 {st2['topk_recall']:.2f} · pred {CLASS_NAMES[int(lc['prb'].argmax())]}", "#6b7280"), unsafe_allow_html=True)
    kc[2].markdown(kpi_html(f"E3 OC-WAR (λ={lam_val:.1f})", f"{st3['spearman']:.3f}", f"Δ vs E2: {st3['spearman']-st2['spearman']:+.3f} · T20 {st3['topk_recall']:.2f}", "#991b1b"), unsafe_allow_html=True)
    kc[3].markdown(kpi_html("C3 Instability", f"{inst_score:.4f}", f"Top-20% var · max {lc['oc_orig']['var_map'].max():.3f}", "#4b5563"), unsafe_allow_html=True)
    lx3 = evaluate_lesion_localization(upsample_map(e3_orig, 224), lc["gt_mask"] if lc["has_mask"] else None, top_k_frac=0.20)
    if lx3 is not None:
        kc[4].markdown(
            kpi_html(
                "Localization (E3)",
                f"IoU {lx3['iou_top20']:.2f}",
                f"PG {'HIT' if lx3['pointing_game'] else 'MISS'} · Energy {lx3['energy_ratio']*100:.1f}%",
                "#b91c1c",
            ),
            unsafe_allow_html=True,
        )
    else:
        kc[4].markdown(kpi_html("Localization", "N/A", "No lesion mask provided", "#9ca3af"), unsafe_allow_html=True)

    # Row 1: Original Panels inside crisp bordered cards
    sec_bar("01 · Attribution Maps (Original Image)", f"Sample: {lc['sample_id']} · GT: {lc['true_label']} · Split: {lc['split']}")
    gt_ov = lc["gt_mask"] if (lc["has_mask"] and mask_style != "hidden") else None
    pcols = st.columns(5)
    image_card(pcols[0], "Input Scan", f"224×224 gray · {lc['true_label']}", lc["img_raw"], mask=gt_ov, mask_style=mask_style, cmap="gray")
    _pa_txt = _fmt_all_probs(lc["pra"], CLASS_NAMES)
    _pb_txt = _fmt_all_probs(lc["prb"], CLASS_NAMES)
    image_card(pcols[1], "E1: Model A", _pa_txt, lc["img_raw"], upsample_map(lc["e1_orig"]), gt_ov, mask_style, cmap_choice, alpha_val, cbar=show_cbars)
    image_card(pcols[2], "E2: Model B", _pb_txt, lc["img_raw"], upsample_map(lc["oc_orig"]["orig_map"]), gt_ov, mask_style, cmap_choice, alpha_val, cbar=show_cbars)
    image_card(pcols[3], "Variance V_i", f"K={lc['k_vars']} · unseen={lc['oc_orig']['n_unseen_patches']}", upsample_map(lc["oc_orig"]["var_map"]), cmap="inferno", cbar=True)
    image_card(pcols[4], f"E3: OC-WAR (λ={lam_val:.1f})", _pb_txt, lc["img_raw"], upsample_map(e3_orig), gt_ov, mask_style, cmap_choice, alpha_val, cbar=show_cbars)

    # Problem 2: Auto-crop before/after + >30% artifact mass warning
    _ar3 = artifact_report(upsample_map(e3_orig, 224), lc["img_raw"], flag_threshold_pct=30.0)
    if _ar3["flagged"]:
        st.warning(f"Artifact warning (>30%): {_ar3['combined_pct']:.1f}% of E3 attribution lies on image borders or bright markers (border {_ar3['border_pct']:.1f}%, bright {_ar3['bright_marker_pct']:.1f}%).")
    if lc.get("crop_on") and lc.get("crop_box", (0, 224, 0, 224)) != (0, 224, 0, 224):
        with st.expander(f"Before / after automatic border & scale-bar crop {lc['crop_box']}"):
            bc_l, bc_r = st.columns(2)
            image_card(bc_l, "Before Crop", "raw 224×224", lc["img_before_crop"], cmap="gray")
            image_card(bc_r, "After Crop", f"crop box (t,b,l,r)={lc['crop_box']}", lc["img_raw"], cmap="gray")

    # Dynamic Click-to-Inspect Feature Explainer
    sec_bar("02 · Interactive Explanation Inspector", "Select any feature below to read live findings for this specific image")
    with st.container(border=True):
        pick_feat = st.radio(
            "Feature inspector",
            ["Input & Mask", "E1: Model A", "E2: Model B", "Variance V_i", "E3: OC-WAR", "C2: MAE Inpainting"],
            index=4,
            horizontal=True,
            label_visibility="collapsed",
        )
        cls_a, cls_b = CLASS_NAMES[int(lc["pra"].argmax())], CLASS_NAMES[int(lc["prb"].argmax())]
        vmap = lc["oc_orig"]["var_map"]
        if pick_feat == "Input & Mask":
            mn = f'The ground-truth mask covers <span class="chip">{lc["gt_mask"].mean()*100:.1f}%</span> of the frame and is reserved strictly for evaluation.' if lc["has_mask"] else "No non-empty lesion mask is attached; localization metrics are excluded."
            st.markdown(f'<div class="explainer-charcoal"><h4>Input Preprocessing &amp; Evaluation Mask</h4><p>Grayscale ultrasound intensities are replicated to 3 identical channels. Model A receives <span class="chip">(0.5, 0.5, 0.5)</span> normalization; Model B receives <span class="chip">ImageNet</span> statistics. {mn}</p></div>', unsafe_allow_html=True)
        elif pick_feat == "E1: Model A":
            lt = f"Top-20% lesion Dice is <span class='chip'>{l1['topk']['20pct']['dice']:.3f}</span> (Pointing Game: <b>{'HIT' if l1['pointing_game'] else 'MISS'}</b>)." if l1 else "Localization N/A."
            st.markdown(f'<div class="explainer-charcoal"><h4>E1 — Supervised ViT-B/16 Attention Rollout</h4><p>Averages attention across 12 heads per layer, applies residual smoothing <span class="chip">Â = 0.5A + 0.5I</span>, and multiplies from layer 12 to 1 (class-agnostic). Prediction: <span class="chip">{cls_a} ({lc["pra"].max():.2f} → {lc["pra_o"][int(lc["pra"].argmax())]:.2f} @ {lc["occ_pct"]}%)</span>. Stability: <span class="chip">ρ = {st1["spearman"]:.3f}</span>, Top-20% overlap: <span class="chip">{st1["topk_recall"]:.2f}</span>. {lt}</p></div>', unsafe_allow_html=True)
        elif pick_feat == "E2: Model B":
            cmp = "more stable" if st2["spearman"] > st1["spearman"] else "less stable"
            lt = f"Top-20% lesion Dice is <span class='chip'>{l2['topk']['20pct']['dice']:.3f}</span> (Pointing Game: <b>{'HIT' if l2['pointing_game'] else 'MISS'}</b>)." if l2 else "Localization N/A."
            st.markdown(f'<div class="explainer-charcoal"><h4>E2 — MAE-Pretrained ViT-B/16 Attention Rollout</h4><p>Uses <code>facebook/vit-mae-base</code> with <span class="chip">mask_ratio=0.0</span> (all 196 patches + CLS retained) and identical CLS pooling. Prediction: <span class="chip">{cls_b} ({lc["prb"].max():.2f} → {lc["prb_o"][int(lc["prb"].argmax())]:.2f} @ {lc["occ_pct"]}%)</span>. On this scan Model B is <b>{cmp}</b> than Model A (<span class="chip">{st2["spearman"]:.3f}</span> vs {st1["spearman"]:.3f}). {lt}</p></div>', unsafe_allow_html=True)
        elif pick_feat == "Variance V_i":
            st.markdown(f'<div class="explainer"><h4>Mask-Aware Patch Variance V_i</h4><p>Measures how much each patch’s relevance fluctuates across <span class="chip">K={lc["k_vars"]}</span> mildly occluded (10–30%) variants — computed <b>only over variants where patch i is visible</b>. For this image: median <span class="chip">{np.median(vmap):.4f}</span>, 90th pct <span class="chip">{np.percentile(vmap, 90):.4f}</span>, max <span class="chip">{vmap.max():.4f}</span>. C3 averages V_i over the top-20% pre-penalty R̄ patches (<span class="chip">{inst_score:.4f}</span>) as a misclassification cue.</p></div>', unsafe_allow_html=True)
        elif pick_feat == "E3: OC-WAR":
            d_rho = st3["spearman"] - st2["spearman"]
            verdict = "improved" if d_rho > 0.005 else ("decreased" if d_rho < -0.005 else "was unchanged")
            lt = f"Dice@20%: {l2['topk']['20pct']['dice']:.3f} → <span class='chip'>{l3['topk']['20pct']['dice']:.3f}</span>." if l3 else ""
            st.markdown(f'<div class="explainer"><h4>E3 — OC-WAR (λ = {lam_val:.1f})</h4><p>Computes <span class="chip">S_i = R̄_i · exp(-{lam_val:.1f}·V_i)</span>. At this λ, the most unstable patch is damped to <span class="chip">{np.exp(-lam_val*vmap.max()):.2f}×</span> its mean weight. Relative to E2, Spearman stability <b>{verdict}</b> (<span class="chip">{d_rho:+.3f}</span>). {lt} Stability and faithfulness measure different properties and must BOTH be reported: a stable map can still be unfaithful if deleting its top patches does not drop confidence.</p></div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="explainer-charcoal"><h4>C2 — Shared Frozen MAE-Decoder Inpainting</h4><p>Replaces deleted patches with texture decoded by frozen <code>ViTMAEForPreTraining</code> instead of flat boxes. Model A’s tensor is converted from (0.5, 0.5) to ImageNet space before decoding and back afterward so both models receive identical physical fills. Caveat: surrounding tissue can partially reconstruct masked lesion cues, softening deletion drops.</p></div>', unsafe_allow_html=True)

    # Row 2: After Occlusion
    sec_bar(f"03 · Progressive Occlusion Result ({lc['occ_pct']}% Patches Masked)", "Identical random patch mask applied to both models")
    oc_cols = st.columns(4)
    image_card(oc_cols[0], f"Occluded Input ({lc['occ_pct']}%)", "shared mask pattern", lc["img_occ"], cmap="gray")
    image_card(oc_cols[1], "E1 Occluded", f"ρ={st1['spearman']:.2f} · T20={st1['topk_recall']:.2f}", lc["img_occ"], upsample_map(lc["e1_occ"]), cmap=cmap_choice, alpha=alpha_val)
    image_card(oc_cols[2], "E2 Occluded", f"ρ={st2['spearman']:.2f} · T20={st2['topk_recall']:.2f}", lc["img_occ"], upsample_map(lc["oc_occ"]["orig_map"]), cmap=cmap_choice, alpha=alpha_val)
    image_card(oc_cols[3], f"E3 Occ (λ={lam_val:.1f})", f"ρ={st3['spearman']:.2f} · T20={st3['topk_recall']:.2f}", lc["img_occ"], upsample_map(e3_occ), cmap=cmap_choice, alpha=alpha_val)

    # Feature 5: Shortcut / Artifact Detector + Crop & Re-run
    sec_bar("Shortcut & Artifact Detector", "Attribution mass on scanner borders & bright caliper/text markers")
    with st.container(border=True):
        ac1, ac2, ac3, ac4 = st.columns([1.0, 1.0, 1.0, 1.2])
        art_border = ac1.slider("Border width (%)", 2, 18, 8, step=1) / 100.0
        art_bright = ac2.slider("Bright marker ≥", 0.70, 0.99, 0.90, step=0.02)
        art_thresh = ac3.slider("Flag threshold (%)", 5, 60, 25, step=5)
        art_model = ac4.selectbox("Artifact check map", ["E3: OC-WAR", "E2: Model B", "E1: Model A"])

        art_hm = upsample_map(e3_orig if "E3" in art_model else (lc["oc_orig"]["orig_map"] if "E2" in art_model else lc["e1_orig"]), 224)
        ares = score_artifact_attribution(art_hm, lc["img_raw"], border_frac=art_border, bright_thresh=art_bright, flag_threshold_pct=art_thresh)

        am1, am2, am3, am4 = st.columns(4)
        am1.metric("Border mass", f"{ares['border_pct']:.1f}%")
        am2.metric("Bright markers", f"{ares['bright_marker_pct']:.1f}%")
        am3.metric("Combined artifact", f"{ares['combined_pct']:.1f}%", f"area {ares['artifact_area_pct']:.1f}%")
        am4.metric("Shortcut Flag", "FLAGGED" if ares["flagged"] else "CLEAR", f"thr {art_thresh}%")
        if ares["flagged"]:
            st.warning(f"Artifact warning: {ares['combined_pct']:.1f}% of {art_model} attribution lies on borders/bright markers (> {art_thresh}%).")

        if st.button("Crop borders & re-run (before vs. after)", width="stretch"):
            try:
                models, dev = load_both_models(DATASET_KEY, NUM_CLASSES)
                is_a = "E1" in art_model
                mdl_a = models["model_a" if is_a else "model_b"]["model"]
                norm_a = models["model_a" if is_a else "model_b"]["norm"]
                cropped_raw = crop_borders_and_resize(lc["img_raw"], border_frac=art_border, out_size=224)
                rgb_c = Image.merge("RGB", (Image.fromarray((cropped_raw * 255).astype(np.uint8)),) * 3)
                x_c = build_transforms(224, norm_a[0], norm_a[1], False)(rgb_c).unsqueeze(0).to(dev)
                with st.spinner("Re-running on border-cropped scan..."):
                    lg_c, mp_c14, mp_c224 = compute_attribution(mdl_a, x_c, method="rollout")
                p_orig = lc["pra"] if is_a else lc["prb"]
                p_crop = torch.softmax(lg_c, -1)[0].cpu().numpy()
                rho_c = compute_stability_metrics(art_hm, mp_c224)["spearman"]
                cc1, cc2, cc3 = st.columns(3)
                image_card(cc1, "Before (with border mask)", f"pred={CLASS_NAMES[int(p_orig.argmax())]} ({p_orig.max():.2f})",
                           lc["img_raw"], art_hm, ares["masks"]["combined"].astype(np.uint8), mask_style="fill", cmap=cmap_choice, alpha=alpha_val)
                image_card(cc2, "After Crop & Re-run", f"pred={CLASS_NAMES[int(p_crop.argmax())]} ({p_crop.max():.2f})",
                           cropped_raw, mp_c224, cmap=cmap_choice, alpha=alpha_val)
                d_c = mp_c224 - art_hm
                lm_c = max(0.05, float(np.abs(d_c).max()))
                image_card(cc3, "After − Before Diff", f"Spearman ρ={rho_c:.3f}", d_c, cmap="RdBu_r", vlim=(-lm_c, lm_c), cbar=True)
            except Exception as exc:
                st.error(f"Crop & re-run failed: {exc}")

    # Feature 2: Cached Deletion / Insertion Faithfulness (k=0..100 step 5)
    sec_bar("04 · Faithfulness Curves (Deletion / Insertion, step 5%)", "AOPC and AUC per method and model")
    with st.container(border=True):
        fc1, fc2 = st.columns([1.2, 2.0])
        del_fill = fc1.radio("Deletion fill", ["mean", "blur"], horizontal=True)
        run_faith = fc2.button("Run faithfulness (k=0..100%, step 5%)", width="stretch")
        f_key = (st.session_state.get("lc_key"), round(lam_val, 2), del_fill)
        if run_faith:
            try:
                models, dev = load_both_models(DATASET_KEY, NUM_CLASSES)
                ma_f, mb_f = models["model_a"]["model"], models["model_b"]["model"]
                tca, tcb = int(lc["pra"].argmax()), int(lc["prb"].argmax())
                specs = [
                    ("E1 (Model A)", ma_f, lc["xa"].to(dev), lc["e1_orig"], tca),
                    ("E2 (Model B)", mb_f, lc["xb"].to(dev), lc["oc_orig"]["orig_map"], tcb),
                    (f"E3 OC-WAR (λ={lam_val:.1f})", mb_f, lc["xb"].to(dev), e3_orig, tcb),
                ]
                with st.spinner("Computing k=0..100% deletion & insertion curves (step 5%)..."):
                    f_out = {
                        nm: run_faithfulness_eval(mdl, xin, mp, tc, del_fill=del_fill, ins_fill="blur", step_pct=5, chunk_size=11)
                        for nm, mdl, xin, mp, tc in specs
                    }
                st.session_state["faith_cache"] = {"key": f_key, "data": f_out}
            except Exception as exc:
                st.error(f"Faithfulness evaluation failed: {exc}")
        f_cache = st.session_state.get("faith_cache")
        if f_cache and f_cache["key"] == f_key:
            fdata = f_cache["data"]
            g1, g2 = st.columns(2)
            pal = ["#1f2937", "#6b7280", "#991b1b"]
            for col, (ck, ttl) in zip((g1, g2), [("del_curve", f"Deletion ({del_fill} fill) — lower AUC better"), ("ins_curve", "Insertion (blur fill) — higher AUC better")]):
                fig, ax = plt.subplots(figsize=(5.0, 2.7), facecolor="#ffffff")
                for (nm, res), color in zip(fdata.items(), pal):
                    ax.plot(res["pcts"], res[ck], marker="o", markersize=3, linewidth=1.8, color=color, label=nm)
                ax.set_title(ttl, fontsize=9.2, fontweight="bold", color="#111827")
                ax.set_xlabel("Patches (%)", fontsize=8, color="#4b5563")
                ax.set_ylabel("Target class prob.", fontsize=8, color="#4b5563")
                ax.set_ylim(-0.02, 1.02); ax.grid(alpha=0.3)
                ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
                ax.legend(frameon=False, fontsize=7.5)
                plt.tight_layout(pad=0.3)
                col.pyplot(fig, width="stretch"); plt.close(fig)
            rows = [{"Method": nm, "Del AUC ↓": round(r["del_auc"], 4), "Del AOPC ↑": round(r["del_aopc"], 4),
                     "Ins AUC ↑": round(r["ins_auc"], 4), "Ins AOPC ↑": round(r["ins_aopc"], 4)} for nm, r in fdata.items()]
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        else:
            st.caption("Click 'Run faithfulness' to compute cached AOPC & AUC curves (reuses batched inference).")

    # Feature 8: MAE Reconstruction-Error Map vs. OC-WAR Variance V_i
    sec_bar("MAE Reconstruction-Error Uncertainty vs. Variance V_i", "Reconstructs masked patches at chosen occlusion % and correlates with V_i")
    with st.container(border=True):
        if st.button("Compute MAE reconstruction-error map", width="stretch"):
            if lc["occ_pct"] == 0:
                st.warning("Set Occlusion % above 0% first so there are masked patches to reconstruct.")
            else:
                try:
                    inp = load_inpainter()
                    with st.spinner("Decoding masked patches & computing per-patch MSE..."):
                        re_out = compute_mae_recon_error_map(
                            inpainter=inp,
                            x_src=lc["xa"],
                            keep_mask_14x14=lc["vis_14"],
                            src_mean=lc["na"][0],
                            src_std=lc["na"][1],
                            var_map_14x14=lc["oc_orig"]["var_map"],
                        )
                    st.session_state["recon_err_cache"] = {"key": st.session_state.get("lc_key"), "res": re_out}
                except Exception as exc:
                    st.error(f"Reconstruction-error computation failed: {exc}")

        rec_c = st.session_state.get("recon_err_cache")
        if rec_c and rec_c["key"] == st.session_state.get("lc_key"):
            rr = rec_c["res"]
            rc1, rc2, rc3, rc4 = st.columns(4)
            image_card(rc1, "MAE Reconstruction", f"masked MSE={rr['mean_masked_mse']:.4f}", rr["raw_recon"], cmap="gray")
            image_card(rc2, "Recon Error Map", "per-patch MSE (norm)", upsample_map(rr["err_norm_14"], 224), cmap="inferno", cbar=True)
            image_card(rc3, "OC-WAR Variance V_i", "mask-aware variance", upsample_map(lc["oc_orig"]["var_map"], 224), cmap="inferno", cbar=True)
            image_card(rc4, "Error Overlay on Scan", f"ρ(mask)={rr['spearman_masked']:.2f}", lc["img_raw"], upsample_map(rr["err_norm_14"], 224), cmap="magma", alpha=alpha_val)
            st.caption(
                f"Correlation with V_i — All 196 patches: Spearman ρ={rr['spearman_all']:.3f}, Pearson r={rr['pearson_all']:.3f}  |  "
                f"Masked patches only: Spearman ρ={rr['spearman_masked']:.3f}, Pearson r={rr['pearson_masked']:.3f}"
            )
        else:
            st.caption("Click the button above to compare MAE reconstruction error directly against OC-WAR variance V_i.")

    # Feature 9: Class-Switching View + One-Click PDF Report Export
    sec_bar("Class-Switching Attribution View & PDF Report", "Compare class-conditional maps for every class and export a PDF")
    with st.container(border=True):
        cs1, cs2, cs3 = st.columns([1.1, 1.1, 1.4])
        cs_model = cs1.selectbox("Class-switch model", ["Model B (MAE)", "Model A (Supervised)"])
        cs_meth = cs2.selectbox("Class-conditional method", ["gradcam", "grad_rollout"])
        if cs3.button("Generate maps for all classes", width="stretch"):
            try:
                models, dev = load_both_models(DATASET_KEY, NUM_CLASSES)
                mdl_cs = models["model_b" if "Model B" in cs_model else "model_a"]["model"]
                x_cs = (lc["xb"] if "Model B" in cs_model else lc["xa"]).unsqueeze(0).to(dev)
                with st.spinner(f"Running {cs_meth} for all {len(CLASS_NAMES)} classes..."):
                    cs_maps = compute_all_class_attributions(mdl_cs, x_cs, CLASS_NAMES, method=cs_meth)
                st.session_state["cs_cache"] = {"key": (st.session_state.get("lc_key"), cs_model, cs_meth), "maps": cs_maps}
            except Exception as exc:
                st.error(f"Class-switching failed: {exc}")
        cs_c = st.session_state.get("cs_cache")
        if cs_c and cs_c["key"] == (st.session_state.get("lc_key"), cs_model, cs_meth):
            csc = st.columns(len(CLASS_NAMES))
            for col, cn in zip(csc, CLASS_NAMES):
                pr_vec = lc["prb"] if "Model B" in cs_model else lc["pra"]
                p_idx = CLASS_NAMES.index(cn)
                image_card(col, f"Target: {cn}", f"p={pr_vec[p_idx]:.3f}", lc["img_raw"], cs_c["maps"][cn],
                           gt_ov, mask_style, cmap_choice, alpha_val)

        # One-click PDF report
        pdf_png = export_figure_png(lc, e3_orig, e3_occ, lam_val, cmap_choice, alpha_val, mask_style)
        pdf_settings = {
            "dataset": DATASET_KEY, "weights": f"{tier_a}/{tier_b}",
            "occ_pct": lc["occ_pct"], "K": lc["k_vars"], "lambda": f"{lam_val:.1f}", "seed": lc["seed"],
        }
        pdf_rows = [
            {"Method": "E1 (Model A)", "Spearman": f"{st1['spearman']:.3f}", "Top20": f"{st1['topk_recall']:.2f}", "Dice20": f"{l1['topk']['20pct']['dice']:.3f}" if l1 else "N/A"},
            {"Method": "E2 (Model B)", "Spearman": f"{st2['spearman']:.3f}", "Top20": f"{st2['topk_recall']:.2f}", "Dice20": f"{l2['topk']['20pct']['dice']:.3f}" if l2 else "N/A"},
            {"Method": f"E3 (OC-WAR λ={lam_val:.1f})", "Spearman": f"{st3['spearman']:.3f}", "Top20": f"{st3['topk_recall']:.2f}", "Dice20": f"{l3['topk']['20pct']['dice']:.3f}" if l3 else "N/A"},
        ]
        st.download_button(
            "Download One-Click PDF Report",
            data=build_pdf_report(lc["sample_id"], pdf_settings, pdf_rows, pdf_png),
            file_name=f"report_{lc['sample_id'].replace('/', '_').replace(' ', '')}.pdf",
            mime="application/pdf",
            width="stretch",
        )

    # Live C2 Comparison
    if run_c2 or "c2_cache" in st.session_state:
        if run_c2 and lc["occ_pct"] > 0:
            inp = load_inpainter()
            xa_cpu, na, km = lc["xa"], lc["na"], lc["vis_14"]
            kpx = torch.from_numpy(km).repeat_interleave(16, 0).repeat_interleave(16, 1).unsqueeze(0).expand(3, -1, -1)
            with st.spinner("Inpainting occluded patches with frozen MAE decoder..."):
                xm = torch.where(kpx, xa_cpu, make_fill_baseline(xa_cpu, "mean"))
                xb_ = torch.where(kpx, xa_cpu, make_fill_baseline(xa_cpu, "blur"))
                xmae = inp.inpaint_single(xa_cpu, km, src_mean=na[0], src_std=na[1])
            st.session_state["c2_cache"] = {
                "mean": denorm_gray(xm, na[0], na[1]),
                "blur": denorm_gray(xb_, na[0], na[1]),
                "mae": denorm_gray(xmae, na[0], na[1]),
            }
        elif run_c2 and lc["occ_pct"] == 0:
            st.warning("Set Occlusion % above 0% to visualize C2 fills.")
        if "c2_cache" in st.session_state:
            sec_bar(f"04 · C2 Fill Strategy Comparison ({lc['occ_pct']}% Masked)", "Mean vs. Gaussian Blur vs. Shared Frozen MAE Decoder")
            hid = ~np.repeat(np.repeat(lc["vis_14"], 16, axis=0), 16, axis=1)
            fc = st.columns(4)
            for col, (arr, t) in zip(fc, [
                (lc["img_raw"], "Original"),
                (st.session_state["c2_cache"]["mean"], "1. Mean Fill"),
                (st.session_state["c2_cache"]["blur"], "2. Blur Fill"),
                (st.session_state["c2_cache"]["mae"], "3. MAE Inpaint"),
            ]):
                sub = "reference" if t == "Original" else f"masked L1={float(np.abs(arr[hid]-lc['img_raw'][hid]).mean()):.3f}"
                image_card(col, t, sub, arr, cmap="gray")


# =====================================================================
# TAB 2: COMPARISON & DIFF
# =====================================================================
with tabs[1]:
    if "lc" not in st.session_state or st.session_state.get("lc_key", (None,))[0] != DATASET_KEY:
        st.info("Load or upload an ultrasound image in the Workbench tab first.")
    else:
        lc = st.session_state["lc"]
        e2_map = lc["oc_orig"]["orig_map"]
        mean_map = lc["oc_orig"]["mean_only_map"]
        e3_map = apply_variance_penalty(lc["oc_orig"]["r_bar_raw"], lc["oc_orig"]["var_map"], lam=lam_val, normalize=True)
        diff_map = upsample_map(e3_map) - upsample_map(e2_map)
        lim = max(0.05, float(np.abs(diff_map).max()))

        sec_bar("OC-WAR Ablation & Signed Difference Map (E3 − E2)", f"Sample: {lc['sample_id']} · live λ={lam_val:.1f}")
        dc = st.columns(4)
        image_card(dc[0], "E2: Orig Rollout", "single forward pass", lc["img_raw"], upsample_map(e2_map), cmap=cmap_choice, alpha=alpha_val)
        image_card(dc[1], "Ablation: Mean (λ=0)", "no variance penalty", lc["img_raw"], upsample_map(mean_map), cmap=cmap_choice, alpha=alpha_val)
        image_card(dc[2], f"E3: OC-WAR (λ={lam_val:.1f})", "with exp(-λV) penalty", lc["img_raw"], upsample_map(e3_map), cmap=cmap_choice, alpha=alpha_val)
        image_card(dc[3], "Signed Diff (E3 − E2)", "blue=suppressed · red=elevated", diff_map, cmap="RdBu_r", vlim=(-lim, lim), cbar=True)

        sec_bar("Prediction Shift & Per-Image Occlusion Sweep", "Contrast prediction consistency vs. explanation stability")
        cl, cr = st.columns([1.25, 1.0])
        with cl:
            with st.container(border=True):
                pf = prob_shift_fig(lc["pra"], lc["pra_o"], lc["prb"], lc["prb_o"], lc["occ_pct"])
                st.pyplot(pf, width="stretch"); plt.close(pf)
        with cr:
            with st.container(border=True):
                st.markdown('<p class="panel-head">Live Occlusion Curve (This Image)</p><p class="panel-sub">Sweeps 0%, 20%, 40%, 60%, 70% masking</p>', unsafe_allow_html=True)
                if st.button("Compute Sweep Curve (~4s on CPU)", width="stretch"):
                    models, _ = load_both_models(DATASET_KEY, NUM_CLASSES)
                    ma, mb = models["model_a"]["model"], models["model_b"]["model"]
                    lvls = [0.0, 0.2, 0.4, 0.6, 0.7]
                    r_e1, r_e2 = [], []
                    with st.spinner("Running 5 occlusion levels..."):
                        for p in lvls:
                            if p == 0.0:
                                r_e1.append(1.0); r_e2.append(1.0)
                            else:
                                vm = sample_patch_masks(1, 14, (p, p), rng=np.random.default_rng(lc["seed"] + int(p * 100)))
                                xo_a = apply_patch_mask_to_tensor(lc["xa"].to(next(ma.parameters()).device), vm, 16, 0.0)[0]
                                xo_b = apply_patch_mask_to_tensor(lc["xb"].to(next(mb.parameters()).device), vm, 16, 0.0)[0]
                                with torch.no_grad():
                                    _, ra = attention_rollout(ma, xo_a.unsqueeze(0), True)
                                    _, rb = attention_rollout(mb, xo_b.unsqueeze(0), True)
                                r_e1.append(compute_stability_metrics(lc["e1_orig"], ra[0].cpu().numpy())["spearman"])
                                r_e2.append(compute_stability_metrics(e2_map, rb[0].cpu().numpy())["spearman"])
                    st.session_state["curve_cache"] = {"lvls": [int(p * 100) for p in lvls], "e1": r_e1, "e2": r_e2}
                if "curve_cache" in st.session_state:
                    cc = st.session_state["curve_cache"]
                    fig, ax = plt.subplots(figsize=(4.4, 2.2), facecolor="#ffffff")
                    ax.plot(cc["lvls"], cc["e1"], marker="o", color="#1f2937", linewidth=2, label="E1: Model A")
                    ax.plot(cc["lvls"], cc["e2"], marker="s", color="#991b1b", linewidth=2, label="E2: Model B")
                    ax.set_xlabel("Occluded patches (%)", fontsize=8, color="#4b5563")
                    ax.set_ylabel("Spearman ρ", fontsize=8, color="#4b5563")
                    ax.set_ylim(-0.3, 1.05); ax.grid(alpha=0.3)
                    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
                    ax.legend(frameon=False, fontsize=8)
                    plt.tight_layout(pad=0.3)
                    st.pyplot(fig, width="stretch"); plt.close(fig)
                else:
                    st.caption("Click the button above to plot live stability decay for this image.")



        sec_bar("Method Agreement Matrix (All Pairs)", "Spearman ρ · Top-20% IoU · SSIM across models & methods")
        with st.container(border=True):
            ag_btn = st.button("Compute agreement matrix (Model A & B × 3 methods + OC-WAR)", width="stretch")
            ag_key = (st.session_state.get("lc_key"), round(lam_val, 2))
            if ag_btn:
                try:
                    models, dev = load_both_models(DATASET_KEY, NUM_CLASSES)
                    ma_g, mb_g = models["model_a"]["model"], models["model_b"]["model"]
                    xa_g, xb_g = lc["xa"].unsqueeze(0).to(dev), lc["xb"].unsqueeze(0).to(dev)
                    with st.spinner("Computing 7 attribution maps & pairwise matrices..."):
                        maps_224 = {
                            "A: Rollout": compute_attribution(ma_g, xa_g, "rollout")[2],
                            "A: GradRoll": compute_attribution(ma_g, xa_g, "grad_rollout")[2],
                            "A: GradCAM": compute_attribution(ma_g, xa_g, "gradcam")[2],
                            "B: Rollout": compute_attribution(mb_g, xb_g, "rollout")[2],
                            "B: GradRoll": compute_attribution(mb_g, xb_g, "grad_rollout")[2],
                            "B: GradCAM": compute_attribution(mb_g, xb_g, "gradcam")[2],
                            "B: OC-WAR": upsample_map(e3_map, 224),
                        }
                        names, mats = compute_agreement_matrices(maps_224, top_k_frac=0.20)
                    st.session_state["ag_cache"] = {"key": ag_key, "names": names, "mats": mats}
                except Exception as exc:
                    st.error(f"Agreement computation failed: {exc}")

            ag_cache = st.session_state.get("ag_cache")
            if ag_cache and ag_cache["key"] == ag_key:
                names, mats = ag_cache["names"], ag_cache["mats"]
                cols_ag = st.columns(3)
                specs_ag = [
                    ("spearman", "Spearman Correlation", "RdBu_r", -1.0, 1.0),
                    ("topk_iou", "Top-20% Region IoU", "Reds", 0.0, 1.0),
                    ("ssim", "SSIM", "Reds", 0.0, 1.0),
                ]
                for col, (mk, ttl, cm, vmin, vmax) in zip(cols_ag, specs_ag):
                    mat = mats[mk]
                    fig, ax = plt.subplots(figsize=(4.4, 3.8), facecolor="#ffffff")
                    im = ax.imshow(mat, cmap=cm, vmin=vmin, vmax=vmax)
                    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=45, ha="right", fontsize=6.8)
                    ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=6.8)
                    for i in range(len(names)):
                        for j in range(len(names)):
                            val = mat[i, j]
                            if np.isfinite(val):
                                tc = "white" if (val > 0.65 or val < -0.5) else "#111827"
                                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=5.8, color=tc)
                    ax.set_title(ttl, fontsize=9.2, fontweight="bold", color="#111827", pad=8)
                    fig.colorbar(im, ax=ax, fraction=0.042, pad=0.03)
                    plt.tight_layout(pad=0.3)
                    col.pyplot(fig, width="stretch"); plt.close(fig)
            else:
                st.caption("Click the button above to compare every pair of methods and models.")


        sec_bar("Head-Level Analysis & Ablation (12×12 Heads)", "Entropy/Gini concentration sweep + zero-ablation activation patching")
        with st.container(border=True):
            hc1, hc2, hc3 = st.columns([1.1, 1.0, 1.4])
            h_model_name = hc1.selectbox("Inspect model", ["Model B (MAE)", "Model A (Supervised)"])
            h_metric = hc2.radio("Concentration metric", ["entropy", "gini"], horizontal=True)
            run_heads = hc3.button("Sweep 12×12 heads", width="stretch")
            h_key = (st.session_state.get("lc_key"), h_model_name, h_metric)
            if run_heads:
                try:
                    models, dev = load_both_models(DATASET_KEY, NUM_CLASSES)
                    mdl_h = models["model_b" if "Model B" in h_model_name else "model_a"]["model"]
                    x_h = (lc["xb"] if "Model B" in h_model_name else lc["xa"]).unsqueeze(0).to(dev)
                    with st.spinner("Scoring all 144 CLS-to-patch attention heads..."):
                        h_res = score_all_heads(mdl_h, x_h, metric=h_metric, top_k=5)
                    st.session_state["head_cache"] = {"key": h_key, "res": h_res}
                except Exception as exc:
                    st.error(f"Head sweep failed: {exc}")

            h_cache = st.session_state.get("head_cache")
            if h_cache and h_cache["key"] == h_key:
                hr = h_cache["res"]
                hm_col, th_col = st.columns([1.15, 2.0])
                with hm_col:
                    fig, ax = plt.subplots(figsize=(4.0, 3.6), facecolor="#ffffff")
                    cm_h = "inferno_r" if h_metric == "entropy" else "inferno"
                    im = ax.imshow(hr["score_matrix"], cmap=cm_h)
                    ax.set_xlabel("Head (0..11)", fontsize=8); ax.set_ylabel("Layer (0..11)", fontsize=8)
                    ax.set_title(f"12×12 {h_metric.capitalize()} Map", fontsize=9.2, fontweight="bold")
                    fig.colorbar(im, ax=ax, fraction=0.044, pad=0.03)
                    plt.tight_layout(pad=0.3)
                    st.pyplot(fig, width="stretch"); plt.close(fig)
                with th_col:
                    st.caption("Top 5 most concentrated heads (candidates for sink/artifact behavior):")
                    tcols = st.columns(5)
                    for col, th in zip(tcols, hr["top_heads"]):
                        image_card(col, f"L{th['layer']}·H{th['head']}", f"{h_metric}={th['score']:.3f}",
                                   lc["img_raw"], upsample_map(th["map_14"]), cmap=cmap_choice, alpha=alpha_val)

                # Head-ablation toggle
                choices = [f"L{t['layer']}:H{t['head']}" for t in hr["top_heads"]]
                sel_ablate = st.multiselect("Zero out (ablate) selected heads", choices, default=[])
                if sel_ablate and st.button("Run head ablation / patching", width="stretch"):
                    try:
                        models, dev = load_both_models(DATASET_KEY, NUM_CLASSES)
                        mdl_h = models["model_b" if "Model B" in h_model_name else "model_a"]["model"]
                        x_h = (lc["xb"] if "Model B" in h_model_name else lc["xa"]).unsqueeze(0).to(dev)
                        pairs = [(int(s.split(":")[0][1:]), int(s.split(":")[1][1:])) for s in sel_ablate]
                        with st.spinner(f"Patching {len(pairs)} head(s) to zero..."):
                            lg_0, mp_0 = run_with_head_ablation(mdl_h, x_h, [])
                            lg_1, mp_1 = run_with_head_ablation(mdl_h, x_h, pairs)
                        p0 = torch.softmax(lg_0, -1)[0].cpu().numpy()
                        p1 = torch.softmax(lg_1, -1)[0].cpu().numpy()
                        rho_ab = compute_stability_metrics(mp_0, mp_1)["spearman"]
                        ab1, ab2, ab3 = st.columns([1.0, 1.0, 1.2])
                        image_card(ab1, "Original Rollout", f"pred={CLASS_NAMES[int(p0.argmax())]} ({p0.max():.2f})", lc["img_raw"], upsample_map(mp_0), cmap=cmap_choice, alpha=alpha_val)
                        image_card(ab2, f"Ablated ({len(pairs)} head(s))", f"pred={CLASS_NAMES[int(p1.argmax())]} ({p1.max():.2f})", lc["img_raw"], upsample_map(mp_1), cmap=cmap_choice, alpha=alpha_val)
                        diff_ab = upsample_map(mp_1) - upsample_map(mp_0)
                        lm_ab = max(0.05, float(np.abs(diff_ab).max()))
                        image_card(ab3, "Rollout Shift", f"Spearman ρ={rho_ab:.3f}", diff_ab, cmap="RdBu_r", vlim=(-lm_ab, lm_ab), cbar=True)
                    except Exception as exc:
                        st.error(f"Head ablation failed: {exc}")
            else:
                st.caption("Click 'Sweep 12×12 heads' to identify the most concentrated heads and test ablating them.")

# =====================================================================
# TAB 3: BUSI DATA AUDIT
# =====================================================================
with tabs[2]:
    if not MANIFEST_CSV.exists():
        cmd = "python run_data_prep.py" if DATASET_KEY == "busi" else "python run_brain_prep.py --zip /path/to/brain_mri.zip"
        st.info(f"{SPEC.display_name} manifest not built yet. Run `{cmd}`.")
    else:
        df = pd.read_csv(MANIFEST_CSV)
        kc = st.columns(4)
        kc[0].markdown(kpi_html("Total Images", str(len(df)), " · ".join(f"{c} {int((df['label_name']==c).sum())}" for c in CLASS_NAMES), "#1f2937"), unsafe_allow_html=True)
        kc[1].markdown(kpi_html("Unique Dup Groups", str(int(df["dup_group_id"].nunique())), "sha256 + pHash ≤ 6", "#4b5563"), unsafe_allow_html=True)
        kc[2].markdown(kpi_html("Multi-Mask Merged", str(int((df["num_masks"] >= 2).sum())), "union of _mask / _1 / _2", "#991b1b"), unsafe_allow_html=True)
        kc[3].markdown(kpi_html("Label Conflicts", str(int(df.loc[df["has_label_conflict"], "dup_group_id"].nunique())), f"{int(df['has_label_conflict'].sum())} flagged images", "#b91c1c"), unsafe_allow_html=True)

        sec_bar("Split Composition & Conflicting-Label Audit", "Zero duplicate leakage verified via StratifiedGroupKFold")
        cl, cr = st.columns(2)
        with cl:
            with st.container(border=True):
                st.markdown('<p class="panel-head">Split × Class Counts</p>', unsafe_allow_html=True)
                st.dataframe(pd.crosstab(df["split"], df["label_name"], margins=True), width="stretch")
        with cr:
            with st.container(border=True):
                st.markdown('<p class="panel-head">Conflicting-Label Duplicate Groups</p>', unsafe_allow_html=True)
                conf = df[df["has_label_conflict"]].sort_values(["dup_group_id", "sample_id"])
                st.dataframe(conf[["dup_group_id", "sample_id", "label_name", "split"]], width="stretch", hide_index=True, height=180)

        if busi_root is not None and df["has_nonempty_mask"].any():
            multi = df[df["num_masks"] >= 2] if (df["num_masks"] >= 2).any() else df[df["has_nonempty_mask"]].head(40)
            sec_bar("Mask Overlay Verification", f"{int(df['has_nonempty_mask'].sum())} images include segmentation masks")
            with st.container(border=True):
                mpick = st.selectbox("Select multi-mask image", multi["sample_id"].tolist())
                mrow = multi[multi["sample_id"] == mpick].iloc[0]
                im = np.asarray(Image.open(busi_root / mrow["image_rel_path"]).convert("L"), dtype=np.float32) / 255.0
                mps = [busi_root / p for p in json.loads(mrow["mask_rel_paths"])]
                merged = load_merged_mask(mps, expected_hw=im.shape).astype(np.float32)
                mc = st.columns(3)
                image_card(mc[0], mpick, f"{mrow['num_masks']} masks", im, cmap="gray")
                image_card(mc[1], "Merged Binary Mask", f"area={mrow['mask_area_frac']*100:.1f}%", merged, cmap="gray")
                image_card(mc[2], "Contour Overlay", "eval-only boundary", im, mask=merged, mask_style="contour", cmap="gray")


# =====================================================================
# TAB 4: BENCHMARK RESULTS
# =====================================================================
with tabs[3]:
    _bm_dir = (PROJECT_ROOT / "results") if (PROJECT_ROOT / "results" / "benchmark.json").exists() else (
        (PROJECT_ROOT / "results_smoke") if (PROJECT_ROOT / "results_smoke" / "benchmark.json").exists() else None
    )
    if _bm_dir is not None:
        sec_bar("Statistical Multi-Seed Benchmark (E1 / E2 / E3)", "Mean ± std, 95% bootstrap CI (1000 resamples), paired Wilcoxon tests")
        with st.container(border=True):
            _bm = json.loads((_bm_dir / "benchmark.json").read_text(encoding="utf-8"))
            if _bm.get("is_smoke_test"):
                st.warning("SMOKE-TEST BENCHMARK ONLY (results_smoke/). Run `python benchmark.py` after training real checkpoints.")
            _brows = []
            for mk in ("E1", "E2", "E3"):
                sd = _bm["summary"][mk]
                _brows.append({
                    "Method": mk,
                    "Spearman ρ (mean±std)": f"{sd['spearman']['mean']:.3f} ± {sd['spearman']['std']:.3f}",
                    "Spearman 95% CI": f"[{sd['spearman']['ci_lo']:.3f}, {sd['spearman']['ci_hi']:.3f}]",
                    "T20 Overlap": f"{sd['topk_recall']['mean']:.3f} ± {sd['topk_recall']['std']:.3f}",
                    "Artifact %": f"{sd['artifact_pct']['mean']:.1f}%",
                    "Del AUC ↓": f"{sd['del_auc']['mean']:.3f}" if np.isfinite(sd['del_auc']['mean']) else "N/A",
                    "Del AOPC ↑": f"{sd['del_aopc']['mean']:.3f}" if np.isfinite(sd['del_aopc']['mean']) else "N/A",
                })
            st.dataframe(pd.DataFrame(_brows), width="stretch", hide_index=True)
            _crows = []
            for cname, cd in _bm["comparisons"].items():
                for mname in ("spearman", "topk_recall"):
                    d = cd[mname]
                    _crows.append({
                        "Comparison": cname, "Metric": mname,
                        "Mean Diff [95% CI]": f"{d['diff_ci']['estimate']:+.3f} [{d['diff_ci']['ci_lo']:+.3f}, {d['diff_ci']['ci_hi']:+.3f}]",
                        "Wilcoxon p": f"{d['wilcoxon']['p_value']:.4f}",
                        "Verdict": d["verdict"],
                    })
            st.dataframe(pd.DataFrame(_crows), width="stretch", hide_index=True)
            if _bm.get("conclusion"):
                st.info(_bm["conclusion"])
            _bcsv = _bm_dir / "benchmark.csv"
            if _bcsv.exists():
                _bdf = pd.read_csv(_bcsv)
                bp1, bp2 = st.columns(2)
                for col, mcol, ttl in [(bp1, "spearman", "Stability Distribution (Spearman ρ)"), (bp2, "topk_recall", "Top-20% Overlap Distribution (T20)")]:
                    fig, ax = plt.subplots(figsize=(4.8, 2.8), facecolor="#ffffff")
                    groups = [_bdf.loc[_bdf["method"] == m, mcol].dropna().to_numpy() for m in ("E1", "E2", "E3")]
                    ax.boxplot(groups, tick_labels=["E1", "E2", "E3"], patch_artist=True,
                               boxprops=dict(facecolor="#fef2f2", edgecolor="#991b1b"),
                               medianprops=dict(color="#111827", linewidth=2))
                    ax.set_title(ttl, fontsize=9.2, fontweight="bold")
                    ax.grid(axis="y", alpha=0.3)
                    plt.tight_layout(pad=0.3)
                    col.pyplot(fig, width="stretch"); plt.close(fig)
    else:
        st.info("No `results/benchmark.json` found yet. Run `python benchmark.py` after training real checkpoints.")
    opts = []
    if (REAL_RES_DIR / "summary.json").exists():
        opts.append(("Full Test Results (outputs/results)", REAL_RES_DIR))
    if (SMOKE_RES_DIR / "summary.json").exists():
        opts.append(("Smoke-Test Preview (pipeline check ONLY)", SMOKE_RES_DIR))

    if not opts:
        st.info(f"Run `run_finetune.py --dataset {DATASET_KEY}` and `run_experiments.py --dataset {DATASET_KEY}` on Colab T4 to populate `{REAL_RES_DIR}`.")
    else:
        choice = st.radio("Artifact source", [o[0] for o in opts], horizontal=True)
        rdir = dict(opts)[choice]
        if "Smoke-Test" in choice:
            st.warning("SMOKE-TEST PREVIEW ONLY (4 val / 6 test, 1 epoch). Do not cite as final metrics.")
        s = json.loads((rdir / "summary.json").read_text(encoding="utf-8"))
        fdir = rdir / "figures"

        sec_bar("Generated Evaluation Figures", "Auto-loaded from summary.json")
        for fn, cap in [
            ("fig_progressive_occlusion.png", "Progressive Occlusion: Explanation Consistency vs. Prediction Consistency"),
            ("fig_localization_curves.png", "Lesion Localization (Threshold Sweep + Top-20% Dice & Pointing Game)"),
            ("fig_deletion_insertion_c2.png", "C2: Deletion & Insertion Across 3 Fills (mean, blur, frozen MAE inpainting)"),
            ("fig_qualitative_grid.png", "Qualitative Grid: Original vs. 40% Occluded Heatmaps"),
            ("fig_c3_error_roc.png", "C3: Instability as Misclassification Detector (ROC)"),
        ]:
            fp = fdir / fn
            if fp.exists():
                with st.container(border=True):
                    st.image(str(fp), caption=cap, width="stretch")

        sec_bar("C2 Faithfulness AUCs & Fill Rankings", "Lower deletion AUC & higher insertion AUC are better")
        for fill, fdict in s["faithfulness_c2"].items():
            with st.container(border=True):
                st.markdown(f"**Fill: `{fill}`** · Del ranking: `{' > '.join(fdict['ranking_del_lower_better'])}`")
                rows = [{"Method": METHOD_LABELS.get(m, m), "Del AUC ↓ [95% CI]": fmt_ci(fdict["aucs"][m]["deletion_auc"]),
                         "Ins AUC ↑ [95% CI]": fmt_ci(fdict["aucs"][m]["insertion_auc"])} for m in fdict["aucs"]]
                st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

        sec_bar("Paired Wilcoxon Signed-Rank Tests", "Two-sided paired comparisons")
        with st.container(border=True):
            wrows = [{"Metric": mk, "Comparison": ck, "N": cv["n"], "Mean Diff": round(cv["mean_diff"], 4), "p-value": round(cv["p_value"], 4)}
                     for mk, comps in s["wilcoxon"].items() for ck, cv in comps.items()]
            st.dataframe(pd.DataFrame(wrows), width="stretch", hide_index=True)

    sec_bar("Calibration (ECE) & Batch Test Benchmark", "Evaluate all methods across test split with CSV export")
    with st.container(border=True):
        if not MANIFEST_CSV.exists() or busi_root is None:
            st.info("Download the active dataset locally to run batch ECE calibration & CSV benchmarking.")
        else:
            bc1, bc2 = st.columns([1.2, 2.0])
            b_limit = bc1.number_input("Max test images (CPU-friendly)", min_value=2, max_value=500, value=6)
            if bc2.button("Run batch benchmark + ECE", width="stretch"):
                try:
                    models, dev = load_both_models(DATASET_KEY, NUM_CLASSES)
                    ma_b, na_b = models["model_a"]["model"], models["model_a"]["norm"]
                    mb_b, nb_b = models["model_b"]["model"], models["model_b"]["norm"]
                    tdf = pd.read_csv(MANIFEST_CSV)
                    tdf = tdf[tdf["split"] == "test"].head(int(b_limit)).reset_index(drop=True)
                    dsa = BUSIDataset(tdf, busi_root, transform=build_transforms(224, na_b[0], na_b[1], False), return_mask=True, split_name="test")
                    dsb = BUSIDataset(tdf, busi_root, transform=build_transforms(224, nb_b[0], nb_b[1], False), return_mask=True, split_name="test")
                    with st.spinner(f"Benchmarking all methods on {len(tdf)} test images..."):
                        pa_list, pb_list, yt_list = [], [], []
                        for idx_t in range(len(tdf)):
                            with torch.no_grad():
                                pa_list.append(torch.softmax(ma_b(dsa[idx_t]["image"].unsqueeze(0).to(dev)), -1)[0].cpu().numpy())
                                pb_list.append(torch.softmax(mb_b(dsb[idx_t]["image"].unsqueeze(0).to(dev)), -1)[0].cpu().numpy())
                            yt_list.append(int(tdf.at[idx_t, "label"]))
                        ece_a = compute_ece(yt_list, np.asarray(pa_list))
                        ece_b = compute_ece(yt_list, np.asarray(pb_list))
                        bm = run_batch_benchmark(ma_b, mb_b, dsa, dsb, dev, max_images=int(b_limit), occ_frac=0.40, ocwar_k=3, lam=lam_val, seed=42)
                    st.session_state["batch_cache"] = {"ece_a": ece_a["ece"], "ece_b": ece_b["ece"], "n": len(tdf), "summary": bm["summary"], "per_image": bm["per_image"]}
                except Exception as exc:
                    st.error(f"Batch benchmark failed: {exc}")

            bc = st.session_state.get("batch_cache")
            if bc:
                em1, em2, em3 = st.columns(3)
                em1.metric("Model A ECE ↓", f"{bc['ece_a']:.4f}")
                em2.metric("Model B ECE ↓", f"{bc['ece_b']:.4f}")
                em3.metric("Test images evaluated", str(bc["n"]))
                st.dataframe(bc["summary"], width="stretch", hide_index=True)
                st.download_button(
                    "Export Batch Results CSV",
                    data=bc["per_image"].to_csv(index=False).encode("utf-8"),
                    file_name=f"{DATASET_KEY}_batch_benchmark.csv",
                    mime="text/csv",
                    width="stretch",
                )

