"""MAE-XAI Clinical Research Platform — Interactive Red & White Streamlit App."""
from __future__ import annotations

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
from src.rollout import attention_rollout, upsample_map
from src.utils import get_device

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


def _resolve_ckpt(ckpt_root: Path, kind: str) -> Tuple[Optional[Path], str]:
    full_p = ckpt_root / kind / "best.pt"
    smoke_p = ckpt_root / f"{kind}_smoke" / "best.pt"
    if full_p.exists():
        return full_p, "full"
    if smoke_p.exists():
        return smoke_p, "smoke"
    return None, "pretrained"


@st.cache_resource(show_spinner="Loading ViT-B/16 models...")
def load_both_models(dataset_key: str, num_classes: int):
    spec_l = get_dataset_spec(dataset_key)
    device = get_device()
    out = {}
    for kind in ("model_a", "model_b"):
        ckpt_p, tier = _resolve_ckpt(spec_l.ckpt_dir, kind)
        model = build_model(kind, num_classes=num_classes, pretrained=True).to(device)
        if ckpt_p is not None:
            ck = torch.load(ckpt_p, map_location=device, weights_only=False)
            model.load_state_dict(ck["model"], strict=True)
        model.eval()
        out[kind] = {"model": model, "norm": model.get_norm_stats(), "tier": tier}
    return out, device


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
            st.pyplot(fig, use_container_width=True)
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

    st.markdown("### OC-WAR Parameter")
    lam_val = st.slider("Variance penalty λ (instant)", 0.0, 2.0, 0.5, step=0.1,
                        help="S_i = R̄_i · exp(-λ V_i). Updates immediately from cached variance.")
    st.caption("Dragging λ re-weights the cached map instantly without re-running either ViT.")

    st.markdown("### Scope Notice")
    st.caption("All heatmaps and scores are investigative research outputs for evaluating XAI methods. Nothing here supports clinical diagnostic claims.")


# ---------------- Masthead ----------------
busi_root = DATA_IMG_ROOT
tier_a, tier_b = _resolve_ckpt(SPEC.ckpt_dir, "model_a")[1], _resolve_ckpt(SPEC.ckpt_dir, "model_b")[1]
if tier_a == "full" and tier_b == "full":
    chip = '<span class="status-chip status-full">FULL CHECKPOINTS · GPU</span>'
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

        a1, a2, a3, a4 = st.columns([1.3, 1.3, 0.7, 1.1])
        run_live = a1.button("Run Analysis (E1 / E2 / E3)", type="primary", use_container_width=True)
        run_c2 = a2.button("Run C2 MAE Inpainting", use_container_width=True)
        seed_val = int(a3.number_input("Seed", min_value=0, max_value=9999, value=42, label_visibility="collapsed"))
        dl_slot = a4.empty()

    cache_key = (DATASET_KEY, input_mode, sample_id, upload_tok, occ_pct, k_vars, seed_val)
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

        img_raw = raw_tensor[0].numpy()
        with st.spinner("Computing Attention Rollout & mask-aware OC-WAR..."):
            with torch.no_grad():
                lga, rma = attention_rollout(ma, xa.unsqueeze(0), normalize=True)
                pra = torch.softmax(lga, dim=-1)[0].cpu().numpy()
                prb = torch.softmax(mb(xb.unsqueeze(0)), dim=-1)[0].cpu().numpy()
            e1_orig = rma[0].cpu().numpy()
            oc_orig = ocwar_explain(mb, xb, k=k_vars, mask_ratio_range=(0.10, 0.30), lam=0.5, seed=seed_val)

            if occ_pct > 0:
                vm = sample_patch_masks(1, 14, (occ_pct / 100.0, occ_pct / 100.0), rng=np.random.default_rng(seed_val))
                xa_o = apply_patch_mask_to_tensor(xa, vm, 16, 0.0)[0]
                xb_o = apply_patch_mask_to_tensor(xb, vm, 16, 0.0)[0]
                img_occ = apply_patch_mask_to_tensor(raw_tensor, vm, 16, 0.38)[0][0].numpy()
                vis_14 = vm[0]
            else:
                xa_o, xb_o, img_occ, vis_14 = xa, xb, img_raw, np.ones((14, 14), dtype=bool)

            with torch.no_grad():
                lga_o, rma_o = attention_rollout(ma, xa_o.unsqueeze(0), normalize=True)
                pra_o = torch.softmax(lga_o, dim=-1)[0].cpu().numpy()
                prb_o = torch.softmax(mb(xb_o.unsqueeze(0)), dim=-1)[0].cpu().numpy()
            e1_occ = rma_o[0].cpu().numpy()
            oc_occ = ocwar_explain(mb, xb_o, k=k_vars, mask_ratio_range=(0.10, 0.30), lam=0.5, seed=seed_val + 99)

        st.session_state["lc_key"] = cache_key
        st.session_state["lc"] = {
            "sample_id": sample_id, "split": split_name, "true_label": true_label,
            "has_mask": has_mask, "occ_pct": occ_pct, "k_vars": k_vars, "seed": seed_val,
            "img_raw": img_raw, "img_occ": img_occ, "gt_mask": gt_mask, "vis_14": vis_14,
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
        use_container_width=True,
    )

    # KPI Row
    kc = st.columns(5)
    kc[0].markdown(kpi_html("E1 Stability (ρ)", f"{st1['spearman']:.3f}", f"T20 {st1['topk_recall']:.2f} · pred {CLASS_NAMES[int(lc['pra'].argmax())]}", "#1f2937"), unsafe_allow_html=True)
    kc[1].markdown(kpi_html("E2 Stability (ρ)", f"{st2['spearman']:.3f}", f"T20 {st2['topk_recall']:.2f} · pred {CLASS_NAMES[int(lc['prb'].argmax())]}", "#6b7280"), unsafe_allow_html=True)
    kc[2].markdown(kpi_html(f"E3 OC-WAR (λ={lam_val:.1f})", f"{st3['spearman']:.3f}", f"Δ vs E2: {st3['spearman']-st2['spearman']:+.3f} · T20 {st3['topk_recall']:.2f}", "#991b1b"), unsafe_allow_html=True)
    kc[3].markdown(kpi_html("C3 Instability", f"{inst_score:.4f}", f"Top-20% var · max {lc['oc_orig']['var_map'].max():.3f}", "#4b5563"), unsafe_allow_html=True)
    if l3 is not None:
        kc[4].markdown(kpi_html("E3 Dice@20%", f"{l3['topk']['20pct']['dice']:.3f}", f"E1 {l1['topk']['20pct']['dice']:.2f} · E2 {l2['topk']['20pct']['dice']:.2f} · PG {'HIT' if l3['pointing_game'] else 'MISS'}", "#b91c1c"), unsafe_allow_html=True)
    else:
        kc[4].markdown(kpi_html("Localization", "N/A", "No lesion mask provided", "#9ca3af"), unsafe_allow_html=True)

    # Row 1: Original Panels inside crisp bordered cards
    sec_bar("01 · Attribution Maps (Original Image)", f"Sample: {lc['sample_id']} · GT: {lc['true_label']} · Split: {lc['split']}")
    gt_ov = lc["gt_mask"] if (lc["has_mask"] and mask_style != "hidden") else None
    pcols = st.columns(5)
    image_card(pcols[0], "Input Scan", f"224×224 gray · {lc['true_label']}", lc["img_raw"], mask=gt_ov, mask_style=mask_style, cmap="gray")
    image_card(pcols[1], "E1: Model A", f"Sup. ViT · {CLASS_NAMES[int(lc['pra'].argmax())]} {lc['pra'].max():.2f}", lc["img_raw"], upsample_map(lc["e1_orig"]), gt_ov, mask_style, cmap_choice, alpha_val, cbar=show_cbars)
    image_card(pcols[2], "E2: Model B", f"MAE ViT · {CLASS_NAMES[int(lc['prb'].argmax())]} {lc['prb'].max():.2f}", lc["img_raw"], upsample_map(lc["oc_orig"]["orig_map"]), gt_ov, mask_style, cmap_choice, alpha_val, cbar=show_cbars)
    image_card(pcols[3], "Variance V_i", f"K={lc['k_vars']} · unseen={lc['oc_orig']['n_unseen_patches']}", upsample_map(lc["oc_orig"]["var_map"]), cmap="inferno", cbar=True)
    image_card(pcols[4], f"E3: OC-WAR", f"λ={lam_val:.1f} · S=R̄·exp(-λV)", lc["img_raw"], upsample_map(e3_orig), gt_ov, mask_style, cmap_choice, alpha_val, cbar=show_cbars)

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
            st.markdown(f'<div class="explainer"><h4>E3 — OC-WAR (λ = {lam_val:.1f})</h4><p>Computes <span class="chip">S_i = R̄_i · exp(-{lam_val:.1f}·V_i)</span>. At this λ, the most unstable patch is damped to <span class="chip">{np.exp(-lam_val*vmap.max()):.2f}×</span> its mean weight. Relative to E2, Spearman stability <b>{verdict}</b> (<span class="chip">{d_rho:+.3f}</span>). {lt} Note: OC-WAR targets <i>consistency</i>, not causal faithfulness — always verify via C2 deletion/insertion.</p></div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="explainer-charcoal"><h4>C2 — Shared Frozen MAE-Decoder Inpainting</h4><p>Replaces deleted patches with texture decoded by frozen <code>ViTMAEForPreTraining</code> instead of flat boxes. Model A’s tensor is converted from (0.5, 0.5) to ImageNet space before decoding and back afterward so both models receive identical physical fills. Caveat: surrounding tissue can partially reconstruct masked lesion cues, softening deletion drops.</p></div>', unsafe_allow_html=True)

    # Row 2: After Occlusion
    sec_bar(f"03 · Progressive Occlusion Result ({lc['occ_pct']}% Patches Masked)", "Identical random patch mask applied to both models")
    oc_cols = st.columns(4)
    image_card(oc_cols[0], f"Occluded Input ({lc['occ_pct']}%)", "shared mask pattern", lc["img_occ"], cmap="gray")
    image_card(oc_cols[1], "E1 Occluded", f"ρ={st1['spearman']:.2f} · T20={st1['topk_recall']:.2f}", lc["img_occ"], upsample_map(lc["e1_occ"]), cmap=cmap_choice, alpha=alpha_val)
    image_card(oc_cols[2], "E2 Occluded", f"ρ={st2['spearman']:.2f} · T20={st2['topk_recall']:.2f}", lc["img_occ"], upsample_map(lc["oc_occ"]["orig_map"]), cmap=cmap_choice, alpha=alpha_val)
    image_card(oc_cols[3], f"E3 Occ (λ={lam_val:.1f})", f"ρ={st3['spearman']:.2f} · T20={st3['topk_recall']:.2f}", lc["img_occ"], upsample_map(e3_occ), cmap=cmap_choice, alpha=alpha_val)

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
                st.pyplot(pf, use_container_width=True); plt.close(pf)
        with cr:
            with st.container(border=True):
                st.markdown('<p class="panel-head">Live Occlusion Curve (This Image)</p><p class="panel-sub">Sweeps 0%, 20%, 40%, 60%, 70% masking</p>', unsafe_allow_html=True)
                if st.button("Compute Sweep Curve (~4s on CPU)", use_container_width=True):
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
                    st.pyplot(fig, use_container_width=True); plt.close(fig)
                else:
                    st.caption("Click the button above to plot live stability decay for this image.")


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
                st.dataframe(pd.crosstab(df["split"], df["label_name"], margins=True), use_container_width=True)
        with cr:
            with st.container(border=True):
                st.markdown('<p class="panel-head">Conflicting-Label Duplicate Groups</p>', unsafe_allow_html=True)
                conf = df[df["has_label_conflict"]].sort_values(["dup_group_id", "sample_id"])
                st.dataframe(conf[["dup_group_id", "sample_id", "label_name", "split"]], use_container_width=True, hide_index=True, height=180)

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
                    st.image(str(fp), caption=cap, use_container_width=True)

        sec_bar("C2 Faithfulness AUCs & Fill Rankings", "Lower deletion AUC & higher insertion AUC are better")
        for fill, fdict in s["faithfulness_c2"].items():
            with st.container(border=True):
                st.markdown(f"**Fill: `{fill}`** · Del ranking: `{' > '.join(fdict['ranking_del_lower_better'])}`")
                rows = [{"Method": METHOD_LABELS.get(m, m), "Del AUC ↓ [95% CI]": fmt_ci(fdict["aucs"][m]["deletion_auc"]),
                         "Ins AUC ↑ [95% CI]": fmt_ci(fdict["aucs"][m]["insertion_auc"])} for m in fdict["aucs"]]
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        sec_bar("Paired Wilcoxon Signed-Rank Tests", "Two-sided paired comparisons")
        with st.container(border=True):
            wrows = [{"Metric": mk, "Comparison": ck, "N": cv["n"], "Mean Diff": round(cv["mean_diff"], 4), "p-value": round(cv["p_value"], 4)}
                     for mk, comps in s["wilcoxon"].items() for ck, cv in comps.items()]
            st.dataframe(pd.DataFrame(wrows), use_container_width=True, hide_index=True)
