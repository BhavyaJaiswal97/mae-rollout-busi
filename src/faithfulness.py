"""Feature 2: k=0..100 (step 5) deletion/insertion faithfulness with AOPC and AUC."""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
import torch
import torch.nn as nn

from src.metrics import _trapz, deletion_insertion_curves


def compute_aopc_deletion(del_curve: Sequence[float]) -> float:
    """Mean drop p(orig) - p(deleted_k) across perturbed steps k > 0 (higher is more faithful)."""
    c = np.asarray(del_curve, dtype=np.float64)
    if len(c) < 2:
        return float("nan")
    return float(np.mean(c[0] - c[1:]))


def compute_aopc_insertion(ins_curve: Sequence[float]) -> float:
    """Mean gain p(inserted_k) - p(baseline) across revealed steps k > 0 (higher is more faithful)."""
    c = np.asarray(ins_curve, dtype=np.float64)
    if len(c) < 2:
        return float("nan")
    return float(np.mean(c[1:] - c[0]))


@torch.no_grad()
def run_faithfulness_eval(
    model: nn.Module,
    x: torch.Tensor,
    importance_14x14: np.ndarray,
    target_class: int,
    del_fill: str = "mean",
    ins_fill: str = "blur",
    step_pct: int = 5,
    chunk_size: int = 16,
) -> Dict:
    """Evaluate deletion (mean/blur fill) and insertion (blur fill) from k=0 to 100% by step_pct."""
    assert 100 % step_pct == 0, "step_pct must evenly divide 100 (e.g., 5 -> 21 points)."
    n_steps = 100 // step_pct
    del_res = deletion_insertion_curves(
        model=model,
        x=x,
        importance_14x14=importance_14x14,
        target_class=target_class,
        fill_strategy=del_fill,
        n_steps=n_steps,
        chunk_size=chunk_size,
    )
    ins_res = deletion_insertion_curves(
        model=model,
        x=x,
        importance_14x14=importance_14x14,
        target_class=target_class,
        fill_strategy=ins_fill,
        n_steps=n_steps,
        chunk_size=chunk_size,
    )
    fracs = del_res["fracs"]
    del_curve = del_res["deletion_curve"]
    ins_curve = ins_res["insertion_curve"]
    return {
        "pcts": (fracs * 100.0).round(1).tolist(),
        "del_fill": del_fill,
        "ins_fill": ins_fill,
        "del_curve": del_curve.tolist(),
        "ins_curve": ins_curve.tolist(),
        "del_auc": float(del_res["deletion_auc"]),
        "ins_auc": float(ins_res["insertion_auc"]),
        "del_aopc": compute_aopc_deletion(del_curve),
        "ins_aopc": compute_aopc_insertion(ins_curve),
    }


def verify_faithfulness_unit() -> None:
    """Synthetic unit checks verifying exact analytical AOPC and AUC values."""
    # Linear drop 1.0 -> 0.0 over 5 points: frac=[0, .25, .5, .75, 1.0]
    fracs = np.linspace(0.0, 1.0, 5)
    del_c = np.array([1.0, 0.75, 0.5, 0.25, 0.0])
    assert np.isclose(compute_aopc_deletion(del_c), np.mean([0.25, 0.5, 0.75, 1.0]))
    assert np.isclose(_trapz(del_c, fracs), 0.5)

    # Constant curve -> AOPC = 0.0
    const_c = np.full(21, 0.6)
    assert np.isclose(compute_aopc_deletion(const_c), 0.0)
    assert np.isclose(compute_aopc_insertion(const_c), 0.0)

    # Instant jump 0.0 -> 1.0 on insertion -> AOPC = 1.0
    ins_c = np.array([0.0, 1.0, 1.0, 1.0, 1.0])
    assert np.isclose(compute_aopc_insertion(ins_c), 1.0)
    print("[OK] Feature 2 faithfulness unit checks passed (AOPC deletion/insertion + AUC).")
