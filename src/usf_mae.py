"""Feature 7: Optional Ultrasound-pretrained MAE (USF-MAE) loader with graceful fallback."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from src.models import MAEForClassification


class USFMAENotFoundError(FileNotFoundError):
    """Raised cleanly when configured USF-MAE checkpoint path or HF id is unavailable."""


def load_usf_mae_model(
    source: str,
    num_classes: int = 3,
    device: Optional[torch.device] = None,
    drop_rate: float = 0.0,
) -> Tuple[nn.Module, Dict]:
    """Load an ultrasound-pretrained MAE ViT-B/16 from a local file or HuggingFace repo id."""
    src = (source or "").strip()
    if not src:
        raise USFMAENotFoundError(
            "No USF-MAE checkpoint path or HuggingFace repo id configured. "
            "Provide a local .pt/.pth/.safetensors file or a valid HF model id."
        )
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    local_p = Path(src)

    # Case 1: Local file (.pt / .pth / .safetensors)
    if local_p.suffix in (".pt", ".pth", ".bin", ".safetensors") or local_p.is_absolute() or src.startswith("./"):
        if not local_p.exists():
            raise USFMAENotFoundError(
                f"USF-MAE weights not found at '{local_p}'. "
                "Place the downloaded checkpoint there or update the path in the sidebar."
            )
        model = MAEForClassification(
            model_name="facebook/vit-mae-base", num_classes=num_classes, pretrained=False, drop_rate=drop_rate
        ).to(dev)
        if local_p.suffix == ".safetensors":
            from safetensors.torch import load_file
            raw_sd = load_file(str(local_p), device=str(dev))
        else:
            ck = torch.load(local_p, map_location=dev, weights_only=False)
            raw_sd = ck["model"] if isinstance(ck, dict) and "model" in ck else (
                ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
            )
        # Allow either full MAEForClassification keys or bare backbone keys
        has_backbone_prefix = any(k.startswith("backbone.") for k in raw_sd)
        target = model if has_backbone_prefix else model.backbone
        missing, unexpected = target.load_state_dict(raw_sd, strict=False)
        model.backbone.config.mask_ratio = 0.0
        if hasattr(model.backbone, "embeddings") and hasattr(model.backbone.embeddings, "config"):
            model.backbone.embeddings.config.mask_ratio = 0.0
        model.eval()
        info = {"source": str(local_p), "kind": "local", "missing_keys": len(missing), "unexpected_keys": len(unexpected)}
        return model, info

    # Case 2: Hugging Face Hub repo id
    try:
        model = MAEForClassification(
            model_name=src, num_classes=num_classes, pretrained=True, drop_rate=drop_rate
        ).to(dev)
        model.eval()
        return model, {"source": src, "kind": "huggingface", "missing_keys": 0, "unexpected_keys": 0}
    except Exception as exc:
        raise USFMAENotFoundError(
            f"Could not load USF-MAE from HuggingFace id '{src}': {exc}. "
            "Verify the repo id exists, accepts ViTMAEModel, and your internet/HF token allows access."
        ) from exc


def verify_usf_mae_unit() -> None:
    """Verify graceful errors on empty/missing paths and successful local encoder load."""
    import tempfile

    # 1) Empty source -> clear USFMAENotFoundError
    for bad in ("", "/tmp/definitely_missing_usf_mae.pt"):
        try:
            load_usf_mae_model(bad, num_classes=3, device=torch.device("cpu"))
            raise AssertionError(f"Expected USFMAENotFoundError for {bad!r}")
        except USFMAENotFoundError:
            pass

    # 2) Valid local synthetic checkpoint loads cleanly with mask_ratio=0.0
    m0 = MAEForClassification(num_classes=3, pretrained=False)
    with tempfile.TemporaryDirectory() as td:
        fp = Path(td) / "usf_mae_dummy.pt"
        torch.save({"model": m0.state_dict()}, fp)
        m1, info = load_usf_mae_model(str(fp), num_classes=3, device=torch.device("cpu"))
        assert info["missing_keys"] == 0 and info["unexpected_keys"] == 0
        assert m1.backbone.config.mask_ratio == 0.0
        x = torch.randn(1, 3, 224, 224)
        assert m1(x).shape == (1, 3)
    print("[OK] Feature 7 USF-MAE loader unit checks passed (missing-file error + local load).")
