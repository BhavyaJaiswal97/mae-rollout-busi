"""Deliverable 6b (C2): Frozen MAE-decoder patch inpainter for faithfulness curves.

NOTE on information leakage: MAE inpainting produces realistic ultrasound textures
instead of flat-box artifacts, BUT surrounding context can partially reconstruct a
masked lesion—softening deletion drops. Always report method/model rankings across
all three fill strategies (mean/zero, blur, mae_inpaint), not just one.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from transformers import ViTMAEForPreTraining

from src.utils import IMAGENET_MEAN, IMAGENET_STD


def _manual_unpatchify(pred: torch.Tensor, patch_size: int = 16, channels: int = 3) -> torch.Tensor:
    """Fallback unpatchify: (B, 196, p*p*3) -> (B, 3, 224, 224)."""
    bsz, n_patches, dim = pred.shape
    side = int(round(n_patches ** 0.5))
    assert side * side == n_patches and dim == patch_size * patch_size * channels
    x = pred.reshape(bsz, side, side, patch_size, patch_size, channels)
    x = torch.einsum("nhwpqc->nchpwq", x)
    return x.reshape(bsz, channels, side * patch_size, side * patch_size)


class MAEInpainter:
    """Frozen facebook/vit-mae-base inpainter shared identically across Model A & Model B."""

    def __init__(
        self,
        model_name: str = "facebook/vit-mae-base",
        device: Optional[torch.device] = None,
        ckpt_path: Optional[str] = None,
    ) -> None:
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = ViTMAEForPreTraining.from_pretrained(model_name).to(self.device)
        if ckpt_path is not None:
            # Optional: load encoder/decoder weights tuned ONLY on BUSI TRAIN split (never val/test)
            state = torch.load(ckpt_path, map_location=self.device, weights_only=True)
            self.model.load_state_dict(state, strict=True)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        assert not getattr(self.model.config, "norm_pix_loss", False), (
            "Expected norm_pix_loss=False for facebook/vit-mae-base direct pixel decoding."
        )
        self.mae_mean = torch.tensor(IMAGENET_MEAN, device=self.device).view(3, 1, 1)
        self.mae_std = torch.tensor(IMAGENET_STD, device=self.device).view(3, 1, 1)
        self.patch_size = int(self.model.config.patch_size)
        self.grid_size = int(self.model.config.image_size // self.patch_size)
        self.n_patches = self.grid_size * self.grid_size

    def _to_raw01(self, x: torch.Tensor, mean: Tuple[float, ...], std: Tuple[float, ...]) -> torch.Tensor:
        m = torch.tensor(mean, device=x.device, dtype=x.dtype).view(3, 1, 1)
        s = torch.tensor(std, device=x.device, dtype=x.dtype).view(3, 1, 1)
        return (x * s + m).clamp(0.0, 1.0)

    def _from_raw01(self, raw: torch.Tensor, mean: Tuple[float, ...], std: Tuple[float, ...]) -> torch.Tensor:
        m = torch.tensor(mean, device=raw.device, dtype=raw.dtype).view(3, 1, 1)
        s = torch.tensor(std, device=raw.device, dtype=raw.dtype).view(3, 1, 1)
        return (raw - m) / s

    def _unpatchify(self, logits: torch.Tensor) -> torch.Tensor:
        if hasattr(self.model, "unpatchify"):
            return self.model.unpatchify(logits)
        return _manual_unpatchify(logits, patch_size=self.patch_size, channels=3)

    @torch.no_grad()
    def inpaint_single(
        self,
        x_src: torch.Tensor,
        keep_mask_14x14: np.ndarray,
        src_mean: Tuple[float, ...],
        src_std: Tuple[float, ...],
        verify_mask: bool = False,
    ) -> torch.Tensor:
        """Inpaint patches where keep_mask_14x14 == False, returning tensor in (src_mean, src_std)."""
        keep_flat = np.asarray(keep_mask_14x14, dtype=bool).ravel()
        assert keep_flat.shape == (self.n_patches,), f"Expected {self.n_patches} patches, got {keep_flat.shape}"
        n_keep = int(keep_flat.sum())
        if n_keep == self.n_patches:
            return x_src.clone()
        if n_keep == 0:
            # Zero visible context -> return MAE ImageNet mean re-encoded in src stats
            return self._from_raw01(self.mae_mean.expand_as(x_src).to(x_src.device), src_mean, src_std)

        n_hide = self.n_patches - n_keep
        # Subtract 0.25 before dividing so int(N * (1 - mask_ratio)) == n_keep exactly despite float rounding
        mask_ratio = float(n_hide - 0.25) / float(self.n_patches)
        self.model.config.mask_ratio = mask_ratio
        if hasattr(self.model, "vit") and hasattr(self.model.vit, "embeddings"):
            self.model.vit.embeddings.config.mask_ratio = mask_ratio

        # Deterministic noise: kept patches strictly smaller than masked patches
        noise_np = np.where(keep_flat, 0.0, 1.0).astype(np.float32) + np.linspace(0.0, 1e-4, self.n_patches, dtype=np.float32)
        noise = torch.from_numpy(noise_np).unsqueeze(0).to(self.device)

        raw = self._to_raw01(x_src.to(self.device), src_mean, src_std)
        x_mae = ((raw - self.mae_mean) / self.mae_std).unsqueeze(0)

        out = self.model(pixel_values=x_mae, noise=noise, return_dict=True)
        if verify_mask:
            # HF mask convention: 0 = kept, 1 = removed
            got_removed = out.mask[0].cpu().numpy().astype(bool)
            exp_removed = ~keep_flat
            assert np.array_equal(got_removed, exp_removed), (
                f"MAE mask mismatch! {(got_removed != exp_removed).sum()} patches differ."
            )

        recon_mae = self._unpatchify(out.logits)[0]
        recon_raw = (recon_mae * self.mae_std + self.mae_mean).clamp(0.0, 1.0)

        keep_px = (
            torch.from_numpy(keep_flat.reshape(self.grid_size, self.grid_size))
            .to(self.device)
            .repeat_interleave(self.patch_size, dim=0)
            .repeat_interleave(self.patch_size, dim=1)
            .unsqueeze(0)
            .expand(3, -1, -1)
        )
        composited_raw = torch.where(keep_px, raw, recon_raw)
        return self._from_raw01(composited_raw, src_mean, src_std).to(x_src.device)

    def make_render_fn(self, src_mean: Tuple[float, ...], src_std: Tuple[float, ...]):
        """Return custom_render_fn(x, keep_mask_14x14) compatible with deletion_insertion_curves()."""
        def _render(x: torch.Tensor, keep_mask: np.ndarray) -> torch.Tensor:
            return self.inpaint_single(x, keep_mask, src_mean=src_mean, src_std=src_std)
        return _render
