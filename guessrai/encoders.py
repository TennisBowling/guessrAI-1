from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from transformers import AutoModel, CLIPModel

CROP_WEIGHTS = np.array([0.40, 0.15, 0.15, 0.15, 0.15], dtype=np.float32)


def _open_rgb(image: Union[str, Path, Image.Image]) -> Image.Image:
    if isinstance(image, Image.Image):
        return ImageOps.exif_transpose(image).convert("RGB")
    with Image.open(image) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def preprocess_1crop(image: Union[str, Path, Image.Image]) -> Tuple[np.ndarray, np.ndarray]:
    im = _open_rgb(image)
    w, h = im.size
    im256 = im.resize((256, 256), Image.BILINEAR)
    if w < h:
        nw, nh = 336, max(336, int(round(h * 336 / w)))
    else:
        nh, nw = 336, max(336, int(round(w * 336 / h)))
    r336 = im.resize((nw, nh), Image.BICUBIC)
    im336 = r336.crop(
        ((nw - 336) // 2, (nh - 336) // 2, (nw - 336) // 2 + 336, (nh - 336) // 2 + 336)
    )
    return np.asarray(im256, dtype=np.uint8), np.asarray(im336, dtype=np.uint8)


def preprocess_5crop(image: Union[str, Path, Image.Image]) -> Tuple[np.ndarray, np.ndarray]:
    im = _open_rgb(image)
    w, h = im.size
    s = min(w, h)

    im256_0, im336_0 = preprocess_1crop(im)

    if w >= h:
        c1 = im.crop((0, 0, s, s))
        c2 = im.crop((w - s, 0, w, s))
    else:
        c1 = im.crop((0, 0, s, s))
        c2 = im.crop((0, h - s, s, h))

    cw, ch = max(16, int(round(w * 0.75))), max(16, int(round(h * 0.75)))
    cx, cy = (w - cw) // 2, (h - ch) // 2
    c3 = im.crop((cx, cy, cx + cw, cy + ch))
    ly = max(0, h - ch)
    c4 = im.crop((cx, ly, cx + cw, ly + ch))

    b256 = [im256_0]
    b336 = [im336_0]
    for c in (c1, c2, c3, c4):
        b256.append(np.asarray(c.resize((256, 256), Image.BILINEAR), dtype=np.uint8))
        b336.append(np.asarray(c.resize((336, 336), Image.BICUBIC), dtype=np.uint8))
    return np.stack(b256, axis=0), np.stack(b336, axis=0)


def _safe_norm(x: torch.Tensor) -> torch.Tensor:
    return F.normalize(x.float(), p=2, dim=-1, eps=1e-6)


class VisionBackboneSuite:
    """Frozen DINOv3-ViT-L/16 + SigLIP2-SO400M + StreetCLIP feature extractor."""

    def __init__(self, device: str = "cuda", local_files_only: bool = False):
        self.device = torch.device(device)
        self.use_fp16 = self.device.type == "cuda"

        self.dino = (
            AutoModel.from_pretrained(
                "facebook/dinov3-vitl16-pretrain-lvd1689m",
                local_files_only=local_files_only,
            )
            .to(self.device)
            .eval()
        )
        self.siglip = (
            AutoModel.from_pretrained(
                "google/siglip2-so400m-patch16-256",
                local_files_only=local_files_only,
            )
            .vision_model.to(self.device)
            .eval()
        )
        self.streetclip = (
            CLIPModel.from_pretrained(
                "geolocal/StreetCLIP",
                local_files_only=local_files_only,
            )
            .vision_model.to(self.device)
            .eval()
        )
        if self.use_fp16:
            self.siglip = self.siglip.half()
            self.streetclip = self.streetclip.half()

        self.n_reg = int(getattr(self.dino.config, "num_register_tokens", 4))
        self.d_mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.d_std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)
        s_dt = torch.float16 if self.use_fp16 else torch.float32
        self.s_mean = torch.tensor([0.5, 0.5, 0.5], device=self.device, dtype=s_dt).view(1, 3, 1, 1)
        self.s_std = torch.tensor([0.5, 0.5, 0.5], device=self.device, dtype=s_dt).view(1, 3, 1, 1)
        self.c_mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=self.device, dtype=s_dt).view(1, 3, 1, 1)
        self.c_std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=self.device, dtype=s_dt).view(1, 3, 1, 1)
        self.w_5crop = torch.from_numpy(CROP_WEIGHTS).to(self.device).view(1, 5, 1)

    @torch.inference_mode()
    def _forward_arrays(self, b256: np.ndarray, b336: np.ndarray) -> Dict[str, torch.Tensor]:
        t256 = torch.from_numpy(b256).to(self.device).permute(0, 3, 1, 2).float().div_(255.0)
        t336 = torch.from_numpy(b336).to(self.device).permute(0, 3, 1, 2).float().div_(255.0)

        d_out = self.dino(pixel_values=(t256 - self.d_mean) / self.d_std).last_hidden_state
        dino_cls = _safe_norm(d_out[:, 0, :])
        dino_patch = _safe_norm(d_out[:, 1 + self.n_reg :, :].mean(dim=1))

        s_in = ((t256.half() if self.use_fp16 else t256) - self.s_mean) / self.s_std
        siglip2 = _safe_norm(self.siglip(pixel_values=s_in).pooler_output)

        c_in = ((t336.half() if self.use_fp16 else t336) - self.c_mean) / self.c_std
        streetclip = _safe_norm(self.streetclip(pixel_values=c_in).pooler_output)
        return {
            "streetclip": streetclip,
            "siglip2": siglip2,
            "dino_cls": dino_cls,
            "dino_patch": dino_patch,
        }

    @torch.inference_mode()
    def extract(
        self,
        images: List[Union[str, Path, Image.Image]],
        five_crop: bool = False,
        batch_size: int = 8,
    ) -> Dict[str, np.ndarray]:
        n = len(images)
        out = {
            "streetclip": np.empty((n, 1024), dtype=np.float32),
            "siglip2": np.empty((n, 1152), dtype=np.float32),
            "dino_cls": np.empty((n, 1024), dtype=np.float32),
            "dino_patch": np.empty((n, 1024), dtype=np.float32),
        }
        for lo in range(0, n, batch_size):
            hi = min(lo + batch_size, n)
            batch = images[lo:hi]
            B = hi - lo
            if five_crop:
                crops = [preprocess_5crop(im) for im in batch]
                b256 = np.concatenate([c[0] for c in crops], axis=0)
                b336 = np.concatenate([c[1] for c in crops], axis=0)
                feats = self._forward_arrays(b256, b336)
                for k, v in feats.items():
                    pooled = (v.view(B, 5, -1) * self.w_5crop).sum(dim=1)
                    out[k][lo:hi] = _safe_norm(pooled).cpu().numpy()
            else:
                crops = [preprocess_1crop(im) for im in batch]
                b256 = np.stack([c[0] for c in crops], axis=0)
                b336 = np.stack([c[1] for c in crops], axis=0)
                feats = self._forward_arrays(b256, b336)
                for k, v in feats.items():
                    out[k][lo:hi] = v.cpu().numpy()
        return out
