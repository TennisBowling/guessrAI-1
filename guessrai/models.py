from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .geo import fibonacci_sphere


class ResMLPBlock(nn.Module):
    def __init__(self, dim: int, hidden_mult: float = 2.0, dropout: float = 0.0):
        super().__init__()
        h = int(dim * hidden_mult)
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, h)
        self.fc2 = nn.Linear(h, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.drop(self.fc2(F.gelu(self.fc1(self.norm(x)))))


class MultiScaleGeoTower(nn.Module):
    def __init__(
        self,
        emb_dim: int = 768,
        hidden_dim: int = 768,
        sigmas: Tuple[float, ...] = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0, 1024.0),
        rff_per_scale: int = 32,
        n_anchors: int = 128,
        seed: int = 42,
    ):
        super().__init__()
        self.emb_dim = emb_dim
        self.sigmas = sigmas
        self.n_scales = len(sigmas)

        g = torch.Generator().manual_seed(seed)
        mats = [torch.randn(3, rff_per_scale, generator=g) * s for s in sigmas]
        self.register_buffer("rff_mats", torch.stack(mats, dim=0))

        in_per_scale = 3 + 2 * rff_per_scale
        self.scale_projs = nn.ModuleList([
            nn.Sequential(
                nn.Linear(in_per_scale, hidden_dim // 2),
                nn.LayerNorm(hidden_dim // 2),
                nn.GELU(),
                nn.Linear(hidden_dim // 2, hidden_dim),
            )
            for _ in sigmas
        ])
        self.scale_gate = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 4),
            nn.GELU(),
            nn.Linear(hidden_dim // 4, 1),
        )

        self.register_buffer("anchor_xyz", torch.from_numpy(fibonacci_sphere(n_anchors)))
        self.anchor_vals = nn.Parameter(torch.randn(n_anchors, hidden_dim) * 0.02)
        self.anchor_temp = nn.Parameter(torch.tensor(8.0))
        self.anchor_proj = nn.Linear(hidden_dim, hidden_dim)

        self.blocks = nn.Sequential(
            ResMLPBlock(hidden_dim, hidden_mult=2.0, dropout=0.0),
            ResMLPBlock(hidden_dim, hidden_mult=2.0, dropout=0.0),
            ResMLPBlock(hidden_dim, hidden_mult=2.0, dropout=0.0),
        )
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, emb_dim)

    def forward(self, ecef: torch.Tensor) -> torch.Tensor:
        proj = torch.einsum("bd,sdf->bsf", ecef, self.rff_mats) * (2.0 * math.pi)
        scale_feats = [
            layer(torch.cat([ecef, torch.sin(proj[:, i]), torch.cos(proj[:, i])], dim=-1))
            for i, layer in enumerate(self.scale_projs)
        ]
        H_scales = torch.stack(scale_feats, dim=1)
        attn = F.softmax(self.scale_gate(H_scales).squeeze(-1), dim=-1)
        h = (H_scales * attn.unsqueeze(-1)).sum(dim=1) + H_scales.mean(dim=1) * 0.25

        a_sim = (ecef @ self.anchor_xyz.T) * self.anchor_temp.clamp(1.0, 32.0)
        a_w = F.softmax(a_sim, dim=-1)
        h = h + self.anchor_proj(a_w @ self.anchor_vals)

        h = self.blocks(h)
        return F.normalize(self.out_proj(self.out_norm(h)), p=2, dim=-1)


class GatedImageEncoder(nn.Module):
    def __init__(
        self,
        d_model: int = 1280,
        emb_dim: int = 768,
        active_towers: Tuple[str, ...] = ("streetclip", "siglip2", "dino_cls", "dino_patch"),
        use_source_adapters: bool = True,
        cell_sizes: Tuple[int, int, int] = (256, 2048, 16384),
        n_countries: int = 222,
        n_climates: int = 29,
        n_landcovers: int = 12,
        num_domains: int = 3,
        use_xattn: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.emb_dim = emb_dim
        self.active_towers = tuple(active_towers)
        self.use_source_adapters = use_source_adapters
        self.num_domains = int(num_domains)
        self.use_xattn = bool(use_xattn)

        tower_dims = {
            "streetclip": 1024,
            "siglip2": 1152,
            "dino_cls": 1024,
            "dino_patch": 1024,
        }
        self.tower_projs = nn.ModuleDict({
            t: nn.Sequential(
                nn.LayerNorm(tower_dims[t]),
                nn.Linear(tower_dims[t], d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(0.0),
                nn.Linear(d_model, d_model),
            )
            for t in self.active_towers
        })

        if self.use_xattn:
            self.tower_pos = nn.Parameter(torch.randn(1, len(self.active_towers), d_model) * 0.02)
            self.xattn_layers = nn.ModuleList([
                nn.ModuleDict({
                    "norm1": nn.LayerNorm(d_model),
                    "attn": nn.MultiheadAttention(d_model, num_heads=8, dropout=0.0, batch_first=True),
                    "norm2": nn.LayerNorm(d_model),
                    "w12": nn.Linear(d_model, d_model * 2),
                    "w3": nn.Linear(d_model, d_model),
                    "drop": nn.Dropout(0.0),
                })
                for _ in range(2)
            ])

        self.gate_mlp = nn.Sequential(
            nn.LayerNorm(d_model * len(self.active_towers)),
            nn.Linear(d_model * len(self.active_towers), d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, len(self.active_towers)),
        )
        self.concat_proj = nn.Sequential(
            nn.LayerNorm(d_model * len(self.active_towers)),
            nn.Dropout(0.0),
            nn.Linear(d_model * len(self.active_towers), d_model),
        )
        self.trunk = nn.Sequential(
            ResMLPBlock(d_model, hidden_mult=2.0, dropout=0.0),
            ResMLPBlock(d_model, hidden_mult=2.0, dropout=0.0),
            ResMLPBlock(d_model, hidden_mult=2.0, dropout=0.0),
        )
        self.domain_router = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 128),
            nn.GELU(),
            nn.Linear(128, self.num_domains),
        )
        if use_source_adapters:
            self.source_adapters = nn.ModuleList([
                nn.Sequential(
                    nn.LayerNorm(d_model),
                    nn.Linear(d_model, d_model // 2),
                    nn.GELU(),
                    nn.Dropout(0.0),
                    nn.Linear(d_model // 2, d_model),
                )
                for _ in range(self.num_domains)
            ])

        self.final_norm = nn.LayerNorm(d_model)
        self.emb_head = nn.Linear(d_model, emb_dim)

        self.head_loc = nn.Linear(d_model, 6)
        self.head_scene = nn.Linear(d_model, 12)
        self.head_io = nn.Linear(d_model, 3)
        self.head_ocr = nn.Linear(d_model, 1)

        self.shared_norm = nn.LayerNorm(d_model)
        self.n_countries = n_countries
        self.n_climates = n_climates
        self.n_landcovers = n_landcovers
        if n_countries > 0:
            self.country_proj = nn.Linear(d_model, 256)
            self.country_W = nn.Parameter(torch.randn(n_countries, 256) * (1.0 / math.sqrt(256)))
            self.country_scale = nn.Parameter(torch.tensor(math.log(16.0)))
        self.head_drive = nn.Linear(d_model, 1)
        if n_climates > 0:
            self.head_climate = nn.Linear(d_model, n_climates)
        if n_landcovers > 0:
            self.head_landcover = nn.Linear(d_model, n_landcovers)

        self.street_adv = nn.Sequential(
            nn.Linear(emb_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.0),
            nn.Linear(256, 1),
        )

        self.cell_sizes = cell_sizes
        self.cell_projs = nn.ModuleList([nn.Linear(d_model, 256) for _ in cell_sizes])
        self.cell_weights = nn.ParameterList([
            nn.Parameter(torch.randn(k, 256) * (1.0 / math.sqrt(256))) for k in cell_sizes
        ])
        self.cell_scales = nn.ParameterList([
            nn.Parameter(torch.tensor(math.log(16.0))) for _ in cell_sizes
        ])

    def forward(self, inputs: Dict[str, torch.Tensor], return_aux: bool = False) -> Dict[str, torch.Tensor]:
        vecs: List[torch.Tensor] = [self.tower_projs[t](inputs[t]) for t in self.active_towers]
        stacked = torch.stack(vecs, dim=1)
        B, T, D = stacked.shape

        if self.use_xattn:
            xt = stacked + self.tower_pos
            for blk in self.xattn_layers:
                xn = blk["norm1"](xt)
                ao, _ = blk["attn"](xn, xn, xn, need_weights=False)
                xt = xt + ao
                xn2 = blk["norm2"](xt)
                u, v = blk["w12"](xn2).chunk(2, dim=-1)
                xt = xt + blk["w3"](F.silu(u) * v)
            stacked = xt

        flat = stacked.reshape(B, T * D)
        gate_w = F.softmax(self.gate_mlp(flat), dim=-1)
        h_gated = (stacked * gate_w.unsqueeze(-1)).sum(dim=1)
        h = self.trunk(h_gated + self.concat_proj(flat))

        domain_logits = self.domain_router(h)
        domain_probs = F.softmax(domain_logits, dim=-1)

        if self.use_source_adapters:
            deltas = torch.stack([ad(h) for ad in self.source_adapters], dim=1)
            h_adapted = h + (deltas * domain_probs.unsqueeze(-1)).sum(dim=1)
        else:
            h_adapted = h

        h_norm = self.final_norm(h_adapted)
        z_img = F.normalize(self.emb_head(h_norm), p=2, dim=-1)

        out = {"z_img": z_img, "domain_logits": domain_logits}
        if return_aux:
            out["loc_logits"] = self.head_loc(h_norm)
            out["ocr_logit"] = self.head_ocr(h_norm).squeeze(-1)
            h_sh = self.shared_norm(h)
            if self.n_countries > 0:
                cq = F.normalize(self.country_proj(h_sh), dim=-1)
                cw = F.normalize(self.country_W, dim=-1)
                out["country_logits"] = self.country_scale.exp().clamp(1.0, 40.0) * (cq @ cw.T)
            out["drive_logit"] = self.head_drive(h_sh).squeeze(-1)
            if self.n_climates > 0:
                out["climate_logits"] = self.head_climate(h_sh)
            if self.n_landcovers > 0:
                out["landcover_logits"] = self.head_landcover(h_sh)
        return out


class GeoEncoder(nn.Module):
    def __init__(self, **cfg):
        super().__init__()
        self.img_encoder = GatedImageEncoder(
            d_model=int(cfg["d_model"]),
            emb_dim=int(cfg["emb_dim"]),
            active_towers=tuple(cfg["active_towers"]),
            use_source_adapters=bool(cfg.get("use_source_adapters", True)),
            n_countries=int(cfg.get("n_countries", 222)),
            n_climates=int(cfg.get("n_climates", 29)),
            n_landcovers=int(cfg.get("n_landcovers", 12)),
            num_domains=int(cfg.get("num_domains", 3)),
            use_xattn=bool(cfg.get("use_xattn", False)),
        )
        emb_dim = int(cfg["emb_dim"])
        self.gps_encoder = MultiScaleGeoTower(emb_dim=emb_dim, hidden_dim=emb_dim)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(16.0)))
        for idx, k in enumerate((256, 2048, 16384)):
            self.register_buffer(f"cell_centers_{idx}", torch.from_numpy(fibonacci_sphere(k)))

    def encode_image(self, inputs: Dict[str, torch.Tensor], return_aux: bool = False) -> Dict[str, torch.Tensor]:
        return self.img_encoder(inputs, return_aux=return_aux)

    def encode_gps(self, ecef: torch.Tensor) -> torch.Tensor:
        return self.gps_encoder(ecef)

    @classmethod
    def from_checkpoint(cls, path: Path, device: str = "cuda") -> "GeoEncoder":
        ck = torch.load(path, map_location="cpu", weights_only=False)
        model = cls(**ck["config"]).to(device).eval()
        model.load_state_dict(ck["state_dict"], strict=True)
        return model


class SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half
        )
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0) * 100.0
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class AdaLNResBlock(nn.Module):
    def __init__(self, dim: int, cond_dim: int, hidden_mult: float = 2.0):
        super().__init__()
        h = int(dim * hidden_mult)
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.fc1 = nn.Linear(dim, h)
        self.fc2 = nn.Linear(h, dim)
        self.drop = nn.Dropout(0.0)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, 3 * dim))

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        shift, scale, gate = self.ada(cond).chunk(3, dim=-1)
        h = self.norm(x) * (1.0 + scale) + shift
        h = self.drop(self.fc2(F.silu(self.fc1(h))))
        return x + gate * h


def slerp_unit(x0: torch.Tensor, x1: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    dot = (x0 * x1).sum(dim=-1, keepdim=True).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    theta = torch.acos(dot)
    sin_theta = torch.sin(theta)
    near_linear = sin_theta < 1e-4
    safe_sin = torch.where(near_linear, torch.ones_like(sin_theta), sin_theta)
    slerp = (torch.sin((1.0 - t) * theta) / safe_sin) * x0 + (torch.sin(t * theta) / safe_sin) * x1
    lerp = (1.0 - t) * x0 + t * x1
    return F.normalize(torch.where(near_linear, lerp, slerp), p=2, dim=-1)


class SphericalFlowDenoiser(nn.Module):
    def __init__(self, cond_in_dim: int, hidden_dim: int = 1024, depth: int = 10):
        super().__init__()
        freqs = torch.tensor([2.0 ** k for k in range(11)], dtype=torch.float32) * math.pi
        self.register_buffer("dyadic_freqs", freqs)
        g = torch.Generator().manual_seed(1337)
        scales = torch.cat([
            torch.full((24,), 2.0),
            torch.full((24,), 12.0),
            torch.full((24,), 64.0),
            torch.full((24,), 320.0),
        ])
        self.register_buffer("B_rand", torch.randn(3, 96, generator=g) * scales.unsqueeze(0))

        x_feat_dim = 3 + 3 * 11 * 2 + 96 * 2
        self.x_in = nn.Sequential(
            nn.Linear(x_feat_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.time_emb = nn.Sequential(
            SinusoidalTimeEmb(256),
            nn.Linear(256, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.cond_proj = nn.Sequential(
            nn.LayerNorm(cond_in_dim),
            nn.Linear(cond_in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.null_cond = nn.Parameter(torch.zeros(1, hidden_dim))
        self.blocks = nn.ModuleList([
            AdaLNResBlock(hidden_dim, hidden_dim, hidden_mult=2.0) for _ in range(depth)
        ])
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, 3)

    def encode_x(self, x_t: torch.Tensor) -> torch.Tensor:
        xf = x_t.float()
        ang = (xf.unsqueeze(-1) * self.dyadic_freqs.view(1, 1, -1)).reshape(xf.shape[0], -1)
        rand_ang = xf @ self.B_rand
        return torch.cat([xf, torch.sin(ang), torch.cos(ang), torch.sin(rand_ang), torch.cos(rand_ang)], dim=-1)

    def forward(
        self, x_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor, cfg_drop_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        c = self.cond_proj(cond)
        if cfg_drop_mask is not None:
            c = torch.where(cfg_drop_mask.unsqueeze(-1), self.null_cond.expand_as(c), c)
        ct = c + self.time_emb(t)
        h = self.x_in(self.encode_x(x_t))
        for blk in self.blocks:
            h = blk(h, ct)
        return F.normalize(self.out_proj(self.out_norm(h)).float(), p=2, dim=-1, eps=1e-6)

    @torch.inference_mode()
    def sample_slerp(
        self, cond: torch.Tensor, n_samples: int = 16, n_steps: int = 25, cfg_scale: float = 1.8
    ) -> torch.Tensor:
        B = cond.shape[0]
        device = cond.device
        cond_rep = cond.float().unsqueeze(1).expand(B, n_samples, -1).reshape(B * n_samples, -1)
        x = F.normalize(torch.randn(B * n_samples, 3, device=device, dtype=torch.float32), p=2, dim=-1)

        drop_all = torch.ones(B * n_samples, dtype=torch.bool, device=device)
        keep_all = torch.zeros(B * n_samples, dtype=torch.bool, device=device)

        dt = 1.0 / n_steps
        for step in range(n_steps):
            t_val = step * dt
            t_vec = torch.full((B * n_samples,), t_val, device=device, dtype=torch.float32)
            x1_c = self.forward(x, t_vec, cond_rep, cfg_drop_mask=keep_all)
            if cfg_scale != 1.0:
                x1_u = self.forward(x, t_vec, cond_rep, cfg_drop_mask=drop_all)
                x1_hat = F.normalize(x1_u + cfg_scale * (x1_c - x1_u), p=2, dim=-1, eps=1e-6)
            else:
                x1_hat = x1_c
            step_frac = min(1.0, dt / max(1.0 - t_val, dt))
            x = slerp_unit(x, x1_hat, torch.full((B * n_samples, 1), step_frac, device=device))
        return x.view(B, n_samples, 3)

    @classmethod
    def from_checkpoint(cls, path: Path, device: str = "cuda") -> "SphericalFlowDenoiser":
        ck = torch.load(path, map_location="cpu", weights_only=False)
        model = cls(**ck["config"]).to(device).eval()
        model.load_state_dict(ck["state_dict"], strict=True)
        return model


class QueryAuxNet(nn.Module):
    def __init__(self, in_dim: int = 4224, hidden_dim: int = 1024, n_heads: int = 3):
        super().__init__()
        self.head_emb = nn.Embedding(n_heads, 48)
        self.trunk = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.0),
        )
        self.cond_net = nn.Sequential(
            nn.Linear(hidden_dim + 48, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(0.0),
            nn.Linear(hidden_dim // 2, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
        )
        d2 = hidden_dim // 2
        self.head_bin = nn.Linear(d2, 4)
        self.head_loc = nn.Linear(d2, 6)
        self.head_scene = nn.Linear(d2, 12)

    def forward(self, x: torch.Tensor, head_id: torch.Tensor) -> torch.Tensor:
        h = self.trunk(x)
        he = self.head_emb(head_id.clamp(0, 2))
        return self.head_bin(self.cond_net(torch.cat([h, he], dim=-1)))

    @classmethod
    def from_checkpoint(cls, path: Path, device: str = "cuda") -> "QueryAuxNet":
        ck = torch.load(path, map_location="cpu", weights_only=False)
        sd = {("head_emb.weight" if k == "teacher_emb.weight" else k): v for k, v in ck["state_dict"].items()}
        model = cls(**ck["config"]).to(device).eval()
        model.load_state_dict(sd, strict=True)
        return model


class PairwiseGeoSetTransformer(nn.Module):
    def __init__(self, in_dim: int, d_model: int = 128, n_heads: int = 4, n_layers: int = 3):
        super().__init__()
        self.n_heads = n_heads
        self.d_model = d_model
        self.in_proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.dist_bias = nn.Sequential(
            nn.Linear(4, 32),
            nn.GELU(),
            nn.Linear(32, n_heads),
        )
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                "norm1": nn.LayerNorm(d_model),
                "qkv": nn.Linear(d_model, 3 * d_model),
                "proj": nn.Linear(d_model, d_model),
                "norm2": nn.LayerNorm(d_model),
                "ffn": nn.Sequential(
                    nn.Linear(d_model, d_model * 2),
                    nn.GELU(),
                    nn.Dropout(0.0),
                    nn.Linear(d_model * 2, d_model),
                    nn.Dropout(0.0),
                ),
            })
            for _ in range(n_layers)
        ])
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor, dist_km: torch.Tensor) -> torch.Tensor:
        B, K, _ = x.shape
        h = self.in_proj(x)
        df = torch.stack([
            torch.log1p(dist_km) / 10.0,
            torch.exp(-dist_km / 10.0),
            torch.exp(-dist_km / 100.0),
            torch.exp(-dist_km / 500.0),
        ], dim=-1)
        bias = self.dist_bias(df).permute(0, 3, 1, 2)

        head_dim = self.d_model // self.n_heads
        scale = 1.0 / math.sqrt(head_dim)
        for layer in self.layers:
            hn = layer["norm1"](h)
            qkv = layer["qkv"](hn).view(B, K, 3, self.n_heads, head_dim)
            q, k, v = (
                qkv[:, :, 0].transpose(1, 2),
                qkv[:, :, 1].transpose(1, 2),
                qkv[:, :, 2].transpose(1, 2),
            )
            attn = F.softmax((q @ k.transpose(-2, -1)) * scale + bias, dim=-1)
            out = (attn @ v).transpose(1, 2).reshape(B, K, self.d_model)
            h = h + layer["proj"](out)
            h = h + layer["ffn"](layer["norm2"](h))
        return self.head(h).squeeze(-1)
