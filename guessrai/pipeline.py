from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import faiss
import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from PIL import Image

from .encoders import VisionBackboneSuite
from .geo import decode_flow_posterior, ecef_to_latlon_torch
from .models import GeoEncoder, QueryAuxNet, SphericalFlowDenoiser
from .retrieval import CompactFAISSGallery, Stage2RerankerEnsemble

TOWER_ORDER = ("streetclip", "siglip2", "dino_cls", "dino_patch")


class GuessRAI:
    """End-to-end single-image worldwide geolocation pipeline for guessrAI-1."""

    def __init__(
        self,
        model_dir: Union[str, Path],
        mode: str = "full",
        device: Optional[str] = None,
        nprobe: int = 64,
        local_files_only: bool = False,
    ):
        if mode not in ("full", "standalone"):
            raise ValueError(f"mode must be 'full' or 'standalone', got {mode!r}")
        self.model_dir = Path(model_dir)
        self.mode = mode
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.use_amp = self.device.type == "cuda"

        self.vision = VisionBackboneSuite(device=str(self.device), local_files_only=local_files_only)

        wdir = self.model_dir / "weights"
        self.geo_encs: List[GeoEncoder] = [GeoEncoder.from_checkpoint(wdir / "geo_enc_0.pt", device=str(self.device))]
        self.flows: List[SphericalFlowDenoiser] = [
            SphericalFlowDenoiser.from_checkpoint(wdir / "s2flow_0.pt", device=str(self.device))
        ]
        self.query_aux: Optional[QueryAuxNet] = None
        self.gallery: Optional[CompactFAISSGallery] = None
        self.reranker: Optional[Stage2RerankerEnsemble] = None

        if self.mode == "full":
            self.geo_encs.append(GeoEncoder.from_checkpoint(wdir / "geo_enc_1.pt", device=str(self.device)))
            self.geo_encs.append(GeoEncoder.from_checkpoint(wdir / "geo_enc_2.pt", device=str(self.device)))
            self.flows.append(SphericalFlowDenoiser.from_checkpoint(wdir / "s2flow_1.pt", device=str(self.device)))
            self.query_aux = QueryAuxNet.from_checkpoint(wdir / "query_aux.pt", device=str(self.device))
            self.gallery = CompactFAISSGallery(self.model_dir / "index", nprobe=nprobe)
            self.reranker = Stage2RerankerEnsemble(wdir / "reranker", device=str(self.device))

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str = "tennisb/guessrAI-1",
        mode: str = "full",
        device: Optional[str] = None,
        nprobe: int = 64,
        cache_dir: Optional[Union[str, Path]] = None,
    ) -> "GuessRAI":
        if mode == "standalone":
            allow = ["weights/geo_enc_0.pt", "weights/s2flow_0.pt"]
        else:
            allow = ["weights/**", "index/**"]
        local_dir = snapshot_download(
            repo_id=repo_id,
            allow_patterns=allow,
            cache_dir=str(cache_dir) if cache_dir else None,
        )
        return cls(local_dir, mode=mode, device=device, nprobe=nprobe)

    @classmethod
    def from_local(
        cls,
        model_dir: Union[str, Path],
        mode: str = "full",
        device: Optional[str] = None,
        nprobe: int = 64,
        local_files_only: bool = False,
    ) -> "GuessRAI":
        return cls(model_dir, mode=mode, device=device, nprobe=nprobe, local_files_only=local_files_only)

    @torch.inference_mode()
    def _sample_flow(
        self,
        flow: SphericalFlowDenoiser,
        enc: GeoEncoder,
        q_towers: Dict[str, np.ndarray],
        n_samples: int = 16,
        n_steps: int = 25,
        cfg_scale: float = 1.8,
    ):
        M = len(q_towers["streetclip"])
        inp = {t: torch.from_numpy(q_towers[t]).to(self.device, dtype=torch.float32) for t in TOWER_ORDER}
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=self.use_amp):
            zi = enc.encode_image(inp, return_aux=False)["z_img"].float()
        cond = torch.cat([inp[t] for t in TOWER_ORDER] + [zi], dim=-1)
        xyz = flow.sample_slerp(cond, n_samples=n_samples, n_steps=n_steps, cfg_scale=cfg_scale)
        lat, lon = ecef_to_latlon_torch(xyz.reshape(M * n_samples, 3))
        slat = lat.view(M, n_samples).cpu().numpy()
        slon = lon.view(M, n_samples).cpu().numpy()
        plat, plon, spread = decode_flow_posterior(slat, slon, radius_km=120.0)
        return slat, slon, plat, plon, spread

    @torch.inference_mode()
    def _encode_query_aux(
        self, enc: GeoEncoder, q_towers: Dict[str, np.ndarray], spread_km: np.ndarray
    ) -> Dict[str, np.ndarray]:
        inp = {t: torch.from_numpy(q_towers[t]).to(self.device, dtype=torch.float32) for t in TOWER_ORDER}
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=self.use_amp):
            out = enc.encode_image(inp, return_aux=True)

        zi = out["z_img"].float().cpu().numpy()
        faiss.normalize_L2(zi)

        p_dom_raw = F.softmax(out["domain_logits"].float(), dim=-1).cpu().numpy()
        if p_dom_raw.shape[1] == 4:
            p_dom = np.stack([p_dom_raw[:, 0] + p_dom_raw[:, 3], p_dom_raw[:, 1], p_dom_raw[:, 2]], axis=1)
        else:
            p_dom = p_dom_raw
        p_loc = F.softmax(out["loc_logits"].float(), dim=-1).cpu().numpy()
        p_ocr = torch.sigmoid(out["ocr_logit"].float()).cpu().numpy()[:, None]
        pd = torch.sigmoid(out["drive_logit"].float()).cpu().numpy()

        pc = F.softmax(out["country_logits"].float(), dim=-1).cpu().numpy()
        c_max = pc.max(axis=1, keepdims=True)
        c_ent = -(pc * np.log(np.clip(pc, 1e-8, 1.0))).sum(axis=1, keepdims=True) / math.log(max(2, pc.shape[1]))

        pcl = F.softmax(out["climate_logits"].float(), dim=-1).cpu().numpy()
        cl_max = pcl.max(axis=1, keepdims=True)

        plc = F.softmax(out["landcover_logits"].float(), dim=-1).cpu().numpy()
        lc_max = plc.max(axis=1, keepdims=True)

        sp_log = np.log1p(np.maximum(spread_km, 0.0))[:, None] / 10.0
        q_meta = np.concatenate(
            [p_dom, p_loc, p_ocr, c_max, c_ent, pd[:, None], cl_max, lc_max, sp_log], axis=1
        ).astype(np.float32)
        return {
            "z_img": zi,
            "q_meta": q_meta,
            "p_country": pc,
            "p_drive": pd,
            "p_climate": pcl,
            "p_landcover": plc,
        }

    @torch.inference_mode()
    def _predict_query_aux_net(self, q_towers: Dict[str, np.ndarray]) -> np.ndarray:
        assert self.query_aux is not None
        M = len(q_towers["streetclip"])
        x = torch.cat(
            [torch.from_numpy(q_towers[t]).to(self.device, dtype=torch.float32) for t in TOWER_ORDER], dim=-1
        )
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=self.use_amp):
            p0 = torch.sigmoid(self.query_aux(x, torch.zeros(M, device=self.device, dtype=torch.long))).float()
            p1 = torch.sigmoid(self.query_aux(x, torch.ones(M, device=self.device, dtype=torch.long))).float()
            p2 = torch.sigmoid(self.query_aux(x, torch.full((M,), 2, device=self.device, dtype=torch.long))).float()
        d_out = (p0[:, 0:1] - p1[:, 0:1]).abs()
        d_fine = (p0[:, 3:4] - p1[:, 3:4]).abs()
        return torch.cat([p0, p1, p2, d_out, d_fine], dim=-1).cpu().numpy().astype(np.float32)

    @torch.inference_mode()
    def predict_batch(
        self,
        images: List[Union[str, Path, Image.Image]],
        five_crop: bool = False,
        decoder: str = "c2f",
    ) -> List[Dict[str, Any]]:
        q_towers = self.vision.extract(images, five_crop=five_crop)
        slat, slon, plat, plon, spread = self._sample_flow(self.flows[0], self.geo_encs[0], q_towers)

        if self.mode == "standalone":
            return [
                {
                    "lat": float(plat[i]),
                    "lon": float(plon[i]),
                    "spread_km": float(spread[i]),
                    "mode": "standalone",
                }
                for i in range(len(images))
            ]

        assert self.gallery is not None and self.reranker is not None
        slat2, slon2, _, _, spread2 = self._sample_flow(self.flows[1], self.geo_encs[1], q_towers)
        half = slat.shape[1] // 2
        dig_lat = np.concatenate([slat[:, :half], slat2[:, : slat.shape[1] - half]], axis=1)
        dig_lon = np.concatenate([slon[:, :half], slon2[:, : slon.shape[1] - half]], axis=1)
        dig_spread = 0.5 * (spread + spread2)

        aux_list = [self._encode_query_aux(enc, q_towers, dig_spread) for enc in self.geo_encs]
        inv_sn = 1.0 / math.sqrt(float(len(aux_list)))
        q_aux = {
            "z_img": (np.concatenate([a["z_img"] for a in aux_list], axis=1) * inv_sn).astype(np.float32),
            "q_meta": np.mean([a["q_meta"] for a in aux_list], axis=0).astype(np.float32),
            "p_country": np.mean([a["p_country"] for a in aux_list], axis=0).astype(np.float32),
            "p_drive": np.mean([a["p_drive"] for a in aux_list], axis=0).astype(np.float32),
            "p_climate": np.mean([a["p_climate"] for a in aux_list], axis=0).astype(np.float32),
            "p_landcover": np.mean([a["p_landcover"] for a in aux_list], axis=0).astype(np.float32),
        }
        q_extra = self._predict_query_aux_net(q_towers)
        q_aux["q_meta"] = np.concatenate([q_aux["q_meta"], q_extra], axis=1).astype(np.float32)

        meta = self.reranker.meta
        ret = self.gallery.search_channels(
            q_aux["z_img"],
            q_towers,
            k_ph=int(meta["k_ph"]),
            k_gsv=int(meta["k_gsv"]),
            k_osv=int(meta["k_osv"]),
            k_gps=int(meta["k_gps"]),
            k_raw=int(meta["k_raw"]),
            k_dino=int(meta["k_dino"]),
            k_inat=int(meta["k_inat"]),
        )
        cands, X, vis_score = self.gallery.build_candidates_and_features(
            ret, dig_lat, dig_lon, q_towers, q_aux, num_channels=int(meta["num_channels"])
        )
        lat, lon, _ = self.reranker.score_and_decode(cands, X, vis_score, q_aux["q_meta"], decoder=decoder)

        return [
            {
                "lat": float(lat[i]),
                "lon": float(lon[i]),
                "spread_km": float(dig_spread[i]),
                "mode": "full",
            }
            for i in range(len(images))
        ]

    def predict(
        self,
        image: Union[str, Path, Image.Image],
        five_crop: bool = False,
        decoder: str = "c2f",
    ) -> Dict[str, Any]:
        return self.predict_batch([image], five_crop=five_crop, decoder=decoder)[0]
