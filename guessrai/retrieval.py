from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, Tuple

import faiss
import lightgbm as lgb
import numpy as np
import torch
from catboost import CatBoostRanker, CatBoostRegressor

from .geo import haversine_km_np, latlon_to_ecef_np, pairwise_dist_km_from_ecef_torch
from .models import PairwiseGeoSetTransformer


def compute_vis4t_score(cand_vis4t: np.ndarray) -> np.ndarray:
    return (
        0.30 * cand_vis4t[:, :, 0]
        + 0.30 * cand_vis4t[:, :, 1]
        + 0.25 * cand_vis4t[:, :, 2]
        + 0.15 * cand_vis4t[:, :, 3]
    ).astype(np.float32)


def soft_decode_from_scores(
    cand_lat: np.ndarray,
    cand_lon: np.ndarray,
    scores: np.ndarray,
    refine_radius_km: float = 35.0,
) -> Tuple[np.ndarray, np.ndarray]:
    M, _ = cand_lat.shape
    pred_lat = np.empty(M, dtype=np.float64)
    pred_lon = np.empty(M, dtype=np.float64)
    for j in range(M):
        best = int(np.argmax(scores[j]))
        dm = haversine_km_np(cand_lat[j, best], cand_lon[j, best], cand_lat[j], cand_lon[j])
        in_c = dm <= refine_radius_km
        if in_c.sum() <= 1:
            pred_lat[j], pred_lon[j] = cand_lat[j, best], cand_lon[j, best]
            continue
        sc = scores[j, in_c]
        w = np.exp(np.clip(sc - sc.max(), -20.0, 0.0))
        w = w / max(w.sum(), 1e-12)
        xyz = (latlon_to_ecef_np(cand_lat[j, in_c], cand_lon[j, in_c]) * w[:, None]).sum(axis=0)
        nrm = np.linalg.norm(xyz)
        if nrm > 1e-8:
            u = xyz / nrm
            pred_lat[j] = math.degrees(math.asin(max(-1.0, min(1.0, float(u[2])))))
            pred_lon[j] = math.degrees(math.atan2(float(u[1]), float(u[0])))
        else:
            pred_lat[j], pred_lon[j] = cand_lat[j, best], cand_lon[j, best]
    return pred_lat, pred_lon


def coarse_to_fine_visual_snap_decode(
    cand_lat: np.ndarray,
    cand_lon: np.ndarray,
    scores: np.ndarray,
    vis_score: np.ndarray,
    cand_chan: np.ndarray,
    coarse_radius_km: float = 35.0,
    snap_radius_km: float = 0.75,
    vis_temp: float = 35.0,
) -> Tuple[np.ndarray, np.ndarray]:
    M, _ = cand_lat.shape
    pred_lat = np.empty(M, dtype=np.float64)
    pred_lon = np.empty(M, dtype=np.float64)
    for j in range(M):
        best = int(np.argmax(scores[j]))
        dm = haversine_km_np(cand_lat[j, best], cand_lon[j, best], cand_lat[j], cand_lon[j])
        in_mode = dm <= coarse_radius_km
        in_mode_gal = in_mode & (cand_chan[j] != 4)

        if in_mode_gal.any():
            gal_idxs = np.where(in_mode_gal)[0]
            v_best = int(gal_idxs[int(np.argmax(vis_score[j, gal_idxs]))])
            dm_f = haversine_km_np(cand_lat[j, v_best], cand_lon[j, v_best], cand_lat[j], cand_lon[j])
            in_f = in_mode_gal & (dm_f <= snap_radius_km)
            vf = vis_score[j, in_f]
            w = np.exp(np.clip((vf - vf.max()) * vis_temp, -25.0, 0.0))
            w = w / max(w.sum(), 1e-12)
            xyz = (latlon_to_ecef_np(cand_lat[j, in_f], cand_lon[j, in_f]) * w[:, None]).sum(axis=0)
            nrm = np.linalg.norm(xyz)
            if nrm > 1e-8:
                u = xyz / nrm
                pred_lat[j] = math.degrees(math.asin(max(-1.0, min(1.0, float(u[2])))))
                pred_lon[j] = math.degrees(math.atan2(float(u[1]), float(u[0])))
                continue

        sc = scores[j, in_mode]
        w = np.exp(np.clip(sc - sc.max(), -20.0, 0.0))
        w = w / max(w.sum(), 1e-12)
        xyz = (latlon_to_ecef_np(cand_lat[j, in_mode], cand_lon[j, in_mode]) * w[:, None]).sum(axis=0)
        nrm = np.linalg.norm(xyz)
        if nrm > 1e-8:
            u = xyz / nrm
            pred_lat[j] = math.degrees(math.asin(max(-1.0, min(1.0, float(u[2])))))
            pred_lon[j] = math.degrees(math.atan2(float(u[1]), float(u[0])))
        else:
            pred_lat[j], pred_lon[j] = cand_lat[j, best], cand_lon[j, best]
    return pred_lat, pred_lon


class CompactFAISSGallery:
    """Compact 14.82M-location multi-channel FAISS index + memory-mapped metadata."""

    def __init__(self, index_dir: Path, nprobe: int = 64):
        self.index_dir = Path(index_dir)
        meta_dir = self.index_dir / "meta"

        self.lat = np.load(meta_dir / "lat.npy", mmap_mode="r")
        self.lon = np.load(meta_dir / "lon.npy", mmap_mode="r")
        self.domain_ids = np.load(meta_dir / "domain_ids.npy", mmap_mode="r")
        self.street_subsource = np.load(meta_dir / "street_subsource.npy", mmap_mode="r")
        self.is_inat = np.load(meta_dir / "is_inat.npy", mmap_mode="r")
        self.gps_weight = np.load(meta_dir / "gps_weight.npy", mmap_mode="r")
        self.log_sigma = np.load(meta_dir / "log_sigma.npy", mmap_mode="r")
        self.country_id = np.load(meta_dir / "country_id.npy", mmap_mode="r")
        self.drive_side = np.load(meta_dir / "drive_side.npy", mmap_mode="r")
        self.climate_id = np.load(meta_dir / "climate_id.npy", mmap_mode="r")
        self.landcover_id = np.load(meta_dir / "landcover_id.npy", mmap_mode="r")
        self.cand_aux = np.load(meta_dir / "cand_aux.npy", mmap_mode="r")

        flags = faiss.IO_FLAG_MMAP | faiss.IO_FLAG_READ_ONLY
        self.idx_ph = faiss.read_index(str(self.index_dir / "zimg_ph.faiss"), flags)
        self.idx_gsv = faiss.read_index(str(self.index_dir / "zimg_gsv.faiss"), flags)
        self.idx_osv = faiss.read_index(str(self.index_dir / "zimg_osv.faiss"), flags)
        self.idx_inat = faiss.read_index(str(self.index_dir / "zimg_inat.faiss"), flags)
        self.idx_gps = faiss.read_index(str(self.index_dir / "zgps.faiss"), flags)
        self.idx_raw = faiss.read_index(str(self.index_dir / "raw_vis.faiss"), flags)
        self.idx_dino = faiss.read_index(str(self.index_dir / "raw_dino.faiss"), flags)

        for ix in (
            self.idx_ph, self.idx_gsv, self.idx_osv, self.idx_inat,
            self.idx_gps, self.idx_raw, self.idx_dino,
        ):
            ix.nprobe = int(nprobe)

    def search_channels(
        self,
        q_z_img: np.ndarray,
        q_towers: Dict[str, np.ndarray],
        k_ph: int = 28,
        k_gsv: int = 16,
        k_osv: int = 20,
        k_gps: int = 16,
        k_raw: int = 16,
        k_dino: int = 16,
        k_inat: int = 16,
    ) -> Dict[str, np.ndarray]:
        qz = np.ascontiguousarray(q_z_img, dtype=np.float32)
        q_raw = np.concatenate([q_towers["streetclip"], q_towers["siglip2"]], axis=1).astype(np.float32)
        q_raw /= np.maximum(np.linalg.norm(q_raw, axis=1, keepdims=True), 1e-6)
        q_raw = np.ascontiguousarray(q_raw)

        q_dino = np.concatenate([q_towers["dino_cls"], q_towers["dino_patch"]], axis=1).astype(np.float32)
        q_dino /= np.maximum(np.linalg.norm(q_dino, axis=1, keepdims=True), 1e-6)
        q_dino = np.ascontiguousarray(q_dino)

        D_ph, I_ph = self.idx_ph.search(qz, k_ph)
        D_gsv, I_gsv = self.idx_gsv.search(qz, k_gsv)
        D_osv, I_osv = self.idx_osv.search(qz, k_osv)
        D_inat, I_inat = self.idx_inat.search(qz, k_inat)
        D_gps, I_gps = self.idx_gps.search(qz, k_gps)
        D_raw, I_raw = self.idx_raw.search(q_raw, k_raw)
        D_dino, I_dino = self.idx_dino.search(q_dino, k_dino)

        return {
            "I_ph": I_ph, "D_ph": D_ph,
            "I_gsv": I_gsv, "D_gsv": D_gsv,
            "I_osv": I_osv, "D_osv": D_osv,
            "I_inat": I_inat, "D_inat": D_inat,
            "I_gps": I_gps, "D_gps": D_gps,
            "I_raw": I_raw, "D_raw": D_raw,
            "I_dino": I_dino, "D_dino": D_dino,
        }

    def reconstruct_4tower_cosines(
        self, q_towers: Dict[str, np.ndarray], cand_ids: np.ndarray
    ) -> np.ndarray:
        M, K = cand_ids.shape
        cos4 = np.zeros((M, K, 4), dtype=np.float32)
        valid = cand_ids >= 0
        if not valid.any():
            return cos4

        uniq, inv = np.unique(cand_ids[valid], return_inverse=True)
        n_u = len(uniq)
        rec_raw = np.empty((n_u, 2176), dtype=np.float32)
        rec_dino = np.empty((n_u, 2048), dtype=np.float32)
        for i, gid in enumerate(uniq):
            rec_raw[i] = self.idx_raw.reconstruct(int(gid))
            rec_dino[i] = self.idx_dino.reconstruct(int(gid))

        g_sc = rec_raw[:, :1024]
        g_sc /= np.maximum(np.linalg.norm(g_sc, axis=1, keepdims=True), 1e-6)
        g_sg = rec_raw[:, 1024:]
        g_sg /= np.maximum(np.linalg.norm(g_sg, axis=1, keepdims=True), 1e-6)
        g_dc = rec_dino[:, :1024]
        g_dc /= np.maximum(np.linalg.norm(g_dc, axis=1, keepdims=True), 1e-6)
        g_dp = rec_dino[:, 1024:]
        g_dp /= np.maximum(np.linalg.norm(g_dp, axis=1, keepdims=True), 1e-6)

        inv_full = np.zeros((M, K), dtype=np.int64)
        inv_full[valid] = inv
        for ti, (tname, g_mat) in enumerate([
            ("dino_cls", g_dc),
            ("dino_patch", g_dp),
            ("siglip2", g_sg),
            ("streetclip", g_sc),
        ]):
            q_t = q_towers[tname].astype(np.float32)
            for j in range(M):
                v_j = valid[j]
                if v_j.any():
                    cos4[j, v_j, ti] = g_mat[inv_full[j, v_j]] @ q_t[j]
        return cos4

    def build_candidates_and_features(
        self,
        ret: Dict[str, np.ndarray],
        flow_lat: np.ndarray,
        flow_lon: np.ndarray,
        q_towers: Dict[str, np.ndarray],
        q_aux: Dict[str, np.ndarray],
        num_channels: int = 8,
    ) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray]:
        M = flow_lat.shape[0]
        k_flow = flow_lat.shape[1]

        chan_blocks = [
            (0, ret["I_ph"], ret["D_ph"]),
            (1, ret["I_gsv"], ret["D_gsv"]),
            (2, ret["I_gps"], ret["D_gps"]),
            (3, ret["I_raw"], ret["D_raw"]),
            (5, ret["I_dino"], ret["D_dino"]),
            (6, ret["I_osv"], ret["D_osv"]),
            (7, ret["I_inat"], ret["D_inat"]),
        ]
        lat_parts, lon_parts, sim_parts, ch_parts, rank_parts, id_parts = [], [], [], [], [], []
        for ch_id, I_ch, D_ch in chan_blocks:
            k = I_ch.shape[1]
            lat_parts.append(self.lat[I_ch].astype(np.float64))
            lon_parts.append(self.lon[I_ch].astype(np.float64))
            sim_parts.append(D_ch.astype(np.float32))
            ch_parts.append(np.full((M, k), ch_id, dtype=np.int32))
            rank_parts.append(np.broadcast_to(np.linspace(0.0, 1.0, k, dtype=np.float32)[None, :], (M, k)))
            id_parts.append(I_ch.astype(np.int64))

        lat_parts.append(flow_lat.astype(np.float64))
        lon_parts.append(flow_lon.astype(np.float64))
        sim_parts.append(np.zeros((M, k_flow), dtype=np.float32))
        ch_parts.append(np.full((M, k_flow), 4, dtype=np.int32))
        rank_parts.append(np.full((M, k_flow), 0.5, dtype=np.float32))
        id_parts.append(np.full((M, k_flow), -1, dtype=np.int64))

        cands = {
            "cand_lat": np.concatenate(lat_parts, axis=1),
            "cand_lon": np.concatenate(lon_parts, axis=1),
            "cand_sim": np.concatenate(sim_parts, axis=1),
            "cand_chan": np.concatenate(ch_parts, axis=1),
            "cand_rank": np.concatenate(rank_parts, axis=1),
            "cand_ids": np.concatenate(id_parts, axis=1),
        }

        cand_ids = cands["cand_ids"]
        K = cand_ids.shape[1]
        valid = cand_ids >= 0
        safe = np.maximum(cand_ids, 0)

        # 4-tower cosines + candidate metadata
        cand_vis4t = self.reconstruct_4tower_cosines(q_towers, cand_ids)
        vis_score = compute_vis4t_score(cand_vis4t)

        cmeta = np.zeros((M, K, 11), dtype=np.float32)
        dom = self.domain_ids[safe]
        ssub = self.street_subsource[safe]
        is_in = (self.is_inat[safe] == 1) & valid
        cmeta[:, :, 0] = (((dom == 0) | (dom == 3)) & (~is_in) & valid).astype(np.float32)
        cmeta[:, :, 1] = ((dom == 1) & valid).astype(np.float32)
        cmeta[:, :, 2] = ((ssub == 0) & valid).astype(np.float32)
        cmeta[:, :, 3] = ((ssub == 1) & valid).astype(np.float32)
        cmeta[:, :, 4] = np.where(valid, self.gps_weight[safe].astype(np.float32), 0.50)
        cmeta[:, :, 5] = np.where(valid, self.log_sigma[safe].astype(np.float32), 0.50)
        cmeta[:, :, 6] = is_in.astype(np.float32)
        c_aux = self.cand_aux[safe].astype(np.float32)
        cmeta[:, :, 7] = np.where(valid, c_aux[:, :, 0], 0.5)
        cmeta[:, :, 8] = np.where(valid, c_aux[:, :, 1], 0.0)
        cmeta[:, :, 9] = np.where(valid, c_aux[:, :, 2], 0.5)
        cmeta[:, :, 10] = np.where(valid, c_aux[:, :, 3], 0.5)

        # Geographic attribute agreement
        geo_ag = np.zeros((M, K, 5), dtype=np.float32)
        geo_ag[:, :, 2] = 0.5
        cid = self.country_id[safe]
        drv = self.drive_side[safe]
        clm = self.climate_id[safe]
        lcv = self.landcover_id[safe]
        rows = np.arange(M)[:, None]

        if q_aux["p_country"] is not None:
            m_c = valid & (cid >= 0) & (cid < q_aux["p_country"].shape[1])
            if m_c.any():
                geo_ag[:, :, 0] = np.where(m_c, q_aux["p_country"][rows, np.where(m_c, cid, 0)], 0.0)
                geo_ag[:, :, 1] = m_c.astype(np.float32)
        pd = q_aux["p_drive"][:, None]
        geo_ag[:, :, 2] = np.where(valid & (drv == 1), pd, np.where(valid & (drv == 0), 1.0 - pd, 0.5))
        if q_aux["p_climate"] is not None:
            m_cl = valid & (clm >= 0) & (clm < q_aux["p_climate"].shape[1])
            if m_cl.any():
                geo_ag[:, :, 3] = np.where(m_cl, q_aux["p_climate"][rows, np.where(m_cl, clm, 0)], 0.0)
        if q_aux["p_landcover"] is not None:
            m_lc = valid & (lcv >= 0) & (lcv < q_aux["p_landcover"].shape[1])
            if m_lc.any():
                geo_ag[:, :, 4] = np.where(m_lc, q_aux["p_landcover"][rows, np.where(m_lc, lcv, 0)], 0.0)

        # Assemble 93-dim feature tensor [M, K, 93]
        q_meta = q_aux["q_meta"]
        Q = q_meta.shape[1]
        F_dim = num_channels + 4 + 5 + 3 * 7 + 9 + 11 + 5 + Q
        X = np.empty((M, K, F_dim), dtype=np.float32)

        radii_all = (1.0, 10.0, 50.0, 200.0, 750.0)
        radii_sub = (5.0, 50.0, 250.0)
        radii_fine = (1.0, 10.0, 50.0)

        for j in range(M):
            dm = haversine_km_np(
                cands["cand_lat"][j, :, None], cands["cand_lon"][j, :, None],
                cands["cand_lat"][j, None, :], cands["cand_lon"][j, None, :],
            ).astype(np.float32)
            sim = cands["cand_sim"][j]
            ch = cands["cand_chan"][j]
            non_dig_m = ch != 4
            s_max_all = float(sim[non_dig_m].max()) if non_dig_m.any() else 0.0
            w_sim = np.exp(np.clip((sim - s_max_all) * 18.0, -25.0, 0.0)).astype(np.float32)
            w_sim = np.where(ch == 4, 0.35, w_sim)

            cm = cmeta[j]
            is_ph = ((cm[:, 0] > 0.5) | (cm[:, 1] > 0.5)).astype(np.float32)
            is_gsv = cm[:, 2]
            is_osv = cm[:, 3]
            is_street = np.clip(is_gsv + is_osv, 0.0, 1.0)
            is_dig = (ch == 4).astype(np.float32)

            feats = [(ch == c_id).astype(np.float32) for c_id in range(num_channels)]
            non_dig = sim[non_dig_m]
            s_max = float(non_dig.max()) if len(non_dig) else 0.0
            s_mean = float(non_dig.mean()) if len(non_dig) else 0.0
            feats.extend([
                sim.astype(np.float32),
                (sim - s_max).astype(np.float32),
                (sim - s_mean).astype(np.float32),
                cands["cand_rank"][j].astype(np.float32),
            ])

            for r in radii_all:
                feats.append((np.exp(-0.5 * (dm / r) ** 2) * w_sim[None, :]).sum(axis=1))

            for mask_w in (w_sim * is_gsv, w_sim * is_osv, w_sim * is_street, w_sim * is_ph, is_dig, w_sim * cm[:, 6]):
                for r in radii_sub:
                    feats.append((np.exp(-0.5 * (dm / r) ** 2) * mask_w[None, :]).sum(axis=1))

            is_dino = (ch == 5).astype(np.float32)
            d_sim = sim[ch == 5]
            d_max = float(d_sim.max()) if len(d_sim) else 0.0
            w_dino = np.exp(np.clip((sim - d_max) * 20.0, -25.0, 0.0)).astype(np.float32) * is_dino
            for r in radii_fine:
                feats.append((np.exp(-0.5 * (dm / r) ** 2) * w_dino[None, :]).sum(axis=1))

            v4 = cand_vis4t[j]
            vs = vis_score[j]
            vs_gal = vs[non_dig_m]
            v_max = float(vs_gal.max()) if len(vs_gal) else 0.0
            for ti in range(4):
                feats.append(v4[:, ti])
            feats.append(vs)
            feats.append(np.where(non_dig_m, vs - v_max, -1.0).astype(np.float32))
            w_v4 = np.where(non_dig_m, np.exp(np.clip((vs - v_max) * 22.0, -25.0, 0.0)), 0.0).astype(np.float32)
            for r in radii_fine:
                feats.append((np.exp(-0.5 * (dm / r) ** 2) * w_v4[None, :]).sum(axis=1))

            for mi in range(11):
                feats.append(cm[:, mi])
            for gi in range(5):
                feats.append(geo_ag[j, :, gi])

            q_mat = np.broadcast_to(q_meta[j][None, :], (K, Q))
            X[j] = np.concatenate([np.stack(feats, axis=-1), q_mat], axis=-1)

        return cands, X, vis_score


class Stage2RerankerEnsemble:
    """4-way reranker ensemble: LightGBM + CatBoost + CatBoostRanker + SetTransformer."""

    def __init__(self, reranker_dir: Path, device: str = "cuda"):
        self.device = torch.device(device)
        rdir = Path(reranker_dir)
        self.meta = json.loads((rdir / "meta.json").read_text())
        self.n_folds = int(self.meta["n_folds"])
        self.in_dim = int(self.meta["in_dim"])

        self.lgb_models = []
        self.cb_models = []
        self.cbr_models = []
        self.st_models = []

        for fold in range(self.n_folds):
            self.lgb_models.append(lgb.Booster(model_file=str(rdir / f"lgb_fold{fold}.txt")))

            cb = CatBoostRegressor()
            cb.load_model(str(rdir / f"cb_fold{fold}.cbm"))
            self.cb_models.append(cb)

            cbr = CatBoostRanker()
            cbr.load_model(str(rdir / f"cbr_fold{fold}.cbm"))
            self.cbr_models.append(cbr)

            ck = torch.load(rdir / f"settrans_fold{fold}.pt", map_location="cpu", weights_only=False)
            net = PairwiseGeoSetTransformer(**ck["config"]).to(self.device).eval()
            net.load_state_dict(ck["state_dict"], strict=True)
            mu = torch.as_tensor(ck["mu"], device=self.device, dtype=torch.float32)
            sd = torch.as_tensor(ck["sd"], device=self.device, dtype=torch.float32)
            self.st_models.append((net, mu, sd))

    @torch.inference_mode()
    def score_and_decode(
        self,
        cands: Dict[str, np.ndarray],
        X: np.ndarray,
        vis_score: np.ndarray,
        q_meta: np.ndarray,
        decoder: str = "c2f",
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        M, K, F_dim = X.shape
        X_flat = X.reshape(-1, F_dim)
        cand_ecef = latlon_to_ecef_np(
            cands["cand_lat"].reshape(-1), cands["cand_lon"].reshape(-1)
        ).reshape(M, K, 3)

        sc_lgb = np.zeros((M, K), dtype=np.float32)
        sc_cb = np.zeros((M, K), dtype=np.float32)
        sc_cbr = np.zeros((M, K), dtype=np.float32)
        sc_tr = np.zeros((M, K), dtype=np.float32)

        eb_t = torch.from_numpy(cand_ecef).to(self.device)
        db_t = pairwise_dist_km_from_ecef_torch(eb_t)
        xb_raw = torch.from_numpy(X).to(self.device)

        for fold in range(self.n_folds):
            sc_lgb += self.lgb_models[fold].predict(X_flat).reshape(M, K).astype(np.float32) / self.n_folds
            sc_cb += self.cb_models[fold].predict(X_flat).reshape(M, K).astype(np.float32) / self.n_folds
            sc_cbr += self.cbr_models[fold].predict(X_flat).reshape(M, K).astype(np.float32) / self.n_folds

            net, mu, sd = self.st_models[fold]
            xb = ((xb_raw - mu) / sd).clamp(-8.0, 8.0)
            sc_tr += net(xb, db_t).cpu().numpy().astype(np.float32) / self.n_folds

        def _zscore(s: np.ndarray) -> np.ndarray:
            return (s - s.mean(axis=1, keepdims=True)) / np.maximum(s.std(axis=1, keepdims=True), 1e-4)

        wp = [float(v) for v in self.meta["mean_w_photo"]]
        ws = [float(v) for v in self.meta["mean_w_street"]]
        p_st = np.clip(q_meta[:, 2], 0.0, 1.0).astype(np.float32)[:, None]

        wl = (1.0 - p_st) * wp[0] + p_st * ws[0]
        wc = (1.0 - p_st) * wp[1] + p_st * ws[1]
        wr = (1.0 - p_st) * wp[2] + p_st * ws[2]
        wt = (1.0 - p_st) * wp[3] + p_st * ws[3]
        sc_hyb = wl * _zscore(sc_lgb) + wc * _zscore(sc_cb) + wr * _zscore(sc_cbr) + wt * _zscore(sc_tr)

        if decoder == "r35":
            lat, lon = soft_decode_from_scores(cands["cand_lat"], cands["cand_lon"], sc_hyb, refine_radius_km=35.0)
        else:
            lat, lon = coarse_to_fine_visual_snap_decode(
                cands["cand_lat"], cands["cand_lon"], sc_hyb, vis_score, cands["cand_chan"],
                coarse_radius_km=35.0, snap_radius_km=0.75, vis_temp=35.0,
            )
        return lat, lon, sc_hyb
