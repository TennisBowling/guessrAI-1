from __future__ import annotations

import math
from typing import Tuple

import numpy as np
import torch

EARTH_RADIUS_KM = 6371.0088


def haversine_km_np(
    lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray
) -> np.ndarray:
    p1 = np.radians(lat1)
    p2 = np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp * 0.5) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl * 0.5) ** 2
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.minimum(1.0, np.sqrt(np.maximum(0.0, a))))


def latlon_to_ecef_np(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    p = np.radians(lat)
    l = np.radians(lon)
    cp = np.cos(p)
    return np.stack([cp * np.cos(l), cp * np.sin(l), np.sin(p)], axis=-1).astype(np.float32)


def ecef_to_latlon_np(xyz: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    norm = np.linalg.norm(xyz, axis=-1, keepdims=True)
    u = xyz / np.maximum(norm, 1e-8)
    lat = np.degrees(np.arcsin(np.clip(u[..., 2], -1.0, 1.0)))
    lon = np.degrees(np.arctan2(u[..., 1], u[..., 0]))
    return lat, lon


def ecef_to_latlon_torch(xyz: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    u = xyz / xyz.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    lat = torch.rad2deg(torch.arcsin(u[..., 2].clamp(-1.0, 1.0)))
    lon = torch.rad2deg(torch.atan2(u[..., 1], u[..., 0]))
    return lat, lon


def pairwise_dist_km_from_ecef_torch(ecef_b: torch.Tensor) -> torch.Tensor:
    d_chord = torch.cdist(ecef_b, ecef_b, p=2.0, compute_mode="donot_use_mm_for_euclid_dist")
    return 2.0 * EARTH_RADIUS_KM * torch.arcsin((0.5 * d_chord).clamp(0.0, 1.0))


def fibonacci_sphere(n_points: int) -> np.ndarray:
    idx = np.arange(n_points, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / n_points)
    golden = (1.0 + math.sqrt(5.0)) / 2.0
    theta = 2.0 * math.pi * idx / golden
    x = np.sin(phi) * np.cos(theta)
    y = np.sin(phi) * np.sin(theta)
    z = np.cos(phi)
    return np.stack([x, y, z], axis=-1).astype(np.float32)


def decode_flow_posterior(
    samples_lat: np.ndarray,
    samples_lon: np.ndarray,
    radius_km: float = 120.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    M, _ = samples_lat.shape
    pred_lat = np.empty(M, dtype=np.float64)
    pred_lon = np.empty(M, dtype=np.float64)
    spread_km = np.empty(M, dtype=np.float32)

    for j in range(M):
        dm = haversine_km_np(
            samples_lat[j, :, None], samples_lon[j, :, None],
            samples_lat[j, None, :], samples_lon[j, None, :],
        )
        scores = np.exp(-0.5 * (dm / (radius_km * 0.5)) ** 2).sum(axis=1)
        best = int(np.argmax(scores))
        in_c = dm[best] <= radius_km
        xyz = latlon_to_ecef_np(samples_lat[j, in_c], samples_lon[j, in_c]).mean(axis=0)
        nrm = np.linalg.norm(xyz)
        if nrm > 1e-8:
            u = xyz / nrm
            pred_lat[j] = math.degrees(math.asin(max(-1.0, min(1.0, float(u[2])))))
            pred_lon[j] = math.degrees(math.atan2(float(u[1]), float(u[0])))
        else:
            pred_lat[j], pred_lon[j] = samples_lat[j, best], samples_lon[j, best]
        spread_km[j] = float(np.median(dm[best]))
    return pred_lat, pred_lon, spread_km
