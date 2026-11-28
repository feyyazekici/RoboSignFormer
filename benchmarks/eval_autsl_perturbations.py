#!/usr/bin/env python3
"""Reproducible AUTSL Unseen-Signer Evaluation & Perturbation Suite for RoboSignFormer.

Evaluates the 1.74M-parameter distilled ONNX student (and optional 3-seed PyTorch teachers)
on the official AUTSL unseen-signer test split (3,742 videos, 226 classes) across:
  1. Standard clean evaluation (1x single-pass vs. 2x mirror TTA) with 95% bootstrap CIs.
  2. Horizontal mirroring perturbation (simulated left-handed / opposite-hand signing):
     - Single-pass (1x) intrinsic invariance from training augmentation (p_flip=0.35)
     - Dual-pass max-confidence TTA (2x, live pipeline default)
     - Original-vs-mirrored prediction agreement rate (%)
  3. Facial landmark occlusion perturbations:
     - Full face dropout (landmarks 8..37 = 0 -> face_ok = 0, complete FaceLandmarker miss)
     - Lower-face / surgical-mask region dropout (nose/lips/chin/cheeks = 0, brows/eyes kept)
  4. Temporal gap interpolation ablation under 10% simulated hand-tracking frame drops.
  5. End-to-end CPU latency profiling (MediaPipe 3-task VIDEO mode + ONNX Runtime batch=1).

Usage:
    python benchmarks/eval_autsl_perturbations.py \
        --landmarks path/to/test_landmarks_32x80x3.npy \
        --labels path/to/test_labels.npy
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np
import onnxruntime as ort

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from robosignformer.pipeline import RoboSignFormerPipeline  # noqa: E402

SLICE_POSE = RoboSignFormerPipeline.SLICE_POSE
SLICE_FACE = RoboSignFormerPipeline.SLICE_FACE
SLICE_LH = RoboSignFormerPipeline.SLICE_LH
SLICE_RH = RoboSignFormerPipeline.SLICE_RH
_mirror_seq80 = RoboSignFormerPipeline._mirror_seq80


def clean_single_sequence(raw_seq: np.ndarray) -> np.ndarray:
    seq = raw_seq.astype(np.float32, copy=True)
    t_len = seq.shape[0]
    seq[:, SLICE_POSE] = RoboSignFormerPipeline._interpolate_group(seq[:, SLICE_POSE], max_gap=t_len, fill_edges=True)
    seq[:, SLICE_FACE] = RoboSignFormerPipeline._interpolate_group(seq[:, SLICE_FACE], max_gap=t_len, fill_edges=True)
    seq[:, SLICE_LH] = RoboSignFormerPipeline._interpolate_group(seq[:, SLICE_LH], max_gap=5, fill_edges=False)
    seq[:, SLICE_RH] = RoboSignFormerPipeline._interpolate_group(seq[:, SLICE_RH], max_gap=5, fill_edges=False)
    return seq

# Lower-face indices in the 80-landmark layout:
# Midline nose/lips/chin: [11..17] (MediaPipe FaceMesh 1, 2, 0, 13, 14, 17, 152)
# Symmetric mouth/cheek/jaw pairs: [32..37] (MediaPipe FaceMesh 61,291, 50,280, 234,454)
LOWER_FACE_MASK_INDICES = [11, 12, 13, 14, 15, 16, 17, 32, 33, 34, 35, 36, 37]

# Representative signs with strong facial/mouth/head-contact cues in TID
FACE_ANCHORED_WORDS = [
    "aglamak", "gulmek", "dede", "baba", "anne", "ataturk",
    "erkek", "kiz", "akilli", "akilsiz", "yemek", "icmek",
    "corba", "seker", "bal", "dis", "goz", "kulak", "burun", "hasta",
]


def _get_cpu_name() -> str:
    if platform.system() == "Windows":
        try:
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command",
                 "(Get-CimInstance Win32_Processor | Select-Object -First 1).Name"],
                text=True,
                timeout=5,
            ).strip()
            if out:
                return out
        except Exception:
            pass
    return platform.processor() or platform.machine()


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def _macro_f1(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 226) -> float:
    f1s = []
    for c in range(num_classes):
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s) * 100.0)


def _bootstrap_acc_ci(
    correct_mask: np.ndarray, n_boot: int = 1000, seed: int = 42
) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(correct_mask)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = correct_mask[idx].mean(axis=1) * 100.0
    low, high = np.percentile(means, [2.5, 97.5])
    return round(float(low), 2), round(float(high), 2)


def _run_onnx_batched(
    sess: ort.InferenceSession,
    in_name: str,
    arr: np.ndarray,
    batch_size: int = 64,
) -> np.ndarray:
    logits_list = []
    for i in range(0, len(arr), batch_size):
        batch = np.ascontiguousarray(arr[i : i + batch_size], dtype=np.float32)
        out = sess.run(None, {in_name: batch})[0]
        logits_list.append(out)
    return np.concatenate(logits_list, axis=0)


def _metrics_from_probs(
    probs: np.ndarray, y_true: np.ndarray, compute_ci: bool = True
) -> Dict[str, object]:
    preds = np.argmax(probs, axis=1)
    corr1_mask = preds == y_true
    top5 = np.argsort(probs, axis=1)[:, -5:]
    corr5_mask = np.any(top5 == y_true[:, None], axis=1)
    res: Dict[str, object] = {
        "top1_acc": round(float(corr1_mask.mean() * 100.0), 2),
        "top5_acc": round(float(corr5_mask.mean() * 100.0), 2),
        "macro_f1": round(_macro_f1(y_true, preds, probs.shape[1]), 2),
        "num_correct_top1": int(corr1_mask.sum()),
        "num_samples": int(len(y_true)),
        "has_nan_or_inf": bool(not np.all(np.isfinite(probs))),
    }
    if compute_ci:
        ci_low, ci_high = _bootstrap_acc_ci(corr1_mask)
        res["top1_ci95"] = [ci_low, ci_high]
    return res


def _clean_all(raw_arr: np.ndarray) -> np.ndarray:
    out = np.empty(raw_arr.shape, dtype=np.float32)
    for i in range(len(raw_arr)):
        out[i] = clean_single_sequence(raw_arr[i])
    return out


def _mirror_all(arr: np.ndarray) -> np.ndarray:
    out = np.empty_like(arr, dtype=np.float32)
    for i in range(len(arr)):
        out[i] = _mirror_seq80(arr[i])
    return out


def _dual_max_tta(probs_a: np.ndarray, probs_b: np.ndarray) -> np.ndarray:
    choose_a = np.max(probs_a, axis=1, keepdims=True) >= np.max(probs_b, axis=1, keepdims=True)
    return np.where(choose_a, probs_a, probs_b)


def _evaluate_pytorch_teachers(
    teacher_dir: Path, test_clean: np.ndarray, y_true: np.ndarray
) -> Optional[Dict[str, object]]:
    seed_files = {
        42: teacher_dir / "robosignformer_seed42.pt",
        123: teacher_dir / "robosignformer_seed123.pt",
        2026: teacher_dir / "robosignformer_seed2026.pt",
    }
    if not all(p.is_file() for p in seed_files.values()):
        return None

    try:
        import torch
        import torch.nn as nn
    except ImportError:
        return None

    with open(REPO_ROOT / "models" / "robosignformer_config.json", encoding="utf-8") as f:
        cfg = json.load(f)
    all_bones = cfg["bones_52"]

    class RoboSignFeatureEngineer(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("default_center", torch.tensor([0.5, 0.5, 0.0]).view(1, 1, 1, 3))
            self.register_buffer("bone_p", torch.tensor([p for p, _ in all_bones], dtype=torch.long))
            self.register_buffer("bone_c", torch.tensor([c for _, c in all_bones], dtype=torch.long))
            self.register_buffer("face_L_idx", torch.tensor([9, 28, 12, 14, 17, 34], dtype=torch.long))
            self.register_buffer("face_R_idx", torch.tensor([9, 29, 12, 14, 17, 35], dtype=torch.long))
            self.register_buffer("lh_tip_idx", torch.tensor([42, 46], dtype=torch.long))
            self.register_buffer("rh_tip_idx", torch.tensor([63, 67], dtype=torch.long))
            self.register_buffer("ih_L_idx", torch.tensor([38, 42, 46], dtype=torch.long))
            self.register_buffer("ih_R_idx", torch.tensor([59, 63, 67], dtype=torch.long))
            self.register_buffer("expr_a_idx", torch.tensor([14, 32, 20, 21, 28, 29], dtype=torch.long))
            self.register_buffer("expr_b_idx", torch.tensor([15, 33, 28, 29, 30, 31], dtype=torch.long))

        @staticmethod
        def _safe_norm(v):
            return torch.sqrt((v * v).sum(dim=-1) + 1e-4)

        def forward(self, x):
            b, t, _, _ = x.shape
            pt_valid = (x.abs().sum(dim=-1, keepdim=True) > 1e-4).float()
            pose_ok = (pt_valid[:, :, 0:8, 0].sum(dim=-1, keepdim=True) > 0.5).float()
            face_ok = (pt_valid[:, :, 8:38, 0].sum(dim=-1, keepdim=True) > 0.5).float()
            lh_ok = (pt_valid[:, :, 38:59, 0].sum(dim=-1, keepdim=True) > 0.5).float()
            rh_ok = (pt_valid[:, :, 59:80, 0].sum(dim=-1, keepdim=True) > 0.5).float()

            mid_sh = 0.5 * (x[:, :, 0, :] + x[:, :, 1, :])
            denom = pose_ok.sum(dim=1, keepdim=True).clamp(min=1.0)
            has_pose = (pose_ok.sum(dim=1, keepdim=True) > 0.5).unsqueeze(-1)
            mean_center = ((mid_sh * pose_ok).sum(dim=1, keepdim=True) / denom).unsqueeze(2)
            center = torch.where(has_pose, mean_center, self.default_center)

            sh_dist = torch.sqrt(((x[:, :, 0, :2] - x[:, :, 1, :2]) ** 2).sum(dim=-1, keepdim=True) + 1e-4)
            mean_scale = ((sh_dist * pose_ok).sum(dim=1, keepdim=True) / denom).unsqueeze(-1).clamp(min=0.05)
            scale = torch.where(has_pose, mean_scale, torch.full_like(mean_scale, 0.25))
            norm_g = ((x - center) / scale) * pt_valid

            lh_raw, rh_raw = x[:, :, 38:59, :], x[:, :, 59:80, :]
            lh_sc = torch.sqrt(((lh_raw[:, :, 9:10, :] - lh_raw[:, :, 0:1, :]) ** 2).sum(dim=-1, keepdim=True) + 1e-4).clamp(min=0.02)
            rh_sc = torch.sqrt(((rh_raw[:, :, 9:10, :] - rh_raw[:, :, 0:1, :]) ** 2).sum(dim=-1, keepdim=True) + 1e-4).clamp(min=0.02)
            lh_local = ((lh_raw - lh_raw[:, :, 0:1, :]) / lh_sc) * lh_ok.unsqueeze(-1)
            rh_local = ((rh_raw - rh_raw[:, :, 0:1, :]) / rh_sc) * rh_ok.unsqueeze(-1)

            p_pts = norm_g.index_select(2, self.bone_p)
            c_pts = norm_g.index_select(2, self.bone_c)
            b_valid = pt_valid.index_select(2, self.bone_p) * pt_valid.index_select(2, self.bone_c)
            bone_vec = (c_pts - p_pts) * b_valid
            bone_len = torch.sqrt((bone_vec * bone_vec).sum(dim=-1, keepdim=True) + 1e-4)
            bone_dir = (bone_vec / bone_len) * b_valid

            j_both = pt_valid[:, 1:] * pt_valid[:, :-1]
            joint_vel = torch.cat([torch.zeros_like(norm_g[:, :1]), (norm_g[:, 1:] - norm_g[:, :-1]) * j_both], dim=1)
            b_both = b_valid[:, 1:] * b_valid[:, :-1]
            bone_vel = torch.cat([torch.zeros_like(bone_vec[:, :1]), (bone_vec[:, 1:] - bone_vec[:, :-1]) * b_both], dim=1)

            face_l = norm_g.index_select(2, self.face_L_idx)
            face_r = norm_g.index_select(2, self.face_R_idx)
            lh_tips = norm_g.index_select(2, self.lh_tip_idx)
            rh_tips = norm_g.index_select(2, self.rh_tip_idx)

            lh_f_dist = self._safe_norm(lh_tips.unsqueeze(3) - face_l.unsqueeze(2)).reshape(b, t, 12) * (lh_ok * face_ok)
            rh_f_dist = self._safe_norm(rh_tips.unsqueeze(3) - face_r.unsqueeze(2)).reshape(b, t, 12) * (rh_ok * face_ok)
            inter_h = self._safe_norm(norm_g.index_select(2, self.ih_L_idx) - norm_g.index_select(2, self.ih_R_idx)) * (lh_ok * rh_ok)
            expr = self._safe_norm(norm_g.index_select(2, self.expr_a_idx) - norm_g.index_select(2, self.expr_b_idx)) * face_ok

            presence = torch.cat([pose_ok, face_ok, lh_ok, rh_ok], dim=-1)
            s_bf = torch.cat([norm_g[:, :, :38, :].reshape(b, t, 114), expr], dim=-1)
            s_hand = torch.cat([norm_g[:, :, 38:, :].reshape(b, t, 126), lh_local.reshape(b, t, 63), rh_local.reshape(b, t, 63), lh_f_dist, rh_f_dist, inter_h], dim=-1)
            s_bone = torch.cat([bone_vec.reshape(b, t, 156), bone_dir.reshape(b, t, 156)], dim=-1)
            s_mot = torch.cat([joint_vel.reshape(b, t, 240), bone_vel.reshape(b, t, 156), presence], dim=-1)
            return s_bf, s_hand, s_bone, s_mot, presence

    class MultiScaleTemporalConv(nn.Module):
        def __init__(self, d_model, groups=8, dropout=0.15):
            super().__init__()
            self.conv3 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=groups)
            self.conv5 = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2, groups=groups)
            self.pw_conv = nn.Conv1d(d_model, d_model, kernel_size=1)
            self.act = nn.GELU()
            self.drop = nn.Dropout(dropout)
            self.norm = nn.LayerNorm(d_model)

        def forward(self, x):
            xt = x.transpose(1, 2)
            h = self.act(self.conv3(xt) + self.conv5(xt))
            h = self.drop(self.pw_conv(h)).transpose(1, 2)
            return self.norm(x + h)

    class RoboSignFormerNet(nn.Module):
        def __init__(self, num_classes=226, max_len=32, d_model=192, nhead=6, num_layers=4, ffn_dim=512, dropout=0.3):
            super().__init__()
            self.feat_eng = RoboSignFeatureEngineer()
            self.stem_bf = nn.Sequential(nn.Linear(120, 64), nn.LayerNorm(64), nn.GELU())
            self.stem_hand = nn.Sequential(nn.Linear(279, 96), nn.LayerNorm(96), nn.GELU())
            self.stem_bone = nn.Sequential(nn.Linear(312, 96), nn.LayerNorm(96), nn.GELU())
            self.stem_mot = nn.Sequential(nn.Linear(400, 96), nn.LayerNorm(96), nn.GELU())
            self.fusion = nn.Sequential(nn.Linear(352, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(dropout * 0.5))
            self.local_conv = MultiScaleTemporalConv(d_model, groups=8, dropout=dropout * 0.5)
            self.pos_embed = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=nhead, dim_feedforward=ffn_dim,
                dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
            self.final_norm = nn.LayerNorm(d_model)
            self.attn_pool = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.Tanh(), nn.Linear(d_model // 2, 1))
            self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(dropout * 0.5), nn.Linear(d_model, num_classes))

        def forward(self, x):
            s_bf, s_hand, s_bone, s_mot, presence = self.feat_eng(x)
            h = torch.cat([self.stem_bf(s_bf), self.stem_hand(s_hand), self.stem_bone(s_bone), self.stem_mot(s_mot)], dim=-1)
            h = self.local_conv(self.fusion(h)) + self.pos_embed[:, : h.size(1), :]
            h = self.final_norm(self.encoder(h))
            attn_scores = self.attn_pool(h)
            frame_valid = presence.sum(dim=-1, keepdim=True) > 0.5
            any_valid = frame_valid.any(dim=1, keepdim=True)
            masked_scores = torch.where(frame_valid | (~any_valid), attn_scores, torch.full_like(attn_scores, -1e4))
            attn_weights = torch.softmax(masked_scores, dim=1)
            return self.classifier((h * attn_weights).sum(dim=1))

    x_tensor = torch.from_numpy(test_clean)
    per_seed = {}
    ens_probs = np.zeros((len(y_true), 226), dtype=np.float64)

    for seed, path in seed_files.items():
        net = RoboSignFormerNet()
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        net.eval()
        probs_chunks = []
        with torch.no_grad():
            for i in range(0, len(x_tensor), 128):
                logits = net(x_tensor[i : i + 128])
                probs_chunks.append(torch.softmax(logits, dim=1).numpy())
        s_probs = np.concatenate(probs_chunks, axis=0)
        ens_probs += s_probs / len(seed_files)
        per_seed[str(seed)] = _metrics_from_probs(s_probs, y_true, compute_ci=True)

    top1_vals = [per_seed[k]["top1_acc"] for k in per_seed]
    top5_vals = [per_seed[k]["top5_acc"] for k in per_seed]
    return {
        "per_seed": per_seed,
        "mean_top1": round(float(np.mean(top1_vals)), 2),
        "std_top1": round(float(np.std(top1_vals)), 2),
        "mean_top5": round(float(np.mean(top5_vals)), 2),
        "std_top5": round(float(np.std(top5_vals)), 2),
        "ensemble_3seed": _metrics_from_probs(ens_probs.astype(np.float32), y_true, compute_ci=True),
    }


def _profile_latency(
    sess: ort.InferenceSession, in_name: str, sample_seq: np.ndarray, models_dir: Path
) -> Dict[str, object]:
    single = np.ascontiguousarray(sample_seq[None, ...], dtype=np.float32)
    for _ in range(15):
        sess.run(None, {in_name: single})

    onnx_1x_ms = []
    onnx_2x_ms = []
    for _ in range(200):
        t0 = time.perf_counter()
        sess.run(None, {in_name: single})
        onnx_1x_ms.append((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        mir = np.ascontiguousarray(_mirror_seq80(sample_seq)[None, ...], dtype=np.float32)
        sess.run(None, {in_name: single})
        sess.run(None, {in_name: mir})
        onnx_2x_ms.append((time.perf_counter() - t1) * 1000.0)

    # Profile MediaPipe 3-task VIDEO mode at 640x480 (use model_asset_buffer for Unicode path safety)
    pose_buf = (models_dir / "pose_landmarker.task").read_bytes()
    face_buf = (models_dir / "face_landmarker.task").read_bytes()
    hand_buf = (models_dir / "hand_landmarker.task").read_bytes()

    pose_det = mp_vision.PoseLandmarker.create_from_options(
        mp_vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_buffer=pose_buf),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_poses=1,
        )
    )
    face_det = mp_vision.FaceLandmarker.create_from_options(
        mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_buffer=face_buf),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_faces=1,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
    )
    hand_det = mp_vision.HandLandmarker.create_from_options(
        mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_buffer=hand_buf),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=2,
        )
    )

    rng = np.random.default_rng(123)
    dummy_rgb = rng.integers(40, 210, size=(480, 640, 3), dtype=np.uint8)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=dummy_rgb)
    for i in range(10):
        ts = (i + 1) * 33
        pose_det.detect_for_video(mp_img, ts)
        face_det.detect_for_video(mp_img, ts)
        hand_det.detect_for_video(mp_img, ts)

    pose_ms, face_ms, hand_ms, mp_total_ms = [], [], [], []
    for i in range(60):
        ts = (i + 20) * 33
        t_all = time.perf_counter()
        tp = time.perf_counter()
        pose_det.detect_for_video(mp_img, ts)
        pose_ms.append((time.perf_counter() - tp) * 1000.0)

        tf = time.perf_counter()
        face_det.detect_for_video(mp_img, ts)
        face_ms.append((time.perf_counter() - tf) * 1000.0)

        th = time.perf_counter()
        hand_det.detect_for_video(mp_img, ts)
        hand_ms.append((time.perf_counter() - th) * 1000.0)
        mp_total_ms.append((time.perf_counter() - t_all) * 1000.0)

    pose_det.close()
    face_det.close()
    hand_det.close()

    # Amortized per-frame cost in live streaming mode (live_preview_stride = 10 frames)
    amortized_e2e_1x = float(np.mean(mp_total_ms) + np.mean(onnx_1x_ms) / 10.0)
    amortized_e2e_2x = float(np.mean(mp_total_ms) + np.mean(onnx_2x_ms) / 10.0)
    worst_frame_1x = float(np.mean(mp_total_ms) + np.mean(onnx_1x_ms))

    return {
        "cpu_model": _get_cpu_name(),
        "resolution": "640x480",
        "onnx_single_pass_1x_ms": {
            "mean": round(float(np.mean(onnx_1x_ms)), 2),
            "std": round(float(np.std(onnx_1x_ms)), 2),
            "p50": round(float(np.percentile(onnx_1x_ms, 50)), 2),
            "p95": round(float(np.percentile(onnx_1x_ms, 95)), 2),
        },
        "onnx_dual_mirror_tta_2x_ms": {
            "mean": round(float(np.mean(onnx_2x_ms)), 2),
            "std": round(float(np.std(onnx_2x_ms)), 2),
            "p50": round(float(np.percentile(onnx_2x_ms, 50)), 2),
            "p95": round(float(np.percentile(onnx_2x_ms, 95)), 2),
        },
        "mediapipe_3task_video_ms": {
            "pose_mean_ms": round(float(np.mean(pose_ms)), 2),
            "face_mean_ms": round(float(np.mean(face_ms)), 2),
            "hand_mean_ms": round(float(np.mean(hand_ms)), 2),
            "total_mean_ms": round(float(np.mean(mp_total_ms)), 2),
            "total_p95_ms": round(float(np.percentile(mp_total_ms, 95)), 2),
        },
        "end_to_end_desktop_cpu": {
            "every_frame_1x_ms": round(worst_frame_1x, 2),
            "every_frame_1x_fps": round(1000.0 / worst_frame_1x, 1),
            "streaming_stride10_1x_ms": round(amortized_e2e_1x, 2),
            "streaming_stride10_1x_fps": round(1000.0 / amortized_e2e_1x, 1),
            "streaming_stride10_2x_tta_ms": round(amortized_e2e_2x, 2),
            "streaming_stride10_2x_tta_fps": round(1000.0 / amortized_e2e_2x, 1),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="AUTSL Unseen-Signer Perturbation & Ablation Suite")
    parser.add_argument("--landmarks", required=True, help="Path to test_landmarks_32x80x3.npy")
    parser.add_argument("--labels", required=True, help="Path to test_labels.npy")
    parser.add_argument(
        "--models-dir",
        default=str(REPO_ROOT / "models"),
        help="Directory containing robosignformer_jetson.onnx and MediaPipe .task files",
    )
    parser.add_argument(
        "--teacher-dir",
        default="",
        help="Optional directory containing robosignformer_seed{42,123,2026}.pt checkpoints",
    )
    parser.add_argument(
        "--output",
        default=str(REPO_ROOT / "benchmarks" / "autsl_perturbation_eval.json"),
        help="Output JSON path",
    )
    args = parser.parse_args()

    models_dir = Path(args.models_dir)
    onnx_path = models_dir / "robosignformer_jetson.onnx"
    cfg_path = models_dir / "robosignformer_config.json"

    with open(cfg_path, encoding="utf-8") as f:
        cfg = json.load(f)
    class_map = {int(k): v for k, v in cfg["class_map"].items()}
    word_to_id = {v: k for k, v in class_map.items()}

    raw_test = np.load(args.landmarks)
    y_true = np.load(args.labels).astype(np.int64)
    assert raw_test.shape == (len(y_true), 32, 80, 3), f"Unexpected shape: {raw_test.shape}"

    print(f"[1/6] Cleaning {len(raw_test)} AUTSL test sequences (1-5 frame gap interpolation)...")
    test_clean = _clean_all(raw_test)

    # Check natural face presence in AUTSL test split
    has_face_seq = np.any(np.abs(test_clean[:, :, SLICE_FACE, :]) > 1e-4, axis=(1, 2, 3))

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = min(4, os.cpu_count() or 2)
    sess = ort.InferenceSession(onnx_path.read_bytes(), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    print("[2/6] Evaluating clean & mirrored (left-handed simulation) test sequences...")
    probs_clean_1x = _softmax(_run_onnx_batched(sess, in_name, test_clean))
    test_mirrored = _mirror_all(test_clean)
    probs_mir_1x = _softmax(_run_onnx_batched(sess, in_name, test_mirrored))

    # Dual-pass max-confidence TTA on original vs on mirrored input
    probs_clean_2x = _dual_max_tta(probs_clean_1x, probs_mir_1x)
    test_mirrored_twice = _mirror_all(test_mirrored)
    probs_mir2_1x = _softmax(_run_onnx_batched(sess, in_name, test_mirrored_twice))
    probs_mir_2x = _dual_max_tta(probs_mir_1x, probs_mir2_1x)

    # Weighted TTA (0.65 raw + 0.35 mirror)
    probs_clean_wtta = 0.65 * probs_clean_1x + 0.35 * probs_mir_1x

    agree_1x = float(np.mean(np.argmax(probs_clean_1x, axis=1) == np.argmax(probs_mir_1x, axis=1)) * 100.0)
    agree_2x = float(np.mean(np.argmax(probs_clean_2x, axis=1) == np.argmax(probs_mir_2x, axis=1)) * 100.0)
    max_involution_err = float(np.max(np.abs(test_clean - test_mirrored_twice)))

    print("[3/6] Evaluating facial landmark occlusion perturbations (full face=0 & lower-face mask=0)...")
    # 3a) Full face zeroed (seq[:, :, 8:38, :] = 0 -> face_ok = 0)
    test_no_face = test_clean.copy()
    test_no_face[:, :, SLICE_FACE, :] = 0.0
    probs_no_face_1x = _softmax(_run_onnx_batched(sess, in_name, test_no_face))
    probs_no_face_2x = _dual_max_tta(
        probs_no_face_1x,
        _softmax(_run_onnx_batched(sess, in_name, _mirror_all(test_no_face))),
    )

    # 3b) Lower-face / surgical-mask zeroed (nose, lips, chin, cheeks = 0; forehead/brows/eyes kept)
    test_lower_mask = test_clean.copy()
    test_lower_mask[:, :, LOWER_FACE_MASK_INDICES, :] = 0.0
    probs_lower_mask_1x = _softmax(_run_onnx_batched(sess, in_name, test_lower_mask))

    # Stratified subset analysis: Face-anchored signs vs Non-face-anchored signs
    face_sign_ids = {word_to_id[w] for w in FACE_ANCHORED_WORDS if w in word_to_id}
    is_face_sign = np.array([y in face_sign_ids for y in y_true], dtype=bool)

    print("[4/6] Evaluating 10% random hand-frame dropout with vs. without gap interpolation...")
    rng = np.random.default_rng(2026)
    raw_hand_drop = raw_test.astype(np.float32, copy=True)
    drop_mask = rng.random((len(raw_test), 32)) < 0.10
    raw_hand_drop[:, :, SLICE_LH, :][drop_mask] = 0.0
    raw_hand_drop[:, :, SLICE_RH, :][drop_mask] = 0.0

    probs_drop_no_interp = _softmax(_run_onnx_batched(sess, in_name, raw_hand_drop))
    probs_drop_with_interp = _softmax(_run_onnx_batched(sess, in_name, _clean_all(raw_hand_drop)))

    teachers_report = None
    if args.teacher_dir:
        t_dir = Path(args.teacher_dir)
        if t_dir.is_dir():
            print("[5/6] Evaluating 3-seed PyTorch teacher checkpoints & ensemble...")
            teachers_report = _evaluate_pytorch_teachers(t_dir, test_clean, y_true)
    else:
        print("[5/6] Skipping optional 3-seed teacher evaluation (--teacher-dir not set).")

    print("[6/6] Profiling local desktop CPU latency (ONNX Runtime + MediaPipe 3-Task VIDEO)...")
    latency_report = _profile_latency(sess, in_name, test_clean[0], models_dir)

    results = {
        "benchmark": "AUTSL Unseen-Signer Test Perturbation & Latency Suite",
        "split": "official_test_unseen_signers",
        "num_videos": int(len(y_true)),
        "num_classes": 226,
        "selection_protocol": {
            "teacher_seeds": [42, 123, 2026],
            "teacher_checkpoint_criterion": "max validation top-1 accuracy on official val split (4,418 videos)",
            "teacher_val_top1": {"42": 92.82, "123": 92.55, "2026": 92.39},
            "student_seed": 777,
            "student_init": "warm-started from highest-val teacher (seed 42, val 92.82%, test unseen)",
            "kd_hyperparameters": {"temperature": 3.0, "alpha_ce": 0.30, "alpha_kl": 0.70, "epochs": 35},
            "student_checkpoint_criterion": "max validation top-1 accuracy on official val split (92.69% at KD epoch 23)",
            "test_split_peeking": False,
        },
        "clean_test_evaluation": {
            "student_onnx_1x_single_pass": _metrics_from_probs(probs_clean_1x, y_true),
            "student_onnx_2x_max_mirror_tta": _metrics_from_probs(probs_clean_2x, y_true),
            "student_onnx_2x_weighted_mirror_tta": _metrics_from_probs(probs_clean_wtta, y_true),
            "natural_face_present_subset": _metrics_from_probs(
                probs_clean_1x[has_face_seq], y_true[has_face_seq], compute_ci=False
            ),
            "natural_face_absent_subset": _metrics_from_probs(
                probs_clean_1x[~has_face_seq], y_true[~has_face_seq], compute_ci=False
            ),
        },
        "perturbation_horizontal_mirror_left_handed": {
            "mirror_involution_max_abs_err": max_involution_err,
            "mirrored_input_1x_single_pass": _metrics_from_probs(probs_mir_1x, y_true),
            "mirrored_input_2x_max_mirror_tta": _metrics_from_probs(probs_mir_2x, y_true),
            "delta_top1_1x_vs_clean": round(
                float((np.argmax(probs_mir_1x, axis=1) == y_true).mean() * 100.0)
                - float((np.argmax(probs_clean_1x, axis=1) == y_true).mean() * 100.0),
                2,
            ),
            "delta_top1_2x_tta_vs_clean_2x": round(
                float((np.argmax(probs_mir_2x, axis=1) == y_true).mean() * 100.0)
                - float((np.argmax(probs_clean_2x, axis=1) == y_true).mean() * 100.0),
                2,
            ),
            "prediction_agreement_orig_vs_mirror_1x_pct": round(agree_1x, 2),
            "prediction_agreement_orig_vs_mirror_2x_tta_pct": round(agree_2x, 2),
        },
        "perturbation_facial_occlusion": {
            "full_face_zeroed_1x": _metrics_from_probs(probs_no_face_1x, y_true),
            "full_face_zeroed_2x_tta": _metrics_from_probs(probs_no_face_2x, y_true),
            "lower_face_surgical_mask_zeroed_1x": _metrics_from_probs(probs_lower_mask_1x, y_true),
            "delta_full_face_zeroed_1x": round(
                float((np.argmax(probs_no_face_1x, axis=1) == y_true).mean() * 100.0)
                - float((np.argmax(probs_clean_1x, axis=1) == y_true).mean() * 100.0),
                2,
            ),
            "delta_lower_face_mask_zeroed_1x": round(
                float((np.argmax(probs_lower_mask_1x, axis=1) == y_true).mean() * 100.0)
                - float((np.argmax(probs_clean_1x, axis=1) == y_true).mean() * 100.0),
                2,
            ),
            "stratified_face_anchored_20classes": {
                "clean_top1": round(float((np.argmax(probs_clean_1x[is_face_sign], axis=1) == y_true[is_face_sign]).mean() * 100.0), 2),
                "lower_face_zeroed_top1": round(float((np.argmax(probs_lower_mask_1x[is_face_sign], axis=1) == y_true[is_face_sign]).mean() * 100.0), 2),
                "full_face_zeroed_top1": round(float((np.argmax(probs_no_face_1x[is_face_sign], axis=1) == y_true[is_face_sign]).mean() * 100.0), 2),
                "num_samples": int(is_face_sign.sum()),
            },
            "stratified_manual_dominant_206classes": {
                "clean_top1": round(float((np.argmax(probs_clean_1x[~is_face_sign], axis=1) == y_true[~is_face_sign]).mean() * 100.0), 2),
                "lower_face_zeroed_top1": round(float((np.argmax(probs_lower_mask_1x[~is_face_sign], axis=1) == y_true[~is_face_sign]).mean() * 100.0), 2),
                "full_face_zeroed_top1": round(float((np.argmax(probs_no_face_1x[~is_face_sign], axis=1) == y_true[~is_face_sign]).mean() * 100.0), 2),
                "num_samples": int((~is_face_sign).sum()),
            },
        },
        "perturbation_hand_dropout_10pct": {
            "without_gap_interpolation_1x": _metrics_from_probs(probs_drop_no_interp, y_true),
            "with_1to5frame_interpolation_1x": _metrics_from_probs(probs_drop_with_interp, y_true),
            "interpolation_recovery_gain_pts": round(
                float((np.argmax(probs_drop_with_interp, axis=1) == y_true).mean() * 100.0)
                - float((np.argmax(probs_drop_no_interp, axis=1) == y_true).mean() * 100.0),
                2,
            ),
        },
        "latency_desktop_cpu": latency_report,
    }
    if teachers_report is not None:
        results["teachers_3seed_evaluation"] = teachers_report

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\nSaved evaluation report -> {out_path}")
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
