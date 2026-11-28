#!/usr/bin/env python3
"""Generate 300-DPI academic benchmark, perturbation & latency figure for RoboSignFormer."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    json_path = REPO_ROOT / "benchmarks" / "autsl_perturbation_eval.json"
    out_png = REPO_ROOT / "assets" / "robosignformer_robustness_figure.png"
    data = json.loads(json_path.read_text(encoding="utf-8"))

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
    })

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), gridspec_kw={"width_ratios": [1.22, 1.28, 0.95]})
    fig.patch.set_facecolor("white")

    # --- Panel A: Literature & Ablation Context on AUTSL (226 Classes) ---
    ax0 = axes[0]
    methods = [
        "Sincan & Keleş (2020)\n[RGB CNN+BiLSTM]",
        "Sincan & Keleş (2020)\n[RGB-D Baseline]",
        "Legacy Baseline\n[48-pt, 16f, No Norm]",
        "Marais et al.\n[Holistic + ST-GCN]",
        "Mederos et al. (2025)\n[Skeletal GAT + GRU]",
        "RoboSignFormer 1x\n[1.74M Student, Ours]",
        "RoboSignFormer Ens.\n[3-Seed Teacher, Ours]",
        "SAM-SLR SL-GCN*\n[HRNet-133 GPU Val]",
    ]
    scores = [47.62, 62.02, 67.42, 88.95, 90.04, 91.37, 92.04, 95.45]
    colors = [
        "#94a3b8", "#94a3b8", "#cbd5e1", "#64748b",
        "#475569", "#2563eb", "#1d4ed8", "#0f766e",
    ]
    y_pos = np.arange(len(methods))
    bars0 = ax0.barh(y_pos, scores, color=colors, height=0.64, edgecolor="#1e293b", linewidth=0.6)
    ax0.set_yticks(y_pos)
    ax0.set_yticklabels(methods, fontsize=8.5)
    ax0.set_xlim(40, 102)
    ax0.set_xlabel("Top-1 Accuracy (%)")
    ax0.set_title("(a) AUTSL 226-Class Comparison")
    ax0.grid(axis="x", linestyle="--", alpha=0.35)
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)
    for bar, sc in zip(bars0, scores):
        ax0.text(sc + 0.7, bar.get_y() + bar.get_height() / 2, f"{sc:.2f}%", va="center", fontsize=8.3, fontweight="bold")

    # --- Panel B: Perturbation & Invariance Suite (N = 3,742 Test Videos) ---
    ax1 = axes[1]
    clean_1x = data["clean_test_evaluation"]["student_onnx_1x_single_pass"]
    clean_2x = data["clean_test_evaluation"]["student_onnx_2x_max_mirror_tta"]
    mir_1x = data["perturbation_horizontal_mirror_left_handed"]["mirrored_input_1x_single_pass"]
    mir_2x = data["perturbation_horizontal_mirror_left_handed"]["mirrored_input_2x_max_mirror_tta"]
    drop_interp = data["perturbation_hand_dropout_10pct"]["with_1to5frame_interpolation_1x"]
    drop_raw = data["perturbation_hand_dropout_10pct"]["without_gap_interpolation_1x"]
    face_zero = data["perturbation_facial_occlusion"]["full_face_zeroed_1x"]
    mask_zero = data["perturbation_facial_occlusion"]["lower_face_surgical_mask_zeroed_1x"]

    p_items = [
        ("Lower-Face Zeroed (face_ok=1)", mask_zero, "#f59e0b"),
        ("10% Hand Drop (No Interp.)", drop_raw, "#fb923c"),
        ("Full Face Zeroed (face_ok=0)", face_zero, "#10b981"),
        ("Mirrored Input (1x, No TTA)", mir_1x, "#60a5fa"),
        ("10% Hand Drop (+1-5f Interp.)", drop_interp, "#3b82f6"),
        ("Mirrored Input (2x Live TTA)", mir_2x, "#2563eb"),
        ("Clean Input (2x Live TTA)", clean_2x, "#2563eb"),
        ("Clean Input (1x Student)", clean_1x, "#1d4ed8"),
    ]
    p_labels = [x[0] for x in p_items]
    p_vals = [x[1]["top1_acc"] for x in p_items]
    p_err_low = [x[1]["top1_acc"] - x[1]["top1_ci95"][0] for x in p_items]
    p_err_high = [x[1]["top1_ci95"][1] - x[1]["top1_acc"] for x in p_items]
    p_cols = [x[2] for x in p_items]

    yp1 = np.arange(len(p_items))
    bars1 = ax1.barh(
        yp1, p_vals, xerr=[p_err_low, p_err_high], color=p_cols, height=0.62,
        capsize=3, edgecolor="#1e293b", linewidth=0.6, error_kw={"elinewidth": 1.0, "ecolor": "#1e293b"},
    )
    ax1.set_yticks(yp1)
    ax1.set_yticklabels(p_labels, fontsize=8.5)
    ax1.set_xlim(86.5, 94.2)
    ax1.set_xlabel("Top-1 Test Accuracy (%) ± 95% CI")
    ax1.set_title("(b) Perturbation Ablations (N = 3,742)")
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    for bar, val, eh in zip(bars1, p_vals, p_err_high):
        ax1.text(val + eh + 0.12, bar.get_y() + bar.get_height() / 2, f"{val:.2f}%", va="center", fontsize=8.3, fontweight="bold")

    # --- Panel C: Desktop CPU Latency Breakdown (Ryzen 5 5600X, 640x480) ---
    ax2 = axes[2]
    lat = data["latency_desktop_cpu"]
    mp_lat = lat["mediapipe_3task_video_ms"]
    stages = [
        "MediaPipe Pose\n(Lite, VIDEO)",
        "MediaPipe Hand\n(2 Hands, VIDEO)",
        "MediaPipe Face\n(Mesh, VIDEO)",
        "RoboSignFormer\n(ONNX 1x, B=1)",
        "RoboSignFormer\n(ONNX 2x TTA)",
    ]
    ms_vals = [
        mp_lat["pose_mean_ms"],
        mp_lat["hand_mean_ms"],
        mp_lat["face_mean_ms"],
        lat["onnx_single_pass_1x_ms"]["mean"],
        lat["onnx_dual_mirror_tta_2x_ms"]["mean"],
    ]
    c_lat = ["#ef4444", "#f97316", "#eab308", "#2563eb", "#1d4ed8"]
    yp2 = np.arange(len(stages))[::-1]
    bars2 = ax2.barh(yp2, ms_vals, color=c_lat, height=0.58, edgecolor="#1e293b", linewidth=0.6)
    ax2.set_yticks(yp2)
    ax2.set_yticklabels(stages, fontsize=8.5)
    ax2.set_xlim(0, max(ms_vals) * 1.32)
    ax2.set_xlabel("Mean Latency on Ryzen 5 5600X (ms)")
    ax2.set_title("(c) Stage Latency Breakdown")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    for bar, mv in zip(bars2, ms_vals):
        ax2.text(mv + 0.25, bar.get_y() + bar.get_height() / 2, f"{mv:.2f} ms", va="center", fontsize=8.3, fontweight="bold")

    fig.suptitle(
        "RoboSignFormer v1.1.0 — AUTSL Unseen-Signer Accuracy, Perturbation Robustness & CPU Stage Latency",
        fontsize=11.5, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure -> {out_png}")


if __name__ == "__main__":
    main()
