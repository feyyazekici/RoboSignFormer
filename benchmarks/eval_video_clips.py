#!/usr/bin/env python3
"""End-to-end real-camera video clip evaluator for RoboSignFormer.

Evaluates isolated sign MP4/AVI clips recorded on a physical robot camera or webcam
to quantify real-world domain shift (camera angle, background, lighting, distance)
relative to AUTSL's studio framing.

Expected directory layout (either naming convention works):
  - Subfolders per class:   clips_dir/<class_name>/*.mp4
  - Prefix-labeled files:   clips_dir/<class_name>__signer01.mp4  (double underscore)

Usage:
    python benchmarks/eval_video_clips.py --clips-dir path/to/recorded_clips --output real_cam_eval.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import mediapipe as mp
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from robosignformer.pipeline import RoboSignFormerPipeline  # noqa: E402


def _discover_labeled_clips(clips_dir: Path, valid_words: set[str]) -> List[Tuple[Path, str]]:
    items: List[Tuple[Path, str]] = []
    exts = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
    for p in sorted(clips_dir.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in exts:
            continue
        parent_label = p.parent.name.lower()
        stem_label = p.stem.split("__")[0].lower()
        if parent_label in valid_words:
            items.append((p, parent_label))
        elif stem_label in valid_words:
            items.append((p, stem_label))
    return items


def _extract_clip_landmarks(pipe: RoboSignFormerPipeline, video_path: Path) -> Tuple[List[np.ndarray], float]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    # Reset tracker state with a short blank frame between independent clips
    blank = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.zeros((64, 64, 3), dtype=np.uint8))
    pipe._ts_ms += 33
    pipe.pose_det.detect_for_video(blank, pipe._ts_ms)
    pipe.face_det.detect_for_video(blank, pipe._ts_ms)
    pipe.hand_det.detect_for_video(blank, pipe._ts_ms)

    frames_pts: List[np.ndarray] = []
    elapsed_ms: List[float] = []
    while cap.isOpened():
        ret, bgr = cap.read()
        if not ret or bgr is None:
            break
        t0 = time.perf_counter()
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        pipe._ts_ms += 33
        p_res = pipe.pose_det.detect_for_video(mp_img, pipe._ts_ms)
        f_res = pipe.face_det.detect_for_video(mp_img, pipe._ts_ms)
        h_res = pipe.hand_det.detect_for_video(mp_img, pipe._ts_ms)

        pts = np.zeros((pipe.total_lm, 3), dtype=np.float32)
        if p_res.pose_landmarks:
            p_lms = p_res.pose_landmarks[0]
            for i, idx in enumerate(pipe.pose_indices):
                lm = p_lms[idx]
                pts[i] = [lm.x, lm.y, lm.z]
        if f_res.face_landmarks:
            f_lms = f_res.face_landmarks[0]
            for i, idx in enumerate(pipe.face_indices):
                lm = f_lms[idx]
                pts[8 + i] = [lm.x, lm.y, lm.z]
        lh, rh = pipe._assign_hands(p_res, h_res)
        pts[pipe.SLICE_LH] = lh
        pts[pipe.SLICE_RH] = rh
        frames_pts.append(pts)
        elapsed_ms.append((time.perf_counter() - t0) * 1000.0)

    cap.release()
    mean_frame_ms = float(np.mean(elapsed_ms)) if elapsed_ms else 0.0
    return frames_pts, mean_frame_ms


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate real-camera isolated TID video clips")
    parser.add_argument("--clips-dir", required=True, help="Directory of labeled MP4/AVI sign clips")
    parser.add_argument("--model-dir", default=str(REPO_ROOT / "models"), help="Model directory")
    parser.add_argument("--no-mirror-tta", action="store_true", help="Disable 2x mirror TTA")
    parser.add_argument("--output", default="", help="Optional JSON output path")
    args = parser.parse_args()

    clips_dir = Path(args.clips_dir)
    if not clips_dir.is_dir():
        print(f"Error: directory not found: {clips_dir}", file=sys.stderr)
        return 1

    pipe = RoboSignFormerPipeline(model_dir=args.model_dir, mirror_tta=not args.no_mirror_tta)
    valid_words = set(pipe.class_map.values())
    items = _discover_labeled_clips(clips_dir, valid_words)
    if not items:
        pipe.close()
        print(
            "No labeled video clips matched AUTSL class names. Place clips under "
            "<clips_dir>/<class_name>/*.mp4 or name them <class_name>__01.mp4.",
            file=sys.stderr,
        )
        return 1

    top1_ok, top3_ok = 0, 0
    frame_times: List[float] = []
    per_clip: List[Dict[str, object]] = []

    try:
        for clip_path, gt_word in items:
            pts_list, f_ms = _extract_clip_landmarks(pipe, clip_path)
            if not pts_list:
                continue
            frame_times.append(f_ms)
            top3 = pipe.predict_sequence(pts_list)
            pred_w, pred_p = top3[0]
            top3_words = [w for w, _ in top3]
            is_t1 = pred_w == gt_word
            is_t3 = gt_word in top3_words
            top1_ok += int(is_t1)
            top3_ok += int(is_t3)
            per_clip.append({
                "clip": clip_path.name,
                "ground_truth": gt_word,
                "pred_top1": pred_w,
                "confidence": round(pred_p, 4),
                "top3": [(w, round(s, 4)) for w, s in top3],
                "correct_top1": is_t1,
            })
    finally:
        pipe.close()

    n_eval = max(1, len(per_clip))
    summary = {
        "num_clips": len(per_clip),
        "top1_acc": round(100.0 * top1_ok / n_eval, 2),
        "top3_acc": round(100.0 * top3_ok / n_eval, 2),
        "mean_mediapipe_frame_ms": round(float(np.mean(frame_times)) if frame_times else 0.0, 2),
        "per_clip": per_clip,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if args.output:
        Path(args.output).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
