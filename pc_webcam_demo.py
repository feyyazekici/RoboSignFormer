"""
RoboSignFormer PC Canlı Kamera / Video Demo (ROS2 veya PyTorch gerektirmez, ONNXRuntime ile çalışır).
Kullanım:
    python pc_webcam_demo.py                        # Varsayılan USB/Laptop kamerası (indeks 0)
    python pc_webcam_demo.py 1                      # Belirli kamera indeksi
    python pc_webcam_demo.py ornek.mp4              # Kayıtlı video dosyası ile test
    python pc_webcam_demo.py ornek.mp4 --headless   # Penceresiz (CLI) video klip testi
Kısayollar:
    [m] : Kamera Ayna (Mirror) Modunu Aç/Kapat
    [q] : Çıkış
"""
from __future__ import annotations

import argparse
import os
import sys
import time

# Windows USB kameralarda OpenCV MSMF takılmasını önleyen resmi ayar
os.environ["OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["GLOG_minloglevel"] = "2"

import cv2
from robosignformer.pipeline import RoboSignFormerPipeline


def open_video_source(source: int | str = 0) -> cv2.VideoCapture | None:
    """Kamera indeksini (int veya rakam dizgesi) ya da var olan bir video dosyasını açar.

    Var olmayan bir video dosyası yolu verildiğinde sessizce kameraya düşmez;
    açıkça FileNotFoundError yükseltir.
    """
    if isinstance(source, int):
        cam_indices = [0, 1] if source == 0 else [source]
    elif isinstance(source, str):
        src_clean = source.strip()
        if src_clean.isdigit():
            idx_val = int(src_clean)
            cam_indices = [0, 1] if idx_val == 0 else [idx_val]
        else:
            if not os.path.isfile(src_clean):
                raise FileNotFoundError(f"Video dosyası bulunamadı: '{src_clean}'")
            cap_file = cv2.VideoCapture(src_clean)
            if not cap_file.isOpened():
                cap_file.release()
                raise RuntimeError(f"Video dosyası açılamadı: '{src_clean}'")
            return cap_file
    else:
        raise TypeError(f"Desteklenmeyen video kaynağı türü: {type(source)!r}")

    backends = [cv2.CAP_MSMF, cv2.CAP_DSHOW, cv2.CAP_ANY] if sys.platform == "win32" else [cv2.CAP_ANY]
    for idx in cam_indices:
        for backend in backends:
            cap = cv2.VideoCapture(idx, backend)
            if not cap.isOpened():
                cap.release()
                continue

            time.sleep(0.35)
            for _ in range(10):
                ret, frame = cap.read()
                if ret and frame is not None and frame.size > 0:
                    print(f"✅ Kamera #{idx} başarıyla açıldı ({frame.shape[1]}x{frame.shape[0]}).")
                    return cap
                time.sleep(0.1)
            cap.release()
    return None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RoboSignFormer Canlı Kamera / Video Demo")
    parser.add_argument(
        "source",
        nargs="?",
        default="0",
        help="Kamera indeksi (örn. 0, 1) veya video dosyası yolu (örn. ornek.mp4)",
    )
    parser.add_argument("--model-dir", default="models", help="Model dizini (varsayılan: models)")
    parser.add_argument("--conf-threshold", type=float, default=0.55, help="Onay güven eşiği (varsayılan: 0.55)")
    parser.add_argument("--mirror-camera", action="store_true", help="Kamera görüntüsünü yatay yansıt")
    parser.add_argument("--no-mirror-tta", action="store_true", help="Çift geçişli ayna TTA yerine tek geçiş (1x) çalıştır")
    parser.add_argument("--headless", action="store_true", help="OpenCV penceresi açmadan CLI çıktısı üret")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    is_cam = str(args.source).strip().isdigit()
    if is_cam:
        print("📷 USB Kamera uyandırılıyor...")

    try:
        cap = open_video_source(args.source)
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"\n❌ HATA: {exc}", file=sys.stderr)
        return 1

    if cap is None or not cap.isOpened():
        print(
            "\n❌ HATA: USB Kamera açılamadı!\n"
            "Lütfen kameranın başka bir uygulamada (Tarayıcı, Zoom, Kamera) açık olmadığını kontrol edin.\n",
            file=sys.stderr,
        )
        return 1

    pipeline = RoboSignFormerPipeline(
        model_dir=args.model_dir,
        conf_threshold=args.conf_threshold,
        mirror_camera=args.mirror_camera,
        mirror_tta=not args.no_mirror_tta,
    )
    win_name = "RoboSignFormer - Live Turkish Sign Language Recognition"
    if not args.headless:
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        print("🎥 Pencere açıldı! ([m]: Ayna Modu | [q]: Çıkış)")

    missed_frames = 0
    max_missed = 15 if is_cam else 1
    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret or frame is None:
                missed_frames += 1
                if missed_frames >= max_missed:
                    break
                time.sleep(0.02)
                continue
            missed_frames = 0

            kelime, skor, vis = pipeline.process_frame(frame, draw_hud=not args.headless)
            if kelime:
                print(f"🤟 Algılanan İşaret: {kelime.upper()} (%{skor})")

            if not args.headless:
                cv2.imshow(win_name, vis)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == 27:
                    break
                if key == ord("m"):
                    pipeline.mirror_camera = not pipeline.mirror_camera
                    print(f"↔️ Ayna Modu: {'AÇIK' if pipeline.mirror_camera else 'KAPALI'}")
    finally:
        pipeline.close()
        cap.release()
        if not args.headless:
            cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
