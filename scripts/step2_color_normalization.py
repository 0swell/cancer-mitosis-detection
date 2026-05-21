"""
ADIM 2: Color Normalization (Renk Normalizasyonu)

Girdi:  data/step1_after_bbox/train/   (orijinal goruntular + label'lar)
Cikti:  data/step2_after_normalization/train/  (normalize edilmis goruntular + label kopyasi)

Yontem: Reinhard (sabit)
Referans: Train setinden rastgele 20 goruntunun LAB ortalamasi
Yarida kesilirse kaldigindan devam eder (zaten islenmis dosyalari atlar).

Kullanim:
    python scripts/step2_color_normalization.py
"""
import shutil
import numpy as np
import cv2
from pathlib import Path
from utils import (
    STEP1_BBOX, STEP2_NORM, ensure_dir, get_image_files,
    copy_labels, is_already_processed, print_progress,
    print_step_header, print_step_done,
    install_pause_handler, check_pause,
    compute_run_limit, check_run_limit,
    imread_safe, imwrite_safe
)

METHOD = "reinhard"
REFERENCE_SAMPLE_COUNT = None  # None = tum train goruntulerinin ortalamasi


def normalize_reinhard(image, target_mean, target_std):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float64)
    for i in range(3):
        channel = lab[:, :, i]
        channel_mean = channel.mean()
        channel_std = channel.std()
        if channel_std < 1e-6:
            continue
        lab[:, :, i] = (channel - channel_mean) * (target_std[i] / channel_std) + target_mean[i]
    lab = np.clip(lab, 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def compute_lab_stats(image):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float64)
    means = [lab[:, :, i].mean() for i in range(3)]
    stds = [lab[:, :, i].std() for i in range(3)]
    return means, stds


def get_reference_stats(images_dir):
    image_files = get_image_files(images_dir)
    if not image_files:
        return None, None

    count = len(image_files) if REFERENCE_SAMPLE_COUNT is None else min(REFERENCE_SAMPLE_COUNT, len(image_files))
    sample_files = image_files[:count]
    all_means = []
    all_stds = []
    for f in sample_files:
        img = imread_safe(f)
        if img is None:
            continue
        m, s = compute_lab_stats(img)
        all_means.append(m)
        all_stds.append(s)

    if not all_means:
        return None, None

    return np.mean(all_means, axis=0).tolist(), np.mean(all_stds, axis=0).tolist()


def process_split(split_name, target_mean, target_std):
    in_images = STEP1_BBOX / split_name / "images"
    in_labels = STEP1_BBOX / split_name / "labels"
    out_dir = STEP2_NORM / split_name
    out_images = ensure_dir(out_dir / "images")
    out_labels = ensure_dir(out_dir / "labels")

    if not in_images.exists():
        print(f"[UYARI] {in_images} bulunamadi. Once step1'i calistir.")
        return

    image_files = get_image_files(in_images)
    total = len(image_files)

    already_done = sum(1 for f in image_files if is_already_processed(out_dir, f.stem, check_label=False))
    remaining = total - already_done
    run_limit = compute_run_limit(remaining)
    print(f"\n[{split_name.upper()}] {total} goruntu, {already_done} zaten islenmis, kalan: {remaining}")
    if run_limit < remaining:
        print(f"  --run limiti: bu turda {run_limit} dosya islenecek")

    processed = 0
    skipped = 0

    for i, img_path in enumerate(image_files):
        stem = img_path.stem

        if is_already_processed(out_dir, stem, check_label=False):
            skipped += 1
            print_progress(processed, total, skipped, split_name)
            continue

        img = imread_safe(img_path)
        if img is None:
            print(f"\n  [HATA] Okunamadi: {img_path.name}")
            continue

        result = normalize_reinhard(img, target_mean, target_std)
        imwrite_safe(out_images / img_path.name, result)
        processed += 1
        print_progress(processed, total, skipped, split_name)

        if check_pause() or check_run_limit():
            print(f"  {split_name}: {processed} islendi, {skipped} atlandi.")
            return True

    if in_labels.exists():
        copy_labels(in_labels, out_labels)

    print(f"\n  Yeni islenen: {processed}, Atlanan (zaten vardi): {skipped}")
    print_step_done(f"Adim 2 - {split_name}", out_dir)
    return False


def main():
    install_pause_handler()
    print_step_header("ADIM 2: Color Normalization")
    print(f"Yontem: {METHOD}")
    ref_label = "tum train" if REFERENCE_SAMPLE_COUNT is None else f"rastgele {REFERENCE_SAMPLE_COUNT}"
    print(f"Referans: {ref_label} goruntunun LAB ortalamasi")
    print(f"Girdi:  {STEP1_BBOX}")
    print(f"Cikti:  {STEP2_NORM}")
    print("Ctrl+C veya --runN ile kontrol edebilirsiniz (ornek: --run15)\n")

    train_images_dir = STEP1_BBOX / "train" / "images"
    print("Referans istatistikleri hesaplaniyor (train seti)...")
    target_mean, target_std = get_reference_stats(train_images_dir)
    if target_mean is None:
        print("[HATA] Referans istatistikleri hesaplanamadi.")
        return

    print(f"  LAB Mean: {[f'{v:.2f}' for v in target_mean]}")
    print(f"  LAB Std:  {[f'{v:.2f}' for v in target_std]}")

    if process_split("train", target_mean, target_std):
        return
    process_split("test", target_mean, target_std)

    print("\n" + "=" * 60)
    print("Adim 2 tamamlandi. Sonraki adim: step3_augmentation.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
