"""
ADIM 1: Location TXT -> YOLO Bbox Donusumu

Girdi:  data/step0_raw/GZMH Dataset V2/train/         (image/ + train_location.txt)
        data/step0_raw/GZMH Dataset V2/test_3_score/   (image_384/ + test_3_score_location.txt)
        data/step0_raw/GZMH Dataset V2/test1_or2_score/ (image/ + test_1or2_score_location.txt)
Cikti:  data/step1_after_bbox/train/images/  (orijinal goruntulerin kopyasi)
        data/step1_after_bbox/train/labels/  (YOLO formatinda bbox txt dosyalari)
        data/step1_after_bbox/test/images/   (test_3_score goruntuleri)
        data/step1_after_bbox/test/labels/   (test_3_score YOLO label'lari)

Veri setinde bbox koordinatlari zaten location.txt'de mevcut (min_row, min_col, max_row, max_col).
Mask'tan contour cikarmaya gerek yok - direkt txt'den okuyup YOLO formatina ceviriyoruz.

YOLO format: class_id x_center y_center width height (hepsi 0-1 arasi normalize)
Goruntu boyutu: 2084x2084 piksel (sabit)
Mitoz = class 0 (tek sinif)

Kullanim:
    python scripts/step1_mask_to_bbox.py
    python scripts/step1_mask_to_bbox.py --run15
"""
import shutil
from pathlib import Path
from utils import (
    STEP0_RAW, STEP1_BBOX, ensure_dir, get_image_files,
    is_already_processed, print_progress,
    print_step_header, print_step_done,
    install_pause_handler, check_pause,
    compute_run_limit, check_run_limit
)

IMG_SIZE = 2084  # GZMH v2 sabit goruntu boyutu


def parse_location_txt(location_path):
    """location.txt dosyasini parse eder.

    Format:
        dosya_adi\tmitoz_sayisi
        min_row\tmin_col\tmax_row\tmax_col   (bbox)
        centroid_row\tcentroid_col            (centroid - kullanmiyoruz)
        ... (mitoz_sayisi kadar bbox+centroid cifti)

    Return: {dosya_adi: [(min_row, min_col, max_row, max_col), ...]}
    """
    annotations = {}
    if not location_path.exists():
        return annotations

    with open(location_path, encoding="utf-8") as f:
        lines = [l.strip() for l in f.readlines() if l.strip()]

    i = 0
    while i < len(lines):
        parts = lines[i].split("\t")
        if len(parts) == 2:
            filename = parts[0]
            count = int(parts[1])
            bboxes = []
            for j in range(count):
                bbox_line_idx = i + 1 + j * 2
                if bbox_line_idx < len(lines):
                    bbox_parts = lines[bbox_line_idx].split("\t")
                    if len(bbox_parts) == 4:
                        min_row = int(bbox_parts[0])
                        min_col = int(bbox_parts[1])
                        max_row = int(bbox_parts[2])
                        max_col = int(bbox_parts[3])
                        bboxes.append((min_row, min_col, max_row, max_col))
            annotations[filename] = bboxes
            i += 1 + count * 2  # header + (bbox + centroid) * count
        else:
            i += 1

    return annotations


def bbox_to_yolo(min_row, min_col, max_row, max_col, img_w=IMG_SIZE, img_h=IMG_SIZE):
    """Piksel bbox -> YOLO normalize format."""
    x_center = (min_col + max_col) / 2.0 / img_w
    y_center = (min_row + max_row) / 2.0 / img_h
    width = (max_col - min_col) / img_w
    height = (max_row - min_row) / img_h
    # 0-1 arasina clamp
    x_center = max(0.0, min(1.0, x_center))
    y_center = max(0.0, min(1.0, y_center))
    width = max(0.0, min(1.0, width))
    height = max(0.0, min(1.0, height))
    return 0, x_center, y_center, width, height


def save_yolo_labels(bboxes, label_path):
    with open(label_path, "w") as f:
        for cls_id, xc, yc, w, h in bboxes:
            f.write(f"{cls_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")


def process_split(split_name, raw_subdir, images_folder, location_file):
    """Bir split'i (train/test) isler.

    Args:
        split_name: Cikti klasor adi ("train" veya "test")
        raw_subdir: GZMH Dataset V2 icindeki klasor adi
        images_folder: Goruntu klasoru adi (image, image_384 vs.)
        location_file: Location txt dosya adi
    """
    gzmh_dir = STEP0_RAW / "GZMH Dataset V2" / raw_subdir
    out_dir = STEP1_BBOX / split_name
    out_images = ensure_dir(out_dir / "images")
    out_labels = ensure_dir(out_dir / "labels")

    images_dir = gzmh_dir / images_folder
    location_path = gzmh_dir / location_file

    if not images_dir.exists():
        print(f"[UYARI] {images_dir} bulunamadi, atlaniyor.")
        return False

    # Location.txt'den annotation'lari oku
    annotations = parse_location_txt(location_path)
    print(f"  Location dosyasi: {len(annotations)} goruntu icin annotation yuklendi")

    image_files = get_image_files(images_dir)
    total = len(image_files)

    already_done = sum(1 for f in image_files if is_already_processed(out_dir, f.stem))
    remaining = total - already_done
    run_limit = compute_run_limit(remaining)
    print(f"[{split_name.upper()}] {total} goruntu, {already_done} zaten islenmis, kalan: {remaining}")
    if run_limit < remaining:
        print(f"  --run limiti: bu turda {run_limit} dosya islenecek")

    processed = 0
    skipped = 0
    total_bboxes = 0
    no_annotation = 0

    for i, img_path in enumerate(image_files):
        stem = img_path.stem

        if is_already_processed(out_dir, stem):
            skipped += 1
            print_progress(processed, total, skipped, split_name)
            continue

        # Goruntu kopyala
        shutil.copy2(img_path, out_images / img_path.name)

        # Location.txt'den bbox bul
        if stem in annotations:
            raw_bboxes = annotations[stem]
            yolo_bboxes = [bbox_to_yolo(*bb) for bb in raw_bboxes]
            total_bboxes += len(yolo_bboxes)
        else:
            yolo_bboxes = []
            no_annotation += 1

        save_yolo_labels(yolo_bboxes, out_labels / f"{stem}.txt")
        processed += 1
        print_progress(processed, total, skipped, split_name)

        if check_pause() or check_run_limit():
            print(f"\n  {split_name}: {processed} islendi, {skipped} atlandi, {total_bboxes} bbox")
            return True

    print(f"\n  Yeni islenen: {processed}, Atlanan: {skipped}")
    print(f"  Toplam bbox: {total_bboxes}, Annotation'siz goruntu: {no_annotation}")
    print_step_done(f"Adim 1 - {split_name}", out_dir)
    return False


def main():
    install_pause_handler()
    print_step_header("ADIM 1: Location TXT -> YOLO Bbox Donusumu")
    print(f"Kaynak: {STEP0_RAW / 'GZMH Dataset V2'}")
    print(f"Cikti:  {STEP1_BBOX}")
    print(f"Goruntu boyutu: {IMG_SIZE}x{IMG_SIZE} (sabit)")
    print("Ctrl+C ile durdurup tekrar calistirabilirsiniz.\n")

    # Train: train/ klasoru, image/ alt klasoru
    print("--- TRAIN ---")
    if process_split("train", "train", "image", "train_location.txt"):
        return

    # Test: test_3_score (3 patolog onayli = ana test setimiz)
    print("\n--- TEST (3 patolog onayli) ---")
    if process_split("test", "test_3_score", "image_384", "test_3_score_location.txt"):
        return

    print("\n" + "=" * 60)
    print("Adim 1 tamamlandi. Sonraki adim: step2_color_normalization.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
