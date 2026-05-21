"""
ADIM 3: Patching & Augmentation (EN ONEMLI ADIM)

Girdi:  data/step2_after_normalization/train/  (normalize edilmis goruntular + label'lar)
        data/step2_after_normalization/test/   (test - DOKUNULMAZ)
Cikti:  data/step3_after_augmentation/train/   (patch'lenmis + augmented train verisi)
        data/step3_after_augmentation/val/     (validasyon seti - train'den ayrilir, patch'lenmis)
        data/step3_after_augmentation/test/    (test patch'lenmis, augmentation YOK)

Sabit parametreler:
    - Patch: 3x3 grid, ~695x695 piksel, overlap'li (sinirdaki mitozlar icin)
    - Val orani: %15
    - Augmentation/goruntu: 3 kopya (rastgele Flip + Rotate + Noise + Blur)
    - TEST setine augmentation YAPILMAZ (sadece patch)

Kullanim:
    python scripts/step3_augmentation.py
    python scripts/step3_augmentation.py --run15
"""
import random
import shutil
import cv2
import numpy as np
from pathlib import Path
from utils import (
    STEP2_NORM, STEP3_AUG, ensure_dir, get_image_files,
    copy_labels, is_already_processed, print_progress,
    print_step_header, print_step_done,
    install_pause_handler, check_pause,
    compute_run_limit, check_run_limit,
    imread_safe, imwrite_safe
)

VAL_RATIO = 0.15
AUG_PER_IMAGE = 2
SEED = 42

# Patch parametreleri
PATCH_GRID = 3          # 3x3 grid
IMG_SIZE = 2084         # GZMH v2 sabit goruntu boyutu
PATCH_SIZE = 695        # 2084 / 3 = ~695
OVERLAP = 50            # piksel overlap (sinirdaki mitozlar icin)


def load_yolo_labels(label_path):
    bboxes = []
    if not label_path.exists():
        return bboxes
    with open(label_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 5:
                cls_id = int(parts[0])
                xc, yc, w, h = map(float, parts[1:])
                bboxes.append([cls_id, xc, yc, w, h])
    return bboxes


def save_yolo_labels(bboxes, label_path):
    with open(label_path, "w") as f:
        for cls_id, xc, yc, w, h in bboxes:
            f.write(f"{cls_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")


def compute_patch_coords(img_h, img_w):
    """3x3 grid icin overlap'li patch koordinatlarini hesaplar.

    Return: [(row_start, col_start, row_end, col_end), ...]
    """
    patches = []
    step_y = (img_h - PATCH_SIZE) / (PATCH_GRID - 1) if PATCH_GRID > 1 else 0
    step_x = (img_w - PATCH_SIZE) / (PATCH_GRID - 1) if PATCH_GRID > 1 else 0

    for row in range(PATCH_GRID):
        for col in range(PATCH_GRID):
            y_start = int(round(row * step_y))
            x_start = int(round(col * step_x))
            y_end = min(y_start + PATCH_SIZE, img_h)
            x_end = min(x_start + PATCH_SIZE, img_w)
            # Patch boyutunu garanti et
            if y_end - y_start < PATCH_SIZE:
                y_start = max(0, y_end - PATCH_SIZE)
            if x_end - x_start < PATCH_SIZE:
                x_start = max(0, x_end - PATCH_SIZE)
            patches.append((y_start, x_start, y_end, x_end))

    return patches


def extract_patch_bboxes(bboxes, y_start, x_start, y_end, x_end, img_h, img_w):
    """Patch icine dusen bbox'lari yeni koordinatlara donusturur.

    Bbox YOLO format: [cls_id, xc, yc, w, h] (normalize 0-1, orijinal goruntu icin)
    Return: patch icindeki bbox'lar (normalize 0-1, patch icin)
    """
    patch_h = y_end - y_start
    patch_w = x_end - x_start
    patch_bboxes = []

    for cls_id, xc, yc, w, h in bboxes:
        # Orijinal piksel koordinatlarina cevir
        abs_xc = xc * img_w
        abs_yc = yc * img_h
        abs_w = w * img_w
        abs_h = h * img_h

        # Bbox sinirlari
        abs_x1 = abs_xc - abs_w / 2
        abs_y1 = abs_yc - abs_h / 2
        abs_x2 = abs_xc + abs_w / 2
        abs_y2 = abs_yc + abs_h / 2

        # Patch ile kesisim
        inter_x1 = max(abs_x1, x_start)
        inter_y1 = max(abs_y1, y_start)
        inter_x2 = min(abs_x2, x_end)
        inter_y2 = min(abs_y2, y_end)

        if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
            continue

        # Kesisim orani - bbox'un en az %50'si patch icinde olmali
        inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
        bbox_area = abs_w * abs_h
        if bbox_area > 0 and inter_area / bbox_area < 0.5:
            continue

        # Patch icindeki koordinatlara cevir (normalize)
        new_xc = (inter_x1 + inter_x2) / 2 - x_start
        new_yc = (inter_y1 + inter_y2) / 2 - y_start
        new_w = inter_x2 - inter_x1
        new_h = inter_y2 - inter_y1

        # Normalize (0-1, patch boyutuna gore)
        new_xc /= patch_w
        new_yc /= patch_h
        new_w /= patch_w
        new_h /= patch_h

        # Clamp
        new_xc = max(0.0, min(1.0, new_xc))
        new_yc = max(0.0, min(1.0, new_yc))
        new_w = max(0.001, min(1.0, new_w))
        new_h = max(0.001, min(1.0, new_h))

        patch_bboxes.append([cls_id, new_xc, new_yc, new_w, new_h])

    return patch_bboxes


def patch_image(img, bboxes, stem, suffix, out_images, out_labels, img_h, img_w):
    """Bir goruntuyu 3x3 patch'lere boler ve kaydeder.

    Return: kaydedilen patch sayisi
    """
    patches = compute_patch_coords(img_h, img_w)
    count = 0

    for idx, (y_start, x_start, y_end, x_end) in enumerate(patches):
        patch_stem = f"{stem}_p{idx}"
        patch_name = f"{patch_stem}{suffix}"

        # Zaten varsa atla
        if (out_images / patch_name).exists() and (out_labels / f"{patch_stem}.txt").exists():
            count += 1
            continue

        patch_img = img[y_start:y_end, x_start:x_end]
        patch_bboxes = extract_patch_bboxes(bboxes, y_start, x_start, y_end, x_end, img_h, img_w)

        imwrite_safe(out_images / patch_name, patch_img)
        save_yolo_labels(patch_bboxes, out_labels / f"{patch_stem}.txt")
        count += 1

    return count


def augment_image(image, bboxes):
    try:
        import albumentations as A

        transform = A.Compose([
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.Rotate(limit=45, border_mode=cv2.BORDER_REFLECT_101, p=0.3),
            A.GaussNoise(p=0.2),
            A.Blur(blur_limit=3, p=0.1),
        ], bbox_params=A.BboxParams(
            format='yolo',
            label_fields=['class_labels'],
            min_visibility=0.3,
        ))

        class_labels = [b[0] for b in bboxes]
        yolo_bboxes = [[b[1], b[2], b[3], b[4]] for b in bboxes]

        result = transform(image=image, bboxes=yolo_bboxes, class_labels=class_labels)

        new_bboxes = []
        for bbox, cls_id in zip(result['bboxes'], result['class_labels']):
            new_bboxes.append([cls_id, bbox[0], bbox[1], bbox[2], bbox[3]])

        return result['image'], new_bboxes

    except ImportError:
        print("\n  [UYARI] albumentations yuklu degil. 'pip install albumentations' calistir.")
        return augment_simple(image, bboxes)


def augment_simple(image, bboxes):
    aug_type = random.choice(["hflip", "vflip", "rotate90", "brightness"])
    if aug_type == "hflip":
        image = cv2.flip(image, 1)
        bboxes = [[b[0], 1.0 - b[1], b[2], b[3], b[4]] for b in bboxes]
    elif aug_type == "vflip":
        image = cv2.flip(image, 0)
        bboxes = [[b[0], b[1], 1.0 - b[2], b[3], b[4]] for b in bboxes]
    elif aug_type == "rotate90":
        image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
        bboxes = [[b[0], b[2], 1.0 - b[1], b[4], b[3]] for b in bboxes]
    elif aug_type == "brightness":
        factor = random.uniform(0.8, 1.2)
        image = np.clip(image * factor, 0, 255).astype(np.uint8)
    return image, bboxes


def split_train_val(image_files):
    random.seed(SEED)
    shuffled = list(image_files)
    random.shuffle(shuffled)
    val_count = max(1, int(len(shuffled) * VAL_RATIO))
    return shuffled[val_count:], shuffled[:val_count]


def process_patches_and_augment(img_path, in_labels, out_images, out_labels, do_augment=True):
    """Bir goruntuyu patch'le, orijinal patch'leri kaydet, augmentation uygula.

    Return: (patch_sayisi, augmented_sayisi)
    """
    stem = img_path.stem
    suffix = img_path.suffix

    img = imread_safe(img_path)
    if img is None:
        return 0, 0

    img_h, img_w = img.shape[:2]
    lbl_path = in_labels / f"{stem}.txt"
    bboxes = load_yolo_labels(lbl_path)

    # Orijinal patch'leri kaydet
    patch_count = patch_image(img, bboxes, stem, suffix, out_images, out_labels, img_h, img_w)

    aug_count = 0
    if not do_augment:
        return patch_count, 0

    # Her patch icin augmentation
    patches = compute_patch_coords(img_h, img_w)
    for idx, (y_start, x_start, y_end, x_end) in enumerate(patches):
        patch_stem = f"{stem}_p{idx}"
        patch_img = img[y_start:y_end, x_start:x_end]
        patch_bboxes = extract_patch_bboxes(bboxes, y_start, x_start, y_end, x_end, img_h, img_w)

        for aug_idx in range(AUG_PER_IMAGE):
            aug_stem = f"{patch_stem}_aug{aug_idx}"
            if (out_labels / f"{aug_stem}.txt").exists():
                continue
            aug_img, aug_bboxes = augment_image(patch_img, patch_bboxes)
            imwrite_safe(out_images / f"{aug_stem}{suffix}", aug_img)
            save_yolo_labels(aug_bboxes, out_labels / f"{aug_stem}.txt")
            aug_count += 1

    return patch_count, aug_count


def is_image_fully_done(stem, out_labels):
    """Bir goruntunun tum patch + augmentation'lari tamamlanmis mi kontrol eder."""
    last_patch = PATCH_GRID * PATCH_GRID - 1
    last_aug = AUG_PER_IMAGE - 1
    last_stem = f"{stem}_p{last_patch}_aug{last_aug}"
    return (out_labels / f"{last_stem}.txt").exists()


def main():
    install_pause_handler()
    print_step_header("ADIM 3: Patching & Augmentation")
    print(f"Patch: {PATCH_GRID}x{PATCH_GRID} grid ({PATCH_SIZE}x{PATCH_SIZE} piksel, overlap'li)")
    print(f"Val orani: %{int(VAL_RATIO * 100)}")
    print(f"Augmentation/patch: {AUG_PER_IMAGE} kopya (rastgele Flip+Rotate+Noise+Blur)")
    print(f"Girdi:  {STEP2_NORM}")
    print(f"Cikti:  {STEP3_AUG}")
    print("Ctrl+C ile durdurup tekrar calistirabilirsiniz.\n")

    in_train_images = STEP2_NORM / "train" / "images"
    in_train_labels = STEP2_NORM / "train" / "labels"

    if not in_train_images.exists():
        print(f"[HATA] {in_train_images} bulunamadi. Once step2'yi calistir.")
        return

    image_files = get_image_files(in_train_images)
    print(f"Toplam train goruntusu: {len(image_files)}")

    train_files, val_files = split_train_val(image_files)
    print(f"Train: {len(train_files)}, Val: {len(val_files)}")

    patches_per_img = PATCH_GRID * PATCH_GRID
    print(f"Tahmini cikti: Train ~{len(train_files) * patches_per_img * (1 + AUG_PER_IMAGE)} patch, "
          f"Val ~{len(val_files) * patches_per_img} patch")

    # --- Validasyon: patch'le ama augmentation YAPMA ---
    out_val = STEP3_AUG / "val"
    out_val_images = ensure_dir(out_val / "images")
    out_val_labels = ensure_dir(out_val / "labels")

    val_skipped = 0
    val_patches = 0
    print(f"\n--- VAL (patch, augmentation yok) ---")
    for img_path in val_files:
        stem = img_path.stem
        # Son patch varsa atla
        if (out_val_labels / f"{stem}_p{patches_per_img - 1}.txt").exists():
            val_skipped += 1
            continue
        pc, _ = process_patches_and_augment(img_path, in_train_labels, out_val_images, out_val_labels, do_augment=False)
        val_patches += pc
    print(f"  Val: {len(val_files)} goruntu -> {val_patches} yeni patch ({val_skipped} zaten vardi)")

    # --- Train: patch + augmentation ---
    out_train = STEP3_AUG / "train"
    out_train_images = ensure_dir(out_train / "images")
    out_train_labels = ensure_dir(out_train / "labels")

    total = len(train_files)
    already_done = sum(1 for f in train_files if is_image_fully_done(f.stem, out_train_labels))
    remaining = total - already_done
    run_limit = compute_run_limit(remaining)
    print(f"\n--- TRAIN (patch + augmentation) ---")
    print(f"[TRAIN] {total} goruntu, {already_done} zaten islenmis, kalan: {remaining}")
    if run_limit < remaining:
        print(f"  --run limiti: bu turda {run_limit} dosya islenecek")

    processed = 0
    skipped = 0
    total_patches = 0
    total_augmented = 0

    for i, img_path in enumerate(train_files):
        stem = img_path.stem

        if is_image_fully_done(stem, out_train_labels):
            skipped += 1
            print_progress(processed, total, skipped, "train")
            continue

        pc, ac = process_patches_and_augment(img_path, in_train_labels, out_train_images, out_train_labels, do_augment=True)
        total_patches += pc
        total_augmented += ac
        processed += 1
        print_progress(processed, total, skipped, "train")

        if check_pause() or check_run_limit():
            print(f"\n  train: {processed} islendi, {skipped} atlandi")
            print(f"  {total_patches} patch, {total_augmented} augmented")
            return

    print(f"\n  Yeni islenen: {processed}, Atlanan: {skipped}")
    print(f"  Yeni patch: {total_patches}, Yeni augmented: {total_augmented}")

    # --- Test: patch'le ama augmentation YAPMA ---
    in_test = STEP2_NORM / "test"
    out_test = STEP3_AUG / "test"
    if in_test.exists() and (in_test / "images").exists():
        out_test_images = ensure_dir(out_test / "images")
        out_test_labels = ensure_dir(out_test / "labels")
        in_test_labels = in_test / "labels"
        test_imgs = get_image_files(in_test / "images")
        test_skipped = 0
        test_patches = 0
        print(f"\n--- TEST (patch, augmentation YOK) ---")
        for img_path in test_imgs:
            stem = img_path.stem
            if (out_test_labels / f"{stem}_p{patches_per_img - 1}.txt").exists():
                test_skipped += 1
                continue
            pc, _ = process_patches_and_augment(img_path, in_test_labels, out_test_images, out_test_labels, do_augment=False)
            test_patches += pc
        print(f"  Test: {len(test_imgs)} goruntu -> {test_patches} yeni patch ({test_skipped} zaten vardi)")

    print_step_done("Adim 3 - train", out_train)
    print_step_done("Adim 3 - val", out_val)
    if (STEP3_AUG / "test").exists():
        print_step_done("Adim 3 - test", STEP3_AUG / "test")

    print("\n" + "=" * 60)
    print("Adim 3 tamamlandi. Sonraki adim: step4_train.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
