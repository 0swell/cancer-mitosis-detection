"""
Dengeli train setleri olusturur.
Mevcut step3 verisine DOKUNMAZ, yeni klasorlere kopyalar.

YariyariyaTrainset1: 11100 mitozlu + 11100 mitozsuz (rastgele A grubu)
YariyariyaTrainset2: 11100 mitozlu + 11100 mitozsuz (rastgele B grubu)
Her iki sette mitozlular ayni, mitozsuzlar farkli.
"""
import random
import shutil
from pathlib import Path

random.seed(42)

BASE = Path("C:/Users/osman/Desktop/saglıktaYapayZeka/data/step3_after_augmentation")
TRAIN_IMAGES = BASE / "train" / "images"
TRAIN_LABELS = BASE / "train" / "labels"

SET1_DIR = BASE / "YariyariyaTrainset1"
SET2_DIR = BASE / "YariyariyaTrainset2"


def get_mitosis_and_background():
    """Mitozlu ve mitozsuz dosyalari ayir."""
    mitosis = []
    background = []
    for label_file in TRAIN_LABELS.glob("*.txt"):
        stem = label_file.stem
        content = label_file.read_text().strip()
        if content:
            mitosis.append(stem)
        else:
            background.append(stem)
    return mitosis, background


def find_image(stem):
    """Stem'den goruntu dosyasini bul."""
    for ext in ['.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp']:
        img = TRAIN_IMAGES / f"{stem}{ext}"
        if img.exists():
            return img
    return None


def copy_files(stems, out_dir):
    """Dosyalari yeni klasore kopyala."""
    img_dir = out_dir / "images"
    lbl_dir = out_dir / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    copied = 0
    for stem in stems:
        img = find_image(stem)
        lbl = TRAIN_LABELS / f"{stem}.txt"
        if img and lbl.exists():
            shutil.copy2(img, img_dir / img.name)
            shutil.copy2(lbl, lbl_dir / lbl.name)
            copied += 1
    return copied


def main():
    print("Mitozlu ve mitozsuz dosyalar ayriliyor...")
    mitosis, background = get_mitosis_and_background()
    print(f"  Mitozlu: {len(mitosis)}")
    print(f"  Mitozsuz: {len(background)}")

    # Mitozsuzlari karistir ve ikiye bol
    random.shuffle(background)
    n = len(mitosis)  # 11100

    if len(background) < 2 * n:
        print(f"[UYARI] Yeterli mitozsuz yok! {len(background)} < {2*n}")
        n = len(background) // 2

    bg_set1 = background[:n]
    bg_set2 = background[n:2*n]

    print(f"\nSet 1: {n} mitozlu + {len(bg_set1)} mitozsuz = {n + len(bg_set1)}")
    print(f"Set 2: {n} mitozlu + {len(bg_set2)} mitozsuz = {n + len(bg_set2)}")

    # Set 1
    print(f"\nYariyariyaTrainset1 olusturuluyor...")
    set1_stems = mitosis + bg_set1
    c1 = copy_files(set1_stems, SET1_DIR)
    print(f"  Kopyalanan: {c1}")

    # Set 2
    print(f"YariyariyaTrainset2 olusturuluyor...")
    set2_stems = mitosis + bg_set2
    c2 = copy_files(set2_stems, SET2_DIR)
    print(f"  Kopyalanan: {c2}")

    # Ortak mitozsuz kontrol
    overlap = set(bg_set1) & set(bg_set2)
    print(f"\nSet1-Set2 ortak mitozsuz: {len(overlap)} (0 olmali)")

    print("\nTamamlandi!")


if __name__ == "__main__":
    main()
