"""
ADIM 4B: YOLOv8 Dengeli Set Egitimi

Once YariyariyaTrainset1 ile egitir, sonra YariyariyaTrainset2 ile egitir.
Val ve Test mevcut step3 verisidir.

Kullanim:
    python scripts/step4_train_balanced.py
"""
import math
import sys
from pathlib import Path
from utils import STEP3_AUG, MODELS_DIR, ensure_dir, print_step_header, install_pause_handler, parse_run_arg


EPOCHS = 50
IMG_SIZE = 640
BATCH_SIZE = 32
PATIENCE = 10


def get_short_path(long_path):
    """Windows 8.3 kisa yol formatini doner."""
    import ctypes
    buf = ctypes.create_unicode_buffer(260)
    ctypes.windll.kernel32.GetShortPathNameW(str(long_path), buf, 260)
    return buf.value if buf.value else str(long_path)


def create_balanced_yaml(set_name):
    """Dengeli set icin dataset.yaml olusturur. Train = YariyariyaTrainsetX, Val/Test = mevcut."""
    train_dir = STEP3_AUG / set_name
    yaml_path = train_dir / "dataset.yaml"

    base_short = get_short_path(STEP3_AUG.resolve())
    train_short = get_short_path(train_dir.resolve())

    # Train: dengeli set, Val/Test: mevcut step3 verisi
    yaml_content = f"""path: {base_short}
train: {set_name}/images
val: val/images
test: test/images

nc: 1
names: ['mitosis']
"""
    with open(yaml_path, "w") as f:
        f.write(yaml_content)
    print(f"dataset.yaml olusturuldu: {yaml_path}")
    return yaml_path


def train_set(set_name, model_name):
    """Tek bir dengeli set ile egitim yapar. Varsa last.pt'den devam eder."""
    from ultralytics import YOLO

    print(f"\n{'='*60}")
    print(f"  EGITIM: {set_name} -> {model_name}")
    print(f"{'='*60}")

    # Resume kontrolu: last.pt varsa devam et
    last_pt = MODELS_DIR / model_name / "weights" / "last.pt"
    if last_pt.exists():
        print(f"  DEVAM: {last_pt} bulundu, kaldigi yerden devam ediyor...")
        model = YOLO(str(last_pt))
        results = model.train(resume=True)
    else:
        print(f"  YENI: Sifirdan egitim basliyor...")
        yaml_path = create_balanced_yaml(set_name)
        model = YOLO("yolov8n.pt")
        results = model.train(
            data=str(yaml_path),
            epochs=EPOCHS,
            imgsz=IMG_SIZE,
            batch=BATCH_SIZE,
            project=get_short_path(MODELS_DIR.resolve()),
            name=model_name,
            patience=PATIENCE,
            optimizer="AdamW",
            save=True,
            verbose=True,
            workers=0,
            conf=0.2,
        )
    print(f"\nModel kaydedildi: {MODELS_DIR / model_name}")
    return results


def main():
    install_pause_handler()
    print_step_header("ADIM 4B: Dengeli Set Egitimi")
    print(f"Epochs: {EPOCHS} (patience={PATIENCE})")
    print(f"Batch: {BATCH_SIZE} | ImgSize: {IMG_SIZE} | Conf: 0.2")
    print(f"Set1: 22,200 (11,100 mitozlu + 11,100 mitozsuz)")
    print(f"Set2: 22,200 (11,100 mitozlu + 11,100 mitozsuz)")
    print(f"Val: mevcut step3 val | Test: mevcut step3 test")
    print()

    try:
        from ultralytics import YOLO
    except ImportError:
        print("\n[HATA] ultralytics yuklu degil: pip install ultralytics")
        return

    ensure_dir(MODELS_DIR)

    # Set 1
    train_set("YariyariyaTrainset1", "balanced_set1")

    # Set 2
    train_set("YariyariyaTrainset2", "balanced_set2")

    print("\n" + "=" * 60)
    print("Her iki dengeli set egitimi tamamlandi!")
    print(f"Set1: {MODELS_DIR / 'balanced_set1'}")
    print(f"Set2: {MODELS_DIR / 'balanced_set2'}")
    print("Sonraki adim: step5_evaluate.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
