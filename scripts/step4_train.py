"""
ADIM 4: YOLOv8 Model Egitimi

Girdi:  data/step3_after_augmentation/train/   (augmented train)
        data/step3_after_augmentation/val/     (validasyon)
Cikti:  models/                                (egitilmis model agirliklari)

Sabit parametreler:
    - Model: YOLOv8n
    - Epoch: 50
    - Image size: 640
    - Batch size: 32
    - Optimizer: AdamW (YOLOv8 varsayilan)
    - Early stopping: patience=10

Kullanim:
    python scripts/step4_train.py
"""
import math
from utils import STEP3_AUG, MODELS_DIR, ensure_dir, print_step_header, install_pause_handler, parse_run_arg

EPOCHS = 50
IMG_SIZE = 640
BATCH_SIZE = 32
PATIENCE = 10


def get_short_path(long_path):
    """Windows 8.3 kisa yol formatini doner (Turkce karakter sorunu icin)."""
    import ctypes
    buf = ctypes.create_unicode_buffer(260)
    ctypes.windll.kernel32.GetShortPathNameW(str(long_path), buf, 260)
    return buf.value if buf.value else str(long_path)


def create_dataset_yaml(data_dir):
    """YOLOv8 icin dataset.yaml olusturur."""
    yaml_path = data_dir / "dataset.yaml"
    short_path = get_short_path(data_dir.resolve())
    yaml_content = f"""path: {short_path}
train: train/images
val: val/images
test: test/images

nc: 1
names: ['mitosis']
"""
    with open(yaml_path, "w") as f:
        f.write(yaml_content)
    print(f"dataset.yaml olusturuldu: {yaml_path}")
    print(f"  path (short): {short_path}")
    return yaml_path


def main():
    install_pause_handler()
    print_step_header("ADIM 4: YOLOv8 Model Egitimi")
    print(f"Model: YOLOv8n")
    print(f"Epochs: {EPOCHS} (early stopping patience={PATIENCE})")
    print(f"Image size: {IMG_SIZE}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Optimizer: AdamW")
    print(f"Girdi:  {STEP3_AUG}")
    print(f"Cikti:  {MODELS_DIR}")
    run_pct = parse_run_arg()
    run_epochs = max(1, math.ceil(EPOCHS * run_pct / 100))
    if run_pct < 100:
        print(f"--run{run_pct}: Bu turda {run_epochs}/{EPOCHS} epoch calistirilacak")
    print("Ctrl+C ile durdurabilirsiniz. YOLOv8 checkpoint kaydeder, tekrar calistirinca resume eder.\n")

    try:
        from ultralytics import YOLO
    except ImportError:
        print("\n[HATA] ultralytics yuklu degil: pip install ultralytics")
        return

    ensure_dir(MODELS_DIR)

    yaml_path = create_dataset_yaml(STEP3_AUG)

    last_weight = MODELS_DIR / "yolov8_mitosis" / "weights" / "last.pt"
    if last_weight.exists():
        print(f"[RESUME] Onceki egitim bulundu, kaldigindan devam ediliyor: {last_weight}")
        model = YOLO(str(last_weight))
        results = model.train(resume=True)
    else:
        model = YOLO("yolov8n.pt")
        results = model.train(
            data=str(yaml_path),
            epochs=run_epochs,
            imgsz=IMG_SIZE,
            batch=BATCH_SIZE,
            project=get_short_path(MODELS_DIR.resolve()),
            name="yolov8_mitosis",
            patience=PATIENCE,
            optimizer="AdamW",
            save=True,
            verbose=True,
            workers=0,
        )

    print(f"\nModel kaydedildi: {MODELS_DIR / 'yolov8_mitosis'}")

    print("\n" + "=" * 60)
    print("Adim 4 tamamlandi. Sonraki adim: step5_evaluate.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
