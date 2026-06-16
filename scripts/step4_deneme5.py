"""
DENEME 5: EMA NaN Fix + Optimize Edilmis Parametreler

Degisiklikler (onceki denemelere gore):
    - amp=False  (EMA NaN/Inf sorununu cozer, float16 tasmasi onlenir)
    - lr0=0.005  (varsayilan 0.01'den dusuk, gradyan patlamasini onler)
    - batch=16   (32'den dusuk, daha stabil gradyanlar)

Plan:
    1. Set1: 5 epoch (hizli test - EMA fix calisiyor mu?)
    2. Set2: 50 epoch (tam egitim)

Kullanim:
    python scripts/step4_deneme5.py
"""
import sys
from pathlib import Path
from utils import STEP3_AUG, MODELS_DIR, ensure_dir, print_step_header, install_pause_handler


# ===== DENEME 5 PARAMETRELERI =====
IMG_SIZE = 640
PATIENCE = 10
CONF = 0.2
LR0 = 0.005       # Varsayilan 0.01 -> 0.005 (EMA stabilitesi icin)
BATCH_SIZE = 16    # 32 -> 16 (daha stabil gradyanlar)
AMP = False        # True -> False (float16 tasmasi = EMA NaN, bu cozer)

# Set bazli epoch sayilari
SET1_EPOCHS = 5    # Hizli test: EMA fix calisiyor mu?
SET2_EPOCHS = 50   # Tam egitim


def get_short_path(long_path):
    """Windows 8.3 kisa yol formatini doner."""
    import ctypes
    buf = ctypes.create_unicode_buffer(260)
    ctypes.windll.kernel32.GetShortPathNameW(str(long_path), buf, 260)
    return buf.value if buf.value else str(long_path)


def create_balanced_yaml(set_name):
    """Dengeli set icin dataset.yaml olusturur."""
    train_dir = STEP3_AUG / set_name
    yaml_path = train_dir / "dataset.yaml"

    base_short = get_short_path(STEP3_AUG.resolve())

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


def train_set(set_name, model_name, epochs):
    """Tek bir dengeli set ile egitim yapar."""
    from ultralytics import YOLO

    print(f"\n{'='*60}")
    print(f"  DENEME 5 EGITIM: {set_name} -> {model_name}")
    print(f"  Epochs: {epochs} | Batch: {BATCH_SIZE} | LR: {LR0}")
    print(f"  AMP: {AMP} | Patience: {PATIENCE} | Conf: {CONF}")
    print(f"{'='*60}")

    yaml_path = create_balanced_yaml(set_name)

    model = YOLO("yolov8n.pt")
    results = model.train(
        data=str(yaml_path),
        epochs=epochs,
        imgsz=IMG_SIZE,
        batch=BATCH_SIZE,
        project=get_short_path(MODELS_DIR.resolve()),
        name=model_name,
        patience=PATIENCE,
        optimizer="AdamW",
        lr0=LR0,
        amp=AMP,
        save=True,
        verbose=True,
        workers=0,
        conf=CONF,
    )
    print(f"\nModel kaydedildi: {MODELS_DIR / model_name}")
    return results


def main():
    install_pause_handler()
    print_step_header("DENEME 5: EMA Fix + Optimize Parametreler")
    print(f"Degisiklikler: amp=False, lr0={LR0}, batch={BATCH_SIZE}")
    print(f"Set1: {SET1_EPOCHS} epoch (hizli test)")
    print(f"Set2: {SET2_EPOCHS} epoch (tam egitim)")
    print(f"Her set: 22,200 goruntu (11,100 mitozlu + 11,100 mitozsuz)")
    print(f"Val: mevcut step3 val | Test: mevcut step3 test")
    print()

    try:
        from ultralytics import YOLO
    except ImportError:
        print("\n[HATA] ultralytics yuklu degil: pip install ultralytics")
        return

    ensure_dir(MODELS_DIR)

    # Set 1 - 5 epoch hizli test
    print("\n" + "#" * 60)
    print("  FAZA 1: Set1 - 5 epoch hizli test (EMA fix kontrolu)")
    print("#" * 60)
    train_set("YariyariyaTrainset1", "deneme5_set1", SET1_EPOCHS)

    # Set 2 - 50 epoch tam egitim
    print("\n" + "#" * 60)
    print("  FAZA 2: Set2 - 50 epoch tam egitim")
    print("#" * 60)
    train_set("YariyariyaTrainset2", "deneme5_set2", SET2_EPOCHS)

    print("\n" + "=" * 60)
    print("DENEME 5 TAMAMLANDI!")
    print(f"Set1 (5ep): {MODELS_DIR / 'deneme5_set1'}")
    print(f"Set2 (50ep): {MODELS_DIR / 'deneme5_set2'}")
    print("Sonraki adim: step5_evaluate.py ile test et")
    print("=" * 60)


if __name__ == "__main__":
    main()
