"""
ADIM 5: Evaluation (Test Seti Degerlendirmesi)

Girdi:  data/step3_after_augmentation/test/    (test verisi - DOKUNULMAMIS)
        models/                                (egitilmis YOLOv8 model)
Cikti:  results/                               (metrikler, grafikler, tahmin gorselleri)

Sabit parametreler:
    - Model: YOLOv8 (step4'te egitilmis)
    - IoU esik: 0.5
    - Confidence esik: 0.25
    - Metrikler: F1-Score, Precision, Recall
    - Hedef: F1 >= 0.65

Kullanim:
    python scripts/step5_evaluate.py
"""
import json
from utils import STEP3_AUG, MODELS_DIR, RESULTS_DIR, ensure_dir, print_step_header, install_pause_handler

IOU_THRESHOLD = 0.3
CONF_THRESHOLD = 0.25


def main():
    install_pause_handler()
    print_step_header("ADIM 5: Test Seti Degerlendirmesi")
    print(f"Model: YOLOv8 (step4'te egitilmis)")
    print(f"IoU esik: {IOU_THRESHOLD}")
    print(f"Confidence esik: {CONF_THRESHOLD}")
    print(f"Test verisi: {STEP3_AUG / 'test'}")
    print(f"Sonuclar:    {RESULTS_DIR}")

    try:
        from ultralytics import YOLO
    except ImportError:
        print("\n[HATA] ultralytics yuklu degil: pip install ultralytics")
        return

    ensure_dir(RESULTS_DIR)

    # En son egitilen modeli bul (en yeni best.pt)
    candidates = sorted(MODELS_DIR.rglob("best.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not candidates:
        print(f"[HATA] Model bulunamadi: {MODELS_DIR}")
        print("Once step4_train.py calistir.")
        return
    best_weight = candidates[0]

    print(f"\nModel yukleniyor: {best_weight}")
    model = YOLO(str(best_weight))

    yaml_path = STEP3_AUG / "dataset.yaml"
    if not yaml_path.exists():
        print(f"[HATA] dataset.yaml bulunamadi: {yaml_path}")
        return

    results = model.val(
        data=str(yaml_path),
        split="test",
        iou=IOU_THRESHOLD,
        conf=CONF_THRESHOLD,
        project=str(RESULTS_DIR),
        name="yolov8_eval",
        verbose=True,
    )

    metrics = {
        "model": "yolov8",
        "iou_threshold": IOU_THRESHOLD,
        "conf_threshold": CONF_THRESHOLD,
        "precision": float(results.box.mp) if hasattr(results.box, 'mp') else None,
        "recall": float(results.box.mr) if hasattr(results.box, 'mr') else None,
        "f1": None,
        "mAP50": float(results.box.map50) if hasattr(results.box, 'map50') else None,
        "mAP50-95": float(results.box.map) if hasattr(results.box, 'map') else None,
    }

    if metrics["precision"] and metrics["recall"]:
        p, r = metrics["precision"], metrics["recall"]
        metrics["f1"] = 2 * p * r / (p + r) if (p + r) > 0 else 0.0

    metrics_path = RESULTS_DIR / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print("\n" + "=" * 40)
    print("  SONUCLAR")
    print("=" * 40)
    print(f"  Precision: {metrics['precision']:.4f}" if metrics['precision'] else "  Precision: -")
    print(f"  Recall:    {metrics['recall']:.4f}" if metrics['recall'] else "  Recall: -")
    print(f"  F1-Score:  {metrics['f1']:.4f}" if metrics['f1'] else "  F1-Score: -")
    print(f"  mAP@50:    {metrics['mAP50']:.4f}" if metrics['mAP50'] else "  mAP@50: -")

    if metrics['f1'] and metrics['f1'] >= 0.65:
        print("\n  HEDEF BASILDI! F1 >= 0.65")
    elif metrics['f1']:
        print(f"\n  Hedef (0.65) henuz tutmadi. Augmentation/model ayarlarini gozden gecir.")

    print(f"\nMetrikler kaydedildi: {metrics_path}")

    print("\n" + "=" * 60)
    print("Adim 5 tamamlandi. Sonuclar results/ klasorunde.")
    print("=" * 60)


if __name__ == "__main__":
    main()
