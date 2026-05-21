"""
Ortak yardimci fonksiyonlar.
Tum step script'leri bu dosyadaki fonksiyonlari kullanir.
"""
import math
import os
import signal
import shutil
import sys
import cv2
import numpy as np
from pathlib import Path

_paused = False
_run_limit = None
_run_counter = 0


def check_pause():
    """KeyboardInterrupt yakalandiysa True doner. Her dosya isleminden sonra cagrilir."""
    return _paused


def pause_handler(signum, frame):
    """Ctrl+C ile temiz durdurma. Tekrar calistirinca kaldigindan devam eder."""
    global _paused
    _paused = True
    print("\n\n  [PAUSE] Durduruluyor... Mevcut dosya tamamlaninca duracak.")
    print("  Tekrar calistirinca kaldigindan devam eder.\n")


def install_pause_handler():
    """Script basinda cagrilir. Ctrl+C'yi graceful pause'a cevirir."""
    signal.signal(signal.SIGINT, pause_handler)


def parse_run_arg():
    """--runN argumanini parse eder. N=0-100 arasi yuzde degeri. Yoksa 100 doner."""
    for arg in sys.argv[1:]:
        if arg.startswith("--run"):
            try:
                val = int(arg[5:])
                if 0 <= val <= 100:
                    return val
                print(f"[HATA] --run degeri 0-100 arasi olmali, verilen: {val}")
                sys.exit(1)
            except ValueError:
                print(f"[HATA] --run formatı yanlis. Ornek: --run15, --run100")
                sys.exit(1)
    return 100


def compute_run_limit(remaining_count):
    """Kalan dosya sayisina gore bu turda kac dosya islenecegini hesaplar."""
    global _run_limit, _run_counter
    pct = parse_run_arg()
    _run_counter = 0
    if pct >= 100:
        _run_limit = None
        return remaining_count
    _run_limit = max(1, math.ceil(remaining_count * pct / 100))
    return _run_limit


def check_run_limit():
    """Bir dosya islendikten sonra cagrilir. Limite ulasildiysa True doner."""
    global _run_counter
    if _run_limit is None:
        return False
    _run_counter += 1
    if _run_counter >= _run_limit:
        print(f"\n\n  [RUN LIMIT] Bu turda {_run_counter} dosya islendi (--run limiti).")
        print("  Devam etmek icin tekrar calistirin.\n")
        return True
    return False

PROJECT_ROOT = Path(__file__).parent.parent

DATA_DIR = PROJECT_ROOT / "data"
STEP0_RAW = DATA_DIR / "step0_raw"
STEP1_BBOX = DATA_DIR / "step1_after_bbox"
STEP2_NORM = DATA_DIR / "step2_after_normalization"
STEP3_AUG = DATA_DIR / "step3_after_augmentation"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return Path(path)


def copy_labels(src_labels_dir, dst_labels_dir):
    ensure_dir(dst_labels_dir)
    for f in Path(src_labels_dir).glob("*.txt"):
        shutil.copy2(f, dst_labels_dir / f.name)


def imread_safe(path):
    """Turkce karakter iceren path'lerden goruntu okur (cv2.imread bug workaround)."""
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def imwrite_safe(path, img):
    """Turkce karakter iceren path'lere goruntu yazar."""
    ext = Path(path).suffix
    result, buf = cv2.imencode(ext, img)
    if result:
        buf.tofile(str(path))
    return result


def get_image_files(directory, extensions=(".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")):
    directory = Path(directory)
    files = []
    for ext in extensions:
        files.extend(directory.glob(f"*{ext}"))
        files.extend(directory.glob(f"*{ext.upper()}"))
    return sorted(set(files))


def is_already_processed(output_dir, stem, check_image=True, check_label=True):
    """Bir dosyanin cikti klasorunde zaten mevcut olup olmadigini kontrol eder."""
    if check_image:
        img_exists = any((output_dir / "images").glob(f"{stem}.*"))
        if not img_exists:
            return False
    if check_label:
        lbl_exists = (output_dir / "labels" / f"{stem}.txt").exists()
        if not lbl_exists:
            return False
    return True


def print_progress(current, total, skipped, step_name=""):
    """Ilerleme durumunu yazdirir."""
    done = current + skipped
    pct = (done / total * 100) if total > 0 else 0
    bar_len = 30
    filled = int(bar_len * done / total) if total > 0 else 0
    bar = "#" * filled + "-" * (bar_len - filled)
    status = f"  [{bar}] {done}/{total} ({pct:.1f}%)"
    if skipped > 0:
        status += f" | {skipped} atlandi (zaten mevcut)"
    print(f"\r{status}", end="", flush=True)
    if done == total:
        print()


def print_step_header(step_name):
    print("=" * 60)
    print(f"  {step_name}")
    print("=" * 60)


def print_step_done(step_name, output_dir):
    print(f"\n[TAMAMLANDI] {step_name}")
    print(f"  Cikti klasoru: {output_dir}")
    n_images = len(get_image_files(output_dir / "images")) if (output_dir / "images").exists() else 0
    n_labels = len(list((output_dir / "labels").glob("*.txt"))) if (output_dir / "labels").exists() else 0
    print(f"  Goruntu sayisi: {n_images}")
    print(f"  Label sayisi: {n_labels}")
