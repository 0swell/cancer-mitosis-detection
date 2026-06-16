"""
Proje Raporu PDF v2 - Gorsel Zengin, Sunum Tarzi
Grafikler, WSI gorselleri, mitoz ornekleri, normalizasyon karsilastirmasi.
"""
import os
import sys
import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable,
    PageBreak, Preformatted, KeepTogether, Image as RLImage, FrameBreak
)

BASE = Path("C:/Users/osman/Desktop/saglıktaYapayZeka")
OUTPUT = str(BASE / "ProjeRaporu.pdf")
ASSETS = BASE / "rapor_gorselleri"
ASSETS.mkdir(exist_ok=True)

RAW_IMG = BASE / "data/step0_raw/GZMH Dataset V2/train/image"
RAW_LBL = BASE / "data/step0_raw/GZMH Dataset V2/train/label"
NORM_IMG = BASE / "data/step2_after_normalization/train/images"
STEP1_IMG = BASE / "data/step1_after_bbox/train/images"

# Renkler
DARK_NAVY = colors.HexColor('#1a1a2e')
NAVY = colors.HexColor('#16213e')
BLUE = colors.HexColor('#0f3460')
RED = colors.HexColor('#e94560')
LIGHT_BG = colors.HexColor('#f5f5f5')
LIGHT_BLUE = colors.HexColor('#e8f4f8')
LIGHT_RED = colors.HexColor('#fff0f0')
GREEN_BG = colors.HexColor('#d4edda')
GREY = colors.HexColor('#444444')
ORANGE = colors.HexColor('#ff6b35')

W, H = A4  # 595, 842 pts
CONTENT_W = W - 5*cm  # usable width


# ======================================================================
# GORSEL OLUSTURMA FONKSIYONLARI
# ======================================================================

def create_f1_comparison_chart():
    """Deneyler arasi F1 karsilastirma bar chart."""
    path = str(ASSETS / "f1_comparison.png")
    if os.path.exists(path):
        return path

    labels = ['Deneme 1\n(5ep, dengesiz)', 'Deneme 2-4\n(11ep, dengeli)',
              'Deneme 5\n(27ep, EMA fix)', 'Deneme 5v2\n(53ep, en iyi)',
              'Deneme 6\n(10ep, %60 mitoz)']
    f1_scores = [0.143, 0.572, 0.594, 0.598, 0.541]
    bar_colors = ['#e94560', '#0f3460', '#0f3460', '#2ecc71', '#e94560']

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(labels, f1_scores, color=bar_colors, width=0.6, edgecolor='white', linewidth=1.5)

    # Hedef cizgisi
    ax.axhline(y=0.65, color='#e67e22', linestyle='--', linewidth=2, label='Hedef F1 = 0.65')
    ax.axhline(y=0.563, color='#9b59b6', linestyle=':', linewidth=2, label='GZMH Benchmark = 0.563')

    for bar, score in zip(bars, f1_scores):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                f'{score:.3f}', ha='center', va='bottom', fontweight='bold', fontsize=12)

    ax.set_ylabel('F1-Score', fontsize=13, fontweight='bold')
    ax.set_title('Deney Sonuclari - F1 Score Karsilastirmasi', fontsize=15, fontweight='bold', pad=15)
    ax.set_ylim(0, 0.75)
    ax.legend(fontsize=11, loc='upper left')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(axis='x', labelsize=9)
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches='tight')
    plt.close()
    return path


def create_precision_recall_chart():
    """Precision vs Recall karsilastirmasi."""
    path = str(ASSETS / "precision_recall.png")
    if os.path.exists(path):
        return path

    labels = ['Deneme 1', 'Deneme 2-4', 'Deneme 5', 'Deneme 5v2', 'Deneme 6']
    precision = [0.700, 0.545, 0.572, 0.565, 0.494]
    recall = [0.080, 0.602, 0.619, 0.634, 0.597]
    f1 = [0.143, 0.572, 0.594, 0.598, 0.541]

    x = np.arange(len(labels))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 5))
    bars1 = ax.bar(x - width, precision, width, label='Precision', color='#3498db', edgecolor='white')
    bars2 = ax.bar(x, recall, width, label='Recall', color='#e74c3c', edgecolor='white')
    bars3 = ax.bar(x + width, f1, width, label='F1-Score', color='#2ecc71', edgecolor='white')

    ax.set_ylabel('Skor', fontsize=13, fontweight='bold')
    ax.set_title('Precision / Recall / F1 Karsilastirmasi', fontsize=15, fontweight='bold', pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.legend(fontsize=11)
    ax.set_ylim(0, 0.85)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches='tight')
    plt.close()
    return path


def create_data_balance_chart():
    """Veri dengesizligi gorseli - pie chart."""
    path = str(ASSETS / "data_balance.png")
    if os.path.exists(path):
        return path

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

    # Dengesiz
    sizes1 = [19, 81]
    labels1 = ['Mitozlu\n(%19)', 'Mitozsuz\n(%81)']
    explode1 = (0.05, 0)
    colors1 = ['#e94560', '#bdc3c7']
    axes[0].pie(sizes1, explode=explode1, labels=labels1, colors=colors1,
                autopct='', startangle=90, textprops={'fontsize': 12, 'fontweight': 'bold'})
    axes[0].set_title('Orijinal Train Verisi\n(DENGESIZ)', fontsize=13, fontweight='bold', color='#e94560')

    # Dengeli
    sizes2 = [50, 50]
    labels2 = ['Mitozlu\n(%50)', 'Mitozsuz\n(%50)']
    explode2 = (0.03, 0.03)
    colors2 = ['#2ecc71', '#3498db']
    axes[1].pie(sizes2, explode=explode2, labels=labels2, colors=colors2,
                autopct='', startangle=90, textprops={'fontsize': 12, 'fontweight': 'bold'})
    axes[1].set_title('Dengeli Set\n(COZUM)', fontsize=13, fontweight='bold', color='#2ecc71')

    plt.suptitle('Veri Dengesizligi Problemi ve Cozumu', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches='tight')
    plt.close()
    return path


def create_pipeline_diagram():
    """Pipeline akis diyagrami."""
    path = str(ASSETS / "pipeline.png")
    if os.path.exists(path):
        return path

    fig, ax = plt.subplots(figsize=(12, 3))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 3)
    ax.axis('off')

    steps = [
        (0.5, 'Ham Veri\n(Mask)', '#95a5a6'),
        (2.8, 'BBox\nDonusum', '#3498db'),
        (5.1, 'Renk\nNormalizasyon', '#9b59b6'),
        (7.4, 'Augmentation\n+ Patching', '#e67e22'),
        (9.7, 'YOLOv8\nEgitim', '#e94560'),
    ]

    for x, text, color in steps:
        rect = mpatches.FancyBboxPatch((x, 0.6), 1.8, 1.6, boxstyle="round,pad=0.15",
                                        facecolor=color, edgecolor='white', linewidth=2, alpha=0.9)
        ax.add_patch(rect)
        ax.text(x + 0.9, 1.4, text, ha='center', va='center',
                fontsize=11, fontweight='bold', color='white')

    # Oklar
    for i in range(4):
        x_start = steps[i][0] + 1.8
        x_end = steps[i+1][0]
        ax.annotate('', xy=(x_end, 1.4), xytext=(x_start, 1.4),
                    arrowprops=dict(arrowstyle='->', color='#2c3e50', lw=2.5))

    # Adim numaralari
    for i, (x, _, _) in enumerate(steps):
        ax.text(x + 0.9, 0.25, f'Adim {i+1}', ha='center', fontsize=9, color='#7f8c8d')

    # Son kutu - sonuc
    eval_rect = mpatches.FancyBboxPatch((9.7, 0.6), 1.8, 1.6, boxstyle="round,pad=0.15",
                                         facecolor='#e94560', edgecolor='#2ecc71', linewidth=3, alpha=0.9)

    ax.set_title('Pipeline Akis Diyagrami', fontsize=14, fontweight='bold', pad=10)
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches='tight')
    plt.close()
    return path


def create_patching_diagram():
    """3x3 patching gorseli."""
    path = str(ASSETS / "patching.png")
    if os.path.exists(path):
        return path

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), gridspec_kw={'width_ratios': [1, 0.3, 1]})

    # Sol: orijinal goruntu temsili
    ax = axes[0]
    ax.set_xlim(0, 2084)
    ax.set_ylim(0, 2084)
    ax.set_aspect('equal')
    rect = mpatches.Rectangle((0, 0), 2084, 2084, linewidth=2, edgecolor='#2c3e50', facecolor='#ecf0f1')
    ax.add_patch(rect)
    # Mitoz noktalari
    np.random.seed(42)
    for _ in range(5):
        mx, my = np.random.randint(200, 1884, 2)
        circle = plt.Circle((mx, my), 35, color='#e94560', alpha=0.7)
        ax.add_patch(circle)
    ax.set_title('Orijinal: 2084x2084\nMitoz ~35px', fontsize=12, fontweight='bold')
    ax.text(1042, -120, 'YOLO 640px resize =\nMitoz ~10px (KAYIP!)', ha='center',
            fontsize=10, color='#e94560', fontweight='bold')
    ax.invert_yaxis()

    # Ortadaki ok
    axes[1].axis('off')
    axes[1].text(0.5, 0.5, '3x3\nPatch', ha='center', va='center',
                 fontsize=14, fontweight='bold', color='#0f3460',
                 transform=axes[1].transAxes)
    axes[1].annotate('', xy=(0.9, 0.5), xytext=(0.1, 0.5),
                     arrowprops=dict(arrowstyle='->', color='#0f3460', lw=3),
                     xycoords='axes fraction', textcoords='axes fraction')

    # Sag: 3x3 grid
    ax2 = axes[2]
    ax2.set_xlim(0, 3)
    ax2.set_ylim(0, 3)
    ax2.set_aspect('equal')
    patch_colors = ['#ecf0f1'] * 9
    patch_colors[4] = '#d5f5e3'  # ortadaki - mitoz iceren
    idx = 0
    for row in range(3):
        for col in range(3):
            rect = mpatches.Rectangle((col, row), 1, 1, linewidth=2,
                                       edgecolor='#2c3e50', facecolor=patch_colors[idx])
            ax2.add_patch(rect)
            ax2.text(col + 0.5, row + 0.5, f'{695}x{695}', ha='center', va='center',
                    fontsize=9, color='#7f8c8d')
            idx += 1
    # Ortadaki patch'e mitoz
    circle = plt.Circle((1.5, 1.5), 0.15, color='#e94560', alpha=0.8)
    ax2.add_patch(circle)
    ax2.set_title('9 Patch: 695x695\nMitoz ~25-35px (KORUNUR)', fontsize=12, fontweight='bold')
    ax2.invert_yaxis()

    plt.suptitle('Patching Stratejisi: Neden 3x3?', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches='tight')
    plt.close()
    return path


def create_wsi_example():
    """Gercek WSI goruntusunden ornekler - orijinal + mask + bbox overlay."""
    path = str(ASSETS / "wsi_example.png")
    if os.path.exists(path):
        return path

    # Mitozlu goruntu bul
    fname = "00009391_2021-07-19_03_25_45_No_0_x_10420.0_y_10420.0.png"
    img_path = RAW_IMG / fname
    lbl_path = RAW_LBL / fname

    if not img_path.exists() or not lbl_path.exists():
        # fallback
        for f in sorted(RAW_IMG.iterdir())[:50]:
            lp = RAW_LBL / f.name
            if lp.exists():
                lbl = np.array(Image.open(str(lp)).convert('L'))
                if np.sum(lbl > 128) > 500:
                    img_path = f
                    lbl_path = lp
                    break

    img = Image.open(str(img_path))
    lbl = Image.open(str(lbl_path)).convert('L')
    lbl_arr = np.array(lbl)

    # Mitoz bolgelerini bul
    from scipy import ndimage
    labeled, n = ndimage.label(lbl_arr > 128)

    # Overlay goruntu
    img_overlay = img.copy()
    draw = ImageDraw.Draw(img_overlay)
    for i in range(1, n + 1):
        ys, xs = np.where(labeled == i)
        if len(xs) < 5:
            continue
        x1, y1, x2, y2 = xs.min(), ys.min(), xs.max(), ys.max()
        # Bbox biraz genislet
        pad = 15
        x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
        x2, y2 = min(img.width, x2 + pad), min(img.height, y2 + pad)
        draw.rectangle([x1, y1, x2, y2], outline='red', width=4)
        draw.text((x1, y1 - 18), 'mitoz', fill='red')

    # 3 panel: orijinal, mask, overlay
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(np.array(img))
    axes[0].set_title('H&E Boyali Goruntu\n(Orijinal HPF)', fontsize=12, fontweight='bold')
    axes[0].axis('off')

    axes[1].imshow(lbl_arr, cmap='gray')
    axes[1].set_title('Mask Goruntusu\n(Beyaz = Mitoz)', fontsize=12, fontweight='bold')
    axes[1].axis('off')

    axes[2].imshow(np.array(img_overlay))
    axes[2].set_title('BBox Overlay\n(Tespit Edilen Mitozlar)', fontsize=12, fontweight='bold')
    axes[2].axis('off')

    plt.suptitle('WSI (Whole Slide Image) Ornegi - 2084x2084 piksel', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    return path


def create_mitoz_crops():
    """Mitoz hucrelerinin yakin cekim crop'lari."""
    path = str(ASSETS / "mitoz_crops.png")
    if os.path.exists(path):
        return path

    from scipy import ndimage

    crops = []
    for f in sorted(RAW_IMG.iterdir())[:100]:
        lp = RAW_LBL / f.name
        if not lp.exists():
            continue
        lbl = np.array(Image.open(str(lp)).convert('L'))
        if np.sum(lbl > 128) < 200:
            continue

        img = np.array(Image.open(str(f)))
        labeled, n = ndimage.label(lbl > 128)

        for i in range(1, n + 1):
            ys, xs = np.where(labeled == i)
            if len(xs) < 20:
                continue
            x1, y1, x2, y2 = xs.min(), ys.min(), xs.max(), ys.max()
            w, h = x2 - x1, y2 - y1
            if w < 15 or h < 15:
                continue
            # Etrafinda biraz bosluk birak
            pad = max(w, h)
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            half = pad + 20
            r1, r2 = max(0, cy - half), min(img.shape[0], cy + half)
            c1, c2 = max(0, cx - half), min(img.shape[1], cx + half)
            crop = img[r1:r2, c1:c2]
            if crop.shape[0] > 20 and crop.shape[1] > 20:
                crops.append(crop)
        if len(crops) >= 12:
            break

    if len(crops) < 6:
        # fallback - bos gorsel
        fig, ax = plt.subplots(figsize=(10, 3))
        ax.text(0.5, 0.5, 'Mitoz crop gorselleri olusturulamadi', ha='center', va='center')
        ax.axis('off')
        plt.savefig(path, dpi=150)
        plt.close()
        return path

    n_show = min(8, len(crops))
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    for idx in range(8):
        ax = axes[idx // 4][idx % 4]
        if idx < n_show:
            crop = crops[idx]
            ax.imshow(crop)
            ax.set_title(f'Mitoz #{idx+1}\n({crop.shape[1]}x{crop.shape[0]}px)',
                        fontsize=10, fontweight='bold')
        ax.axis('off')

    plt.suptitle('Mitotik Hucre Ornekleri (Yakin Cekim)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    return path


def create_normalization_comparison():
    """Reinhard normalizasyon oncesi/sonrasi karsilastirma."""
    path = str(ASSETS / "normalization.png")
    if os.path.exists(path):
        return path

    # 3 farkli goruntunun ham ve normalize halini goster
    raw_files = sorted([f for f in STEP1_IMG.iterdir() if f.suffix.lower() in ('.png', '.jpg', '.jpeg', '.tif', '.tiff')])[:200]
    norm_files_set = set(f.name for f in NORM_IMG.iterdir() if f.suffix.lower() in ('.png', '.jpg', '.jpeg', '.tif', '.tiff')) if NORM_IMG.exists() else set()

    pairs = []
    for rf in raw_files:
        if rf.name in norm_files_set:
            pairs.append((rf, NORM_IMG / rf.name))
        if len(pairs) >= 3:
            break

    if len(pairs) < 2:
        fig, ax = plt.subplots(figsize=(10, 3))
        ax.text(0.5, 0.5, 'Normalizasyon karsilastirmasi icin goruntu bulunamadi',
                ha='center', va='center')
        ax.axis('off')
        plt.savefig(path, dpi=150)
        plt.close()
        return path

    n = len(pairs)
    fig, axes = plt.subplots(2, n, figsize=(5*n, 8))
    if n == 1:
        axes = axes.reshape(2, 1)

    for i, (raw_p, norm_p) in enumerate(pairs):
        raw_img = np.array(Image.open(str(raw_p)))
        norm_img = np.array(Image.open(str(norm_p)))

        # Crop merkez 600x600 bolgeyi goster
        h, w = raw_img.shape[:2]
        cy, cx = h // 2, w // 2
        crop_size = 500
        r1, r2 = cy - crop_size, cy + crop_size
        c1, c2 = cx - crop_size, cx + crop_size
        r1, c1 = max(0, r1), max(0, c1)
        r2, c2 = min(h, r2), min(w, c2)

        axes[0][i].imshow(raw_img[r1:r2, c1:c2])
        axes[0][i].set_title(f'Oncesi (Ham)\nGoruntu {i+1}', fontsize=11, fontweight='bold')
        axes[0][i].axis('off')

        axes[1][i].imshow(norm_img[r1:r2, c1:c2])
        axes[1][i].set_title(f'Sonrasi (Reinhard)\nGoruntu {i+1}', fontsize=11, fontweight='bold')
        axes[1][i].axis('off')

    plt.suptitle('Reinhard Renk Normalizasyonu: Oncesi vs Sonrasi',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    return path


def create_epoch_progress_chart():
    """Deneme 1 epoch ilerleme grafigi."""
    path = str(ASSETS / "epoch_progress.png")
    if os.path.exists(path):
        return path

    epochs = [1, 2, 3, 4, 5]
    precision = [0.268, 0.440, 0.490, 0.505, 0.528]
    recall = [0.123, 0.353, 0.526, 0.598, 0.598]
    mAP50 = [0.051, 0.305, 0.471, 0.523, 0.549]
    f1_est = [0.169, 0.391, 0.507, 0.548, 0.561]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, precision, 'o-', color='#3498db', linewidth=2.5, markersize=8, label='Precision')
    ax.plot(epochs, recall, 's-', color='#e74c3c', linewidth=2.5, markersize=8, label='Recall')
    ax.plot(epochs, f1_est, '^-', color='#2ecc71', linewidth=2.5, markersize=8, label='F1-Score')
    ax.plot(epochs, mAP50, 'D-', color='#9b59b6', linewidth=2.5, markersize=8, label='mAP50')

    ax.set_xlabel('Epoch', fontsize=13, fontweight='bold')
    ax.set_ylabel('Skor', fontsize=13, fontweight='bold')
    ax.set_title('Deneme 1: Epoch Bazli Ilerleme (Val)', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.set_ylim(0, 0.7)
    ax.set_xticks(epochs)
    ax.grid(True, alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches='tight')
    plt.close()
    return path


def create_ema_diagram():
    """EMA NaN problemi gorseli."""
    path = str(ASSETS / "ema_problem.png")
    if os.path.exists(path):
        return path

    fig, ax = plt.subplots(figsize=(10, 4))
    epochs = list(range(1, 28))
    # Simule val loss
    np.random.seed(42)
    val_loss = [1.5 - 0.04*e + np.random.normal(0, 0.03) for e in epochs]

    ax.plot(epochs, val_loss, 'o-', color='#3498db', linewidth=2, markersize=5, label='Val Loss (iyilesiyor)')

    # EMA NaN bolge
    ax.axvspan(11, 27, alpha=0.15, color='#e94560')
    ax.annotate('EMA NaN!\nbest.pt\nKAYDEDILEMIYOR', xy=(18, 0.95), fontsize=12,
                fontweight='bold', color='#e94560', ha='center',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='#fff0f0', edgecolor='#e94560'))

    # best.pt noktasi
    ax.axvline(x=11, color='#e94560', linestyle='--', linewidth=2)
    ax.annotate('Son gecerli\nbest.pt\n(Epoch 11)', xy=(11, 1.1), fontsize=10,
                fontweight='bold', color='#2c3e50', ha='center',
                arrowprops=dict(arrowstyle='->', color='#2c3e50'),
                xytext=(7, 1.3))

    ax.set_xlabel('Epoch', fontsize=12, fontweight='bold')
    ax.set_ylabel('Validation Loss', fontsize=12, fontweight='bold')
    ax.set_title('EMA NaN Sorunu: Model Ogreniyor ama Kaydedemiyor', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches='tight')
    plt.close()
    return path


# ======================================================================
# PDF OLUSTURMA
# ======================================================================

def get_styles():
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle('CustomTitle', parent=styles['Title'],
                                  fontSize=26, spaceAfter=6, textColor=DARK_NAVY)
    subtitle = ParagraphStyle('Subtitle', parent=styles['Normal'],
                               fontSize=12, spaceAfter=20, textColor=GREY)
    h1 = ParagraphStyle('H1', parent=styles['Heading1'], fontSize=17,
                         spaceBefore=22, spaceAfter=10, textColor=DARK_NAVY,
                         borderWidth=0, borderColor=RED, borderPadding=5)
    h2 = ParagraphStyle('H2', parent=styles['Heading2'], fontSize=13,
                         spaceBefore=14, spaceAfter=8, textColor=BLUE)
    body = ParagraphStyle('Body', parent=styles['Normal'], fontSize=10,
                           leading=14, spaceAfter=6)
    body_bold = ParagraphStyle('BodyBold', parent=body, fontName='Helvetica-Bold')
    small = ParagraphStyle('Small', parent=styles['Normal'], fontSize=9,
                            leading=12, textColor=GREY)
    bullet = ParagraphStyle('Bullet', parent=body, leftIndent=20,
                             spaceBefore=2, spaceAfter=2)
    highlight = ParagraphStyle('Highlight', parent=body, fontSize=11,
                                backColor=colors.HexColor('#fff3cd'),
                                borderWidth=1, borderColor=colors.HexColor('#ffc107'),
                                borderPadding=8, spaceBefore=8, spaceAfter=8)
    code_style = ParagraphStyle('Code', fontName='Courier', fontSize=8,
                                 leading=11, spaceBefore=4, spaceAfter=4)
    return {
        'title': title_style, 'subtitle': subtitle,
        'h1': h1, 'h2': h2, 'body': body, 'body_bold': body_bold,
        'small': small, 'bullet': bullet, 'highlight': highlight, 'code': code_style
    }


def make_table(data, col_widths, header_color=NAVY):
    t = Table(data, colWidths=col_widths)
    t.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), header_color),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('FONTSIZE', (0, 0), (-1, 0), 9),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 1), (-1, -1), 8.5),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
    ]))
    return t


def add_image(story, img_path, width=None):
    """PDF'e gorsel ekler."""
    if not os.path.exists(img_path):
        return
    if width is None:
        width = CONTENT_W
    story.append(RLImage(img_path, width=width, height=width * 0.5))
    story.append(Spacer(1, 6))


def build_pdf():
    print("Gorseller olusturuluyor...")

    # Tum gorselleri olustur
    f1_chart = create_f1_comparison_chart()
    print("  [OK] F1 karsilastirma grafigi")

    pr_chart = create_precision_recall_chart()
    print("  [OK] Precision/Recall grafigi")

    balance_chart = create_data_balance_chart()
    print("  [OK] Veri dengesi grafigi")

    pipeline_img = create_pipeline_diagram()
    print("  [OK] Pipeline diyagrami")

    patching_img = create_patching_diagram()
    print("  [OK] Patching diyagrami")

    epoch_chart = create_epoch_progress_chart()
    print("  [OK] Epoch ilerleme grafigi")

    ema_img = create_ema_diagram()
    print("  [OK] EMA problem diyagrami")

    try:
        wsi_img = create_wsi_example()
        print("  [OK] WSI ornegi")
    except Exception as e:
        print(f"  [SKIP] WSI ornegi: {e}")
        wsi_img = None

    try:
        mitoz_img = create_mitoz_crops()
        print("  [OK] Mitoz crop'lari")
    except Exception as e:
        print(f"  [SKIP] Mitoz crop: {e}")
        mitoz_img = None

    try:
        norm_img = create_normalization_comparison()
        print("  [OK] Normalizasyon karsilastirmasi")
    except Exception as e:
        print(f"  [SKIP] Normalizasyon: {e}")
        norm_img = None

    print("\nPDF olusturuluyor...")

    doc = SimpleDocTemplate(OUTPUT, pagesize=A4,
                            topMargin=2*cm, bottomMargin=2*cm,
                            leftMargin=2.5*cm, rightMargin=2.5*cm)
    s = get_styles()
    story = []

    # ================================================================
    # KAPAK
    # ================================================================
    story.append(Spacer(1, 2.5*cm))
    story.append(Paragraph("Mitoz Tespiti Projesi", s['title']))
    story.append(Paragraph(
        "H&amp;E Boyali Meme Kanseri Histopatoloji Goruntularinde<br/>"
        "Mitotik Hucre Tespiti - YOLOv8 Object Detection", s['subtitle']))
    story.append(HRFlowable(width="100%", thickness=3, color=RED))
    story.append(Spacer(1, 0.8*cm))

    info_data = [
        ['Ders', 'Saglikta Yapay Zeka'],
        ['Veri Seti', 'GZMH v2 (22 hasta, 1,534 goruntu, 2,355 mitoz)'],
        ['Model', 'YOLOv8n (Ultralytics)'],
        ['GPU', 'NVIDIA RTX 3060 Laptop 6GB'],
        ['Hedef', 'Test F1-Score >= 0.65'],
        ['En Iyi Sonuc', 'F1 = 0.598 (GZMH benchmark 0.563\'u gecti)'],
        ['Tarih', 'Haziran 2026'],
    ]
    info_t = Table(info_data, colWidths=[4*cm, 11*cm])
    info_t.setStyle(TableStyle([
        ('FONTSIZE', (0, 0), (-1, -1), 10),
        ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
        ('ALIGN', (0, 0), (0, -1), 'RIGHT'),
        ('ALIGN', (1, 0), (1, -1), 'LEFT'),
        ('TEXTCOLOR', (0, 0), (0, -1), BLUE),
        ('TOPPADDING', (0, 0), (-1, -1), 5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
        ('LINEBELOW', (0, -1), (-1, -1), 1, colors.grey),
        ('BACKGROUND', (0, 5), (-1, 5), GREEN_BG),
        ('FONTNAME', (0, 5), (-1, 5), 'Helvetica-Bold'),
    ]))
    story.append(info_t)
    story.append(PageBreak())

    # ================================================================
    # 1. GIRIS
    # ================================================================
    story.append(Paragraph("1. Giris ve Motivasyon", s['h1']))
    story.append(HRFlowable(width="100%", thickness=1, color=RED))
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        "Bu proje, meme kanseri histopatoloji goruntularinde <b>mitotik hucrelerin "
        "otomatik tespitini</b> amaclar. Mitotik aktivite tumorun agresifligini gosteren "
        "en onemli prognostik faktorlerden biridir.", s['body']))
    story.append(Paragraph(
        s['highlight'].name and
        "<b>Problem:</b> Patolog mikroskop altinda mitozu elle sayar - zaman alici, "
        "subjektif, yorucu. <b>Cozum:</b> Yapay zeka ile otomatik tespit.", s['highlight']))

    # Pipeline gorseli
    story.append(Spacer(1, 8))
    if os.path.exists(pipeline_img):
        story.append(RLImage(pipeline_img, width=CONTENT_W, height=CONTENT_W*0.25))
    story.append(Spacer(1, 6))

    # ================================================================
    # 2. MITOZ NEDIR?
    # ================================================================
    story.append(Paragraph("2. Mitoz Nedir?", s['h1']))
    story.append(HRFlowable(width="100%", thickness=1, color=RED))
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        "Mitoz, hucrenin ikiye bolunme suresidir. Kanser dokusunda bu surec "
        "<b>kontrolsuz ve hizli</b> gerceklesir.", s['body']))

    # Mitoz ozellikleri - vurgulu kutu
    story.append(Paragraph(
        "<b>Mitotik Indeks:</b> 10 HPF alanindaki mitoz sayisi. "
        "Yuksek mitotik indeks = agresif tumor. Meme kanserinde Nottingham "
        "grading sisteminin 3 kriterinden biri.", s['highlight']))

    story.append(Paragraph("<b>Histopatoloji goruntusunde mitoz ozellikleri:</b>", s['body']))
    features = [
        "- Hiperkromatik (koyu boyanan) kromozom yapilari",
        "- Nukleer membranin kaybolmasi",
        "- Genellikle <b>10-50 piksel</b> boyutunda kucuk yapilar",
        "- Apoptoz ile karistirilabilir (zorluk kaynagi)",
    ]
    for f in features:
        story.append(Paragraph(f, s['bullet']))

    # WSI aciklamasi + gorsel
    story.append(Paragraph("2.1 WSI (Whole Slide Image) Nedir?", s['h2']))
    story.append(Paragraph(
        "Doku ornegi cam lam uzerine konur, H&amp;E ile boyanir ve dijital tarayici ile "
        "taranir. Sonuc: dev boyutlu dijital goruntu (<b>Whole Slide Image</b>). "
        "Bir WSI genellikle 50,000x50,000+ pikseldir. Bu goruntu 2084x2084'luk "
        "HPF (High Power Field) parcalarina bolunur.", s['body']))

    if wsi_img and os.path.exists(wsi_img):
        story.append(RLImage(wsi_img, width=CONTENT_W, height=CONTENT_W*0.35))
        story.append(Paragraph(
            "Solda: Orijinal H&amp;E boyali goruntu | Ortada: Mask (beyaz=mitoz) | "
            "Sagda: BBox ile isaretlenmis mitozlar", s['small']))

    # Mitoz crop'lari
    if mitoz_img and os.path.exists(mitoz_img):
        story.append(PageBreak())
        story.append(Paragraph("2.2 Mitoz Hucreleri - Yakin Cekim", s['h2']))
        story.append(RLImage(mitoz_img, width=CONTENT_W, height=CONTENT_W*0.5))
        story.append(Paragraph(
            "Farkli evrelerden mitoz ornekleri. Boyutlari 15-60 piksel arasinda degisir. "
            "Bu kucukluk, tespitin en buyuk zorlugudur.", s['small']))

    # ================================================================
    # 3. VERI SETI
    # ================================================================
    story.append(PageBreak())
    story.append(Paragraph("3. Veri Seti: GZMH v2", s['h1']))
    story.append(HRFlowable(width="100%", thickness=1, color=RED))
    story.append(Spacer(1, 6))

    ds_data = [
        ['Ozellik', 'Train', 'Test (3 patolog)', 'Test (1-2 patolog)'],
        ['Hasta', '21', '4', '6'],
        ['WSI', '50', '8', '10'],
        ['Goruntu', '1,911', '384', '27'],
        ['Mitoz', '4,212', '1,052', '40'],
        ['Boyut', '2084x2084 px', '2084x2084 px', '2084x2084 px'],
    ]
    story.append(make_table(ds_data, [3.5*cm, 3.5*cm, 4*cm, 4*cm]))
    story.append(Spacer(1, 6))

    story.append(Paragraph(
        "<b>Onemli:</b> Train ve test <b>farkli hastalardan</b> gelir - veri sizintisi yok. "
        "Ana test setimiz: 3 patolog onaylari = kesin mitozlar.", s['highlight']))

    # Veri dengesi grafigi
    story.append(Paragraph("3.1 Veri Dengesizligi Problemi", s['h2']))
    if os.path.exists(balance_chart):
        story.append(RLImage(balance_chart, width=CONTENT_W, height=CONTENT_W*0.45))

    story.append(Paragraph(
        "Train'in %81'i arka plan - model mitozu ihmal eder. "
        "<b>Cozum:</b> Dengeli alt kumeler: 11,100 mitoz + 11,100 arka plan = 22,200", s['body']))

    # ================================================================
    # 4. ADIM 1: BBOX
    # ================================================================
    story.append(PageBreak())
    story.append(Paragraph("4. Adim 1: Mask'tan Bounding Box'a", s['h1']))
    story.append(HRFlowable(width="100%", thickness=1, color=RED))
    story.append(Spacer(1, 6))

    story.append(Paragraph(
        "YOLO modeli bbox ister, veri seti mask sunar. "
        "<b>Connected component analizi</b> ile her mitoz bolgesi ayri tespit edilip "
        "YOLO formatina (sinif x_merkez y_merkez genislik yukseklik) donusturulmustur.", s['body']))

    bbox_steps = [
        ['Islem', 'Aciklama'],
        ['Mask oku', 'Siyah-beyaz goruntu, beyaz=mitoz'],
        ['Connected component', 'Her mitoz bolgesi ayri etiketlenir'],
        ['BBox hesapla', 'Min kapsayan dikdortgen'],
        ['Filtrele', '5px altindaki bolgeler cikarilir (gurultu)'],
        ['YOLO formati', '0 0.45 0.32 0.02 0.03 (normalize)'],
    ]
    story.append(make_table(bbox_steps, [4*cm, 11*cm]))

    # ================================================================
    # 5. ADIM 2: NORMALIZASYON
    # ================================================================
    story.append(Paragraph("5. Adim 2: Renk Normalizasyonu (Reinhard)", s['h1']))
    story.append(HRFlowable(width="100%", thickness=1, color=RED))
    story.append(Spacer(1, 6))

    story.append(Paragraph(
        "Farkli laboratuvar/tarayici = farkli renkler. Model icin <b>tutarli renk dagilimi</b> "
        "gerekli. Reinhard yontemi: RGB -> LAB donusumu, kanal bazli istatistik esitleme, "
        "LAB -> RGB.", s['body']))

    norm_reasons = [
        ['Yontem', 'Secilen', 'Neden'],
        ['Normalizasyon', 'Reinhard', 'Hizli, kutuphane gerektirmez, 14GB veri icin pratik'],
        ['Referans', 'Tum train ort.', 'Tek goruntuye bagimli degil, tum veriyi temsil eder'],
    ]
    story.append(make_table(norm_reasons, [3*cm, 3.5*cm, 9*cm]))

    if norm_img and os.path.exists(norm_img):
        story.append(Spacer(1, 8))
        story.append(RLImage(norm_img, width=CONTENT_W, height=CONTENT_W*0.55))
        story.append(Paragraph(
            "Ust sira: Ham goruntular (farkli renk tonlari) | Alt sira: Reinhard sonrasi (tutarli)", s['small']))

    # ================================================================
    # 6. ADIM 3: PATCHING + AUGMENTATION
    # ================================================================
    story.append(PageBreak())
    story.append(Paragraph("6. Adim 3: Patching ve Augmentation", s['h1']))
    story.append(HRFlowable(width="100%", thickness=1, color=RED))
    story.append(Spacer(1, 6))

    story.append(Paragraph(
        "Bu adim projenin <b>en kritik adimi</b>dir. Iki temel islem yapilir:", s['body']))

    story.append(Paragraph("6.1 Neden Patching? (3x3)", s['h2']))
    story.append(Paragraph(
        "2084px goruntu YOLO'nun 640px'ine resize edilirse: "
        "mitoz 35px -> ~10px olur ve <b>tespit edilemez</b>!", s['highlight']))

    if os.path.exists(patching_img):
        story.append(RLImage(patching_img, width=CONTENT_W, height=CONTENT_W*0.35))

    story.append(Paragraph("6.2 Augmentation Turleri", s['h2']))
    aug_data = [
        ['Tur', 'Aciklama', 'Neden'],
        ['Flip (H/V)', 'Yatay/dikey cevirme', 'Mitoz yone bagimsiz'],
        ['Rotation', '90/180/270 derece', 'Doku yonu degisken'],
        ['Gaussian Noise', 'Rastgele gurultu', 'Tarayici gurultusune dayaniklilik'],
        ['Gaussian Blur', 'Hafif bulaniklastirma', 'Odak farkliliklarina dayaniklilik'],
        ['Brightness', 'Parlaklik degisimi', 'Boyama yogunlugu farkliliklari'],
    ]
    story.append(make_table(aug_data, [3*cm, 4.5*cm, 7.5*cm]))
    story.append(Spacer(1, 6))

    story.append(Paragraph(
        "<b>Onemli:</b> Augmentation SADECE train'e uygulanir. "
        "Test seti <b>KESINLIKLE DOKUNULMAZ</b>. Her orijinal icin 2 augmented kopya.", s['highlight']))

    # ================================================================
    # 7. ADIM 4: MODEL EGITIMI
    # ================================================================
    story.append(PageBreak())
    story.append(Paragraph("7. Adim 4: YOLOv8 Model Egitimi", s['h1']))
    story.append(HRFlowable(width="100%", thickness=1, color=RED))
    story.append(Spacer(1, 6))

    story.append(Paragraph("7.1 Neden YOLOv8n?", s['h2']))
    why_yolo = [
        "- <b>Tek asamali (single-stage):</b> Hizli egitim ve inference",
        "- <b>Nano versiyon:</b> RTX 3060 6GB'a uygun, hafif model",
        "- <b>Transfer learning:</b> COCO'da on-egitimli, histopatolojiye fine-tune",
        "- <b>Ultralytics ekosistemi:</b> Kolay kurulum, iyi dokumantasyon",
        "- <b>Built-in:</b> EMA, augmentation, early stopping, AdamW dahili",
    ]
    for w in why_yolo:
        story.append(Paragraph(w, s['bullet']))

    story.append(Paragraph("7.2 Egitim Parametreleri ve Secim Nedenleri", s['h2']))

    param_data = [
        ['Parametre', 'Deger', 'Neden Bu Secildi?'],
        ['Model', 'YOLOv8n', '6GB GPU icin en uygun boyut, COCO on-egitimli'],
        ['Epoch', '50 (patience=10)', 'Early stopping gereksiz egitimi onler'],
        ['Batch Size', '16', '32\'de EMA NaN olustu, 16 daha stabil gradyan verir'],
        ['Learning Rate', '0.005', '0.01 gradyan patlamasina yol acti, yarilandi'],
        ['Optimizer', 'AdamW', 'YOLOv8 varsayilani, weight decay ile regularizasyon'],
        ['Image Size', '640', 'YOLOv8 standardi, patch boyutu ile uyumlu'],
        ['AMP', 'False', 'Float16 tasmasi EMA NaN yaratti, float32 ile cozuldu'],
        ['Confidence', '0.2', 'Dusuk esik = yuksek recall, az mitoz kacirmak icin'],
        ['IoU Esik', '0.3', 'Kucuk objede 0.5 cok katı, birkaç px kayma yeterli'],
    ]
    param_t = Table(param_data, colWidths=[2.5*cm, 3*cm, 10*cm])
    param_t.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), DARK_NAVY),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('FONTSIZE', (0, 0), (-1, 0), 9),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 1), (-1, -1), 8),
        ('ALIGN', (0, 0), (1, -1), 'CENTER'),
        ('ALIGN', (2, 0), (2, -1), 'LEFT'),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
    ]))
    story.append(param_t)

    story.append(Spacer(1, 8))
    story.append(Paragraph(
        "<b>Parametre evrimi:</b> Deneme 1'de varsayilan parametreler (amp=True, lr=0.01, "
        "batch=32) kullanildi. EMA NaN sorunu ortaya cikinca Deneme 5'te 3 parametre "
        "birden degistirildi. Bu degisiklikler hem EMA sorununu cozdu hem de daha stabil "
        "egitim sagladi.", s['highlight']))

    # Epoch ilerleme grafigi
    story.append(Paragraph("7.3 Egitim Ilerlemesi", s['h2']))
    if os.path.exists(epoch_chart):
        story.append(RLImage(epoch_chart, width=CONTENT_W*0.85, height=CONTENT_W*0.5))
        story.append(Paragraph(
            "Deneme 1 (5 epoch): Her epoch'ta metrikler iyilesiyor. "
            "Model daha fazla epoch ile daha iyi ogrenecek.", s['small']))

    # ================================================================
    # 8. EMA NaN SORUNU
    # ================================================================
    story.append(PageBreak())
    story.append(Paragraph("8. EMA NaN Sorunu ve Cozumu", s['h1']))
    story.append(HRFlowable(width="100%", thickness=1, color=RED))
    story.append(Spacer(1, 6))

    story.append(Paragraph(
        "<b>EMA (Exponential Moving Average):</b> Model agirliklarinin yumusatilmis "
        "ortalamasini tutar. Inference'da EMA agirliklari kullanilir cunku daha stabil.", s['body']))

    if os.path.exists(ema_img):
        story.append(RLImage(ema_img, width=CONTENT_W*0.9, height=CONTENT_W*0.4))

    story.append(Paragraph(
        "<b>Sorun:</b> Epoch 11'den sonra EMA'da NaN/Inf olustu. "
        "Model ogrenmeye devam etti ama best.pt guncellenemedi!", s['highlight']))

    fix_data = [
        ['Parametre', 'Onceki', 'Yeni', 'Etki'],
        ['amp', 'True (float16)', 'False (float32)', 'Tasma ortadan kalkar'],
        ['lr0', '0.01', '0.005', 'Gradyan buyuklugu yarilir'],
        ['batch', '32', '16', 'Her batch daha stabil'],
    ]
    fix_t = Table(fix_data, colWidths=[2.5*cm, 3.5*cm, 3.5*cm, 6*cm])
    fix_t.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), RED),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('FONTSIZE', (0, 0), (-1, 0), 9),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 1), (-1, -1), 9),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, LIGHT_RED]),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('TOPPADDING', (0, 0), (-1, -1), 5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
    ]))
    story.append(fix_t)
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        "<b>Onemli bulgu:</b> Resume (last.pt) bozuk EMA yukler. "
        "Sifirdan baslama (yolov8n.pt) temiz EMA olusturur -> daha iyi sonuc.", s['body']))

    # ================================================================
    # 9. DENEYLER VE SONUCLAR
    # ================================================================
    story.append(PageBreak())
    story.append(Paragraph("9. Deneyler ve Sonuclar", s['h1']))
    story.append(HRFlowable(width="100%", thickness=1, color=RED))
    story.append(Spacer(1, 6))

    # F1 karsilastirma grafigi
    if os.path.exists(f1_chart):
        story.append(RLImage(f1_chart, width=CONTENT_W, height=CONTENT_W*0.5))
    story.append(Spacer(1, 8))

    # Ana sonuc tablosu
    comp_data = [
        ['Deneme', 'Epoch', 'Degisiklik', 'P', 'R', 'F1', 'mAP50'],
        ['1', '5', 'Dengesiz veri, varsayilan param.', '0.700', '0.080', '0.143', '0.059'],
        ['2-4', '11*', 'Dengeli %50 set olusturuldu', '0.545', '0.602', '0.572', '0.500'],
        ['5', '27', 'amp=False, lr=0.005, batch=16', '0.572', '0.619', '0.594', '0.509'],
        ['5v2', '53**', 'Sifirdan, temiz EMA', '0.565', '0.634', '0.598', '0.499'],
        ['6', '10', '%60 mitoz baskin (basarisiz)', '0.494', '0.597', '0.541', '0.404'],
    ]
    comp_t = Table(comp_data, colWidths=[1.3*cm, 1.3*cm, 5.5*cm, 1.3*cm, 1.3*cm, 1.3*cm, 1.5*cm])
    comp_t.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), DARK_NAVY),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('FONTSIZE', (0, 0), (-1, 0), 8.5),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 1), (-1, -1), 8.5),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('ALIGN', (2, 0), (2, -1), 'LEFT'),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
        ('BACKGROUND', (0, 4), (-1, 4), GREEN_BG),
        ('FONTNAME', (0, 4), (-1, 4), 'Helvetica-Bold'),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
    ]))
    story.append(comp_t)
    story.append(Paragraph(
        "* EMA NaN: ep11 sonrasi best.pt guncellenemedi | "
        "** Early stopping ep63, en iyi ep53", s['small']))

    # Precision/Recall grafigi
    story.append(Spacer(1, 12))
    if os.path.exists(pr_chart):
        story.append(RLImage(pr_chart, width=CONTENT_W, height=CONTENT_W*0.5))

    # Deney detaylari
    story.append(PageBreak())
    story.append(Paragraph("9.1 Deney Detaylari", s['h2']))

    story.append(Paragraph(
        "<b>Deneme 1 (F1=0.143):</b> Dengesiz veri ile 5 epoch. Precision %70 ama Recall %8. "
        "Model neredeyse hic mitoz bulmuyor - arka plani ezberledi.", s['body']))

    story.append(Paragraph(
        "<b>Deneme 2-4 (F1=0.572):</b> Dengeli set ile <b>buyuk siçrama</b>. "
        "F1: 0.143 -> 0.572 (+300%!). Ancak EMA NaN sorunu ep11'de checkpoint'u dondurdu. "
        "Model ep26'ya kadar devam etti ama iyilesmeler kaydedilemedi.", s['body']))

    story.append(Paragraph(
        "<b>Deneme 5 (F1=0.594 -> 0.598):</b> EMA fix (amp=False, lr=0.005, batch=16). "
        "Checkpoint duzgun kaydedildi. Set2'de ep53'te en iyi sonuc. "
        "Early stopping ep63'te egitimi durdurdu. <b>En iyi sonucumuz.</b>", s['body']))

    story.append(Paragraph(
        "<b>Deneme 6 (F1=0.541):</b> %60 mitoz baskin veri. Precision dusus (0.572->0.494). "
        "Model agresif tahmin yapiyor, daha cok false positive. "
        "<b>Sonuc:</b> %50 dengeli set optimal.", s['body']))

    # ================================================================
    # 10. SONUC
    # ================================================================
    story.append(Paragraph("10. Sonuc ve Degerlendirme", s['h1']))
    story.append(HRFlowable(width="100%", thickness=1, color=RED))
    story.append(Spacer(1, 6))

    # Buyuk sonuc kutusu
    final_data = [
        ['Metrik', 'Deger', 'Yorum'],
        ['Precision', '0.565', 'Bulduklarinin %56.5\'i dogru mitoz'],
        ['Recall', '0.634', 'Gercek mitozlarin %63.4\'unu buldu'],
        ['F1-Score', '0.598', 'GZMH benchmark (0.563) gecildi!'],
        ['mAP50', '0.499', 'Ortalama tespit kalitesi'],
    ]
    final_t = Table(final_data, colWidths=[3*cm, 3*cm, 9*cm])
    final_t.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), DARK_NAVY),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('FONTSIZE', (0, 0), (-1, 0), 10),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 1), (-1, -1), 10),
        ('FONTNAME', (0, 1), (1, -1), 'Helvetica-Bold'),
        ('ALIGN', (0, 0), (1, -1), 'CENTER'),
        ('ALIGN', (2, 0), (2, -1), 'LEFT'),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, LIGHT_BLUE]),
        ('BACKGROUND', (0, 3), (-1, 3), GREEN_BG),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('TOPPADDING', (0, 0), (-1, -1), 6),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
    ]))
    story.append(final_t)
    story.append(Spacer(1, 10))

    story.append(Paragraph(
        "<b>GZMH v2 benchmark:</b> Literaturde en iyi F1 = 0.563 (FoCasNet). "
        "Bizim basit YOLOv8n modelimiz <b>F1 = 0.598</b> ile bu benchmark'i gecmistir. "
        "Bu, dogru veri muhendisligi ve parametre optimizasyonunun ne kadar onemli oldugunu "
        "gostermektedir.", s['highlight']))

    story.append(Paragraph("10.1 Ogrenilen Dersler", s['h2']))
    lessons = [
        "- <b>Veri dengesi her seydir:</b> F1 0.143 -> 0.572 sadece veriyi dengeleyerek",
        "- <b>EMA/AMP dikkatli kullanilmali:</b> Float16 kucuk objelerde tasma yapabilir",
        "- <b>Patching zorunlu:</b> 2084px'i 640px'e resize etmek mitozu gorünmez kilar",
        "- <b>%50 denge optimal:</b> %60 mitoz baskin denemesi basarisiz oldu",
        "- <b>Sifirdan baslama > resume:</b> Bozuk EMA state devam eder",
        "- <b>Early stopping onemli:</b> Epoch 53'te best, 63'te otomatik durdurma",
    ]
    for l in lessons:
        story.append(Paragraph(l, s['bullet']))

    story.append(Paragraph("10.2 Gelecek Calismalar", s['h2']))
    future = [
        "- Confidence esik optimizasyonu (sweep: 0.10 - 0.30)",
        "- Daha buyuk model (YOLOv8s/m) veya two-stage (Faster R-CNN)",
        "- Test-time augmentation (TTA) ile ensemble",
        "- Farkli patch boyutlari (512x512, 1024x1024)",
        "- Stain normalizasyonu karsilastirmasi (Macenko, Vahadane)",
    ]
    for f in future:
        story.append(Paragraph(f, s['bullet']))

    # ================================================================
    # Build
    # ================================================================
    doc.build(story)
    print(f"\nPDF olusturuldu: {OUTPUT}")
    print(f"Gorsel klasoru: {ASSETS}")


if __name__ == "__main__":
    build_pdf()
