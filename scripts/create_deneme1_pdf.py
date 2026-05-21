"""Deneme1.pdf olusturur - egitim sonuclarinin ozeti."""
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable,
    Preformatted
)

OUTPUT = "C:/Users/osman/Desktop/saglıktaYapayZeka/Deneme1.pdf"


def build_pdf():
    doc = SimpleDocTemplate(OUTPUT, pagesize=A4,
                            topMargin=2*cm, bottomMargin=2*cm,
                            leftMargin=2.5*cm, rightMargin=2.5*cm)

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle('CustomTitle', parent=styles['Title'], fontSize=22, spaceAfter=20)
    h1 = ParagraphStyle('H1', parent=styles['Heading1'], fontSize=16, spaceBefore=20, spaceAfter=10,
                         textColor=colors.HexColor('#1a1a2e'))
    body = ParagraphStyle('Body', parent=styles['Normal'], fontSize=10, leading=14, spaceAfter=6)
    small = ParagraphStyle('Small', parent=styles['Normal'], fontSize=9, leading=12,
                            textColor=colors.HexColor('#444444'))
    code_style = ParagraphStyle('Code', fontName='Courier', fontSize=8, leading=11,
                                 spaceBefore=4, spaceAfter=4)
    bullet_style = ParagraphStyle('Bullet', parent=body, leftIndent=20, bulletIndent=8,
                                    spaceBefore=4, spaceAfter=4, bulletFontName='Symbol')

    story = []

    # ===================== BASLIK =====================
    story.append(Paragraph("Deneme 1 - Mitoz Tespiti", title_style))
    story.append(Paragraph("GZMH v2 Veri Seti | YOLOv8n | 5 Epoch", body))
    story.append(Spacer(1, 10))
    story.append(HRFlowable(width="100%", thickness=2, color=colors.HexColor('#1a1a2e')))
    story.append(Spacer(1, 16))

    # ===================== 1. TEST SONUCLARI =====================
    story.append(Paragraph("1. Test Seti Sonuclari", h1))

    metric_data = [
        ['Metrik', 'Deger'],
        ['Precision', '0.700'],
        ['Recall', '0.080'],
        ['F1-Score', '0.143'],
        ['mAP50', '0.059'],
        ['mAP50-95', '0.033'],
    ]
    metric_table = Table(metric_data, colWidths=[5*cm, 5*cm])
    metric_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#e94560')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('FONTSIZE', (0, 0), (-1, 0), 11),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 1), (-1, -1), 11),
        ('FONTNAME', (0, 1), (-1, -1), 'Helvetica-Bold'),
        ('ALIGN', (1, 0), (1, -1), 'CENTER'),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#fff0f0')]),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('TOPPADDING', (0, 0), (-1, -1), 6),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
    ]))
    story.append(metric_table)

    story.append(Spacer(1, 10))
    story.append(Paragraph(
        "<b>Sonuc:</b> Precision 0.700 (bulduklarinin %70'i dogru) ama F1 0.143 "
        "(cunku Recall cok dusuk, mitozlarin sadece %8'ini buluyor).", body))

    # ===================== 2. EGITIM DETAYLARI =====================
    story.append(Spacer(1, 16))
    story.append(Paragraph("2. Egitim Detaylari - 5 Epoch (2 saat)", h1))

    story.append(Paragraph(
        "GPU: NVIDIA RTX 3060 Laptop (6GB) | Batch: 32 | ImgSize: 640 | Optimizer: AdamW<br/>"
        "Veri: 58,500 train patch | 2,574 val patch | 3,456 test patch<br/>"
        "Toplam sure: 2.07 saat", body))
    story.append(Spacer(1, 8))

    epoch_data = [
        ['Epoch', 'Precision', 'Recall', 'mAP50', 'mAP50-95', 'Tahmini F1'],
        ['1', '0.268', '0.123', '0.051', '0.029', '0.169'],
        ['2', '0.440', '0.353', '0.305', '0.169', '0.391'],
        ['3', '0.490', '0.526', '0.471', '0.262', '0.507'],
        ['4', '0.505', '0.598', '0.523', '0.311', '0.548'],
        ['5', '0.528', '0.598', '0.549', '0.332', '0.561'],
    ]
    epoch_table = Table(epoch_data, colWidths=[1.8*cm, 2.5*cm, 2.5*cm, 2.5*cm, 2.5*cm, 2.8*cm])
    epoch_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#0f3460')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('FONTSIZE', (0, 0), (-1, 0), 9),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 1), (-1, -1), 9),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#e8f4f8')]),
        ('BACKGROUND', (0, -1), (-1, -1), colors.HexColor('#d4edda')),
        ('FONTNAME', (0, -1), (-1, -1), 'Helvetica-Bold'),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('TOPPADDING', (0, 0), (-1, -1), 5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
    ]))
    story.append(epoch_table)

    story.append(Spacer(1, 10))
    story.append(Paragraph(
        "<b>Not:</b> Model her epoch'ta iyilesiyor. Epoch 5'te val mAP50 hala yukseliyor, "
        "daha fazla epoch daha iyi sonuc verecektir. Hedef: F1 >= 0.65", body))

    # ===================== 3. SECILEN PARAMETRELER =====================
    story.append(Spacer(1, 10))
    story.append(Paragraph("3. Secilen Parametreler", h1))

    param_data = [
        ['Adim', 'Parametre', 'Secilen', 'Neden'],
        ['step1', 'Bbox formati', 'YOLO (.txt)', 'YOLOv8 ile uyumlu'],
        ['step1', 'Min bbox filtresi', '5 piksel', 'Kucuk mitozlari kaybetmemek icin'],
        ['step2', 'Normalizasyon', 'Reinhard', 'Hizli, kutuphane gerektirmez'],
        ['step2', 'Referans goruntu', 'Tum train ortalamasi', 'Tum veriyi temsil eder'],
        ['step3', 'Augmentation', 'Flip+Rotate+Noise+Blur', 'Literaturde yaygin kombinasyon'],
        ['step3', 'Augmentation kopya', '2', 'Hiz/kalite dengesi'],
        ['step3', 'Val orani', '%15', 'Yeterli validasyon'],
        ['step3', 'Patch/Slicing', '3x3 (695x695, overlap)', 'Mitoz ort. 35px, resize kaybi onlenir'],
        ['step4', 'Model', 'YOLOv8n', 'Guncel, kolay kurulum'],
        ['step4', 'Epoch', '50 (5 yapildi)', 'Early stopping ile kontrol'],
        ['step4', 'Image size', '640', 'YOLOv8 varsayilan'],
        ['step4', 'Batch size', '32', 'RTX 3060 6GB uyumlu'],
        ['step4', 'Optimizer', 'AdamW', 'YOLOv8 varsayilani'],
        ['step5', 'IoU esik', '0.3', 'Kucuk objeler icin uygun'],
        ['step5', 'Confidence esik', '0.25', 'Recall yuksek tutmak icin'],
    ]
    param_table = Table(param_data, colWidths=[1.5*cm, 3.5*cm, 4.5*cm, 5.5*cm])
    param_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#16213e')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('FONTSIZE', (0, 0), (-1, 0), 9),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 1), (-1, -1), 8),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f5f5f5')]),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('TOPPADDING', (0, 0), (-1, -1), 3),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
    ]))
    story.append(param_table)

    # ===================== 4. IS AKISI =====================
    story.append(Spacer(1, 10))
    story.append(Paragraph("4. Is Akisi (Pipeline)", h1))

    flow_data = [
        ['Adim', 'Script', 'Girdi', 'Cikti'],
        ['1', 'step1_mask_to_bbox.py', 'step0_raw/', 'step1_after_bbox/'],
        ['2', 'step2_color_normalization.py', 'step1_after_bbox/', 'step2_after_normalization/'],
        ['3', 'step3_augmentation.py', 'step2_after_normalization/', 'step3_after_augmentation/'],
        ['4', 'step4_train.py', 'step3_after_augmentation/', 'models/'],
        ['5', 'step5_evaluate.py', 'step3_after_augmentation/test/ + models/', 'results/'],
    ]
    flow_table = Table(flow_data, colWidths=[1.5*cm, 5.5*cm, 5*cm, 5*cm])
    flow_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1a1a2e')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('FONTSIZE', (0, 0), (-1, 0), 10),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 1), (-1, -1), 8),
        ('FONTNAME', (0, 1), (-1, -1), 'Courier'),
        ('ALIGN', (0, 0), (0, -1), 'CENTER'),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f0f0f0')]),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
    ]))
    story.append(flow_table)
    story.append(Spacer(1, 8))
    story.append(Paragraph(
        "Her adimin ciktisi ayri klasorde tutulur. Ham veri asla degistirilmez.", small))

    # ===================== 5. DOSYA YAPISI =====================
    story.append(Spacer(1, 10))
    story.append(Paragraph("5. Dosya Yapisi", h1))

    tree_text = (
        "sagliktaYapayZeka/\n"
        "|\n"
        "|-- data/\n"
        "|   |-- step0_raw/\n"
        "|   |   |-- train/\n"
        "|   |   |-- test/\n"
        "|   |-- step1_after_bbox/\n"
        "|   |   |-- train/ (images/ + labels/)\n"
        "|   |   |-- test/  (images/ + labels/)\n"
        "|   |-- step2_after_normalization/\n"
        "|   |   |-- train/ (images/ + labels/)\n"
        "|   |   |-- test/  (images/ + labels/)\n"
        "|   |-- step3_after_augmentation/\n"
        "|       |-- train/ (images/ + labels/)\n"
        "|       |-- val/   (images/ + labels/)\n"
        "|       |-- test/  (images/ + labels/)\n"
        "|\n"
        "|-- scripts/\n"
        "|   |-- step1_mask_to_bbox.py\n"
        "|   |-- step2_color_normalization.py\n"
        "|   |-- step3_augmentation.py\n"
        "|   |-- step4_train.py\n"
        "|   |-- step5_evaluate.py\n"
        "|   |-- utils.py\n"
        "|\n"
        "|-- models/\n"
        "|   |-- yolov8_mitosis-6/weights/best.pt\n"
        "|\n"
        "|-- results/\n"
        "|   |-- metrics.json\n"
        "|\n"
        "|-- Deneme1.pdf\n"
        "|-- RaporNotlari.txt\n"
    )
    story.append(Preformatted(tree_text, code_style))

    # ===================== 6. AI ONERISI =====================
    story.append(Spacer(1, 16))
    story.append(Paragraph("6. AI Onerisi", h1))

    story.append(Paragraph(
        "<b>Sorun:</b> Precision yuksek ama Recall cok dusuk - model cok az mitoz buluyor.", body))
    story.append(Spacer(1, 6))

    story.append(Paragraph("<b>Muhtemel sebepler:</b>", body))
    story.append(Spacer(1, 4))

    # Use simple dash bullet to avoid encoding issues
    b = ParagraphStyle('BulletDash', parent=body, leftIndent=20, spaceBefore=3, spaceAfter=3)
    story.append(Paragraph(
        "- Sadece 5 epoch - model henuz yeterince ogrenemedi. "
        "Her epoch'ta metrikler iyilesiyor, daha fazla epoch ile Recall artacaktir.", b))
    story.append(Paragraph(
        "- Train patch'leri augmented, test patch'leri degil - dagilim farki var. "
        "Ancak bu beklenen bir durum, gercek dunyada da yeni veri ham gelecek.", b))
    story.append(Paragraph(
        "- Confidence esigi (0.25) yuksek olabilir - dusursek model daha fazla mitoz bulur "
        "(Recall artar) ama yanlis pozitifler de artabilir (Precision duser).", b))

    story.append(Spacer(1, 10))
    story.append(Paragraph(
        "<b>Oneri:</b> Oncelikle epoch sayisini artirmak (20-50 arasi). "
        "Ek olarak confidence esigini 0.1'e dusurerek Recall'u test etmek. "
        "Bu iki degisiklik F1'i onemli olcude artirabilir.", body))

    # Build
    doc.build(story)
    print(f"PDF olusturuldu: {OUTPUT}")


if __name__ == "__main__":
    build_pdf()
