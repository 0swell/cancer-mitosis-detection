"""
Proje Raporu PDF - Mitoz Tespiti Projesi
Bastan sona tum pipeline, kararlar, deneyler ve sonuclar.
"""
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable,
    PageBreak, Preformatted, KeepTogether
)

OUTPUT = "C:/Users/osman/Desktop/saglıktaYapayZeka/ProjeRaporu.pdf"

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


def get_styles():
    styles = getSampleStyleSheet()

    title_style = ParagraphStyle('CustomTitle', parent=styles['Title'],
                                  fontSize=24, spaceAfter=6, textColor=DARK_NAVY)
    subtitle = ParagraphStyle('Subtitle', parent=styles['Normal'],
                               fontSize=12, spaceAfter=20, textColor=GREY)
    h1 = ParagraphStyle('H1', parent=styles['Heading1'], fontSize=16,
                         spaceBefore=20, spaceAfter=10, textColor=DARK_NAVY)
    h2 = ParagraphStyle('H2', parent=styles['Heading2'], fontSize=13,
                         spaceBefore=14, spaceAfter=8, textColor=BLUE)
    body = ParagraphStyle('Body', parent=styles['Normal'], fontSize=10,
                           leading=14, spaceAfter=6)
    body_bold = ParagraphStyle('BodyBold', parent=body, fontName='Helvetica-Bold')
    small = ParagraphStyle('Small', parent=styles['Normal'], fontSize=9,
                            leading=12, textColor=GREY)
    bullet = ParagraphStyle('Bullet', parent=body, leftIndent=20,
                             spaceBefore=2, spaceAfter=2)
    code_style = ParagraphStyle('Code', fontName='Courier', fontSize=8,
                                 leading=11, spaceBefore=4, spaceAfter=4)

    return {
        'title': title_style, 'subtitle': subtitle,
        'h1': h1, 'h2': h2, 'body': body, 'body_bold': body_bold,
        'small': small, 'bullet': bullet, 'code': code_style
    }


def make_table(data, col_widths, header_color=NAVY):
    """Standart tablo stili olusturur."""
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


def build_pdf():
    doc = SimpleDocTemplate(OUTPUT, pagesize=A4,
                            topMargin=2*cm, bottomMargin=2*cm,
                            leftMargin=2.5*cm, rightMargin=2.5*cm)

    s = get_styles()
    story = []

    # ================================================================
    # KAPAK
    # ================================================================
    story.append(Spacer(1, 3*cm))
    story.append(Paragraph("Mitoz Tespiti Projesi", s['title']))
    story.append(Paragraph(
        "H&amp;E Boyali Meme Kanseri Histopatoloji Goruntularinde<br/>"
        "Mitotik Hucre Tespiti - Object Detection Yaklasimi", s['subtitle']))
    story.append(HRFlowable(width="100%", thickness=2, color=DARK_NAVY))
    story.append(Spacer(1, 1*cm))

    info_data = [
        ['Ders', 'Saglikta Yapay Zeka'],
        ['Veri Seti', 'GZMH v2 (14.63 GB)'],
        ['Model', 'YOLOv8n (Ultralytics)'],
        ['GPU', 'NVIDIA RTX 3060 Laptop 6GB'],
        ['Hedef', 'Test F1-Score >= 0.65'],
        ['En Iyi Sonuc', 'F1 = 0.598'],
        ['Tarih', 'Haziran 2026'],
    ]
    info_t = Table(info_data, colWidths=[5*cm, 10*cm])
    info_t.setStyle(TableStyle([
        ('FONTSIZE', (0, 0), (-1, -1), 10),
        ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
        ('ALIGN', (0, 0), (0, -1), 'RIGHT'),
        ('ALIGN', (1, 0), (1, -1), 'LEFT'),
        ('TEXTCOLOR', (0, 0), (0, -1), BLUE),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
        ('LINEBELOW', (0, -1), (-1, -1), 1, colors.grey),
    ]))
    story.append(info_t)
    story.append(PageBreak())

    # ================================================================
    # ICINDEKILER
    # ================================================================
    story.append(Paragraph("Icindekiler", s['h1']))
    toc_items = [
        "1. Giris ve Motivasyon",
        "2. Mitoz Nedir?",
        "3. Veri Seti: GZMH v2",
        "4. Pipeline Tasarimi",
        "5. Adim 1: Mask'tan Bounding Box'a Donusum",
        "6. Adim 2: Renk Normalizasyonu (Reinhard)",
        "7. Adim 3: Augmentation ve Patching",
        "8. Adim 4: YOLOv8 ile Model Egitimi",
        "9. Adim 5: Test Seti Degerlendirmesi",
        "10. Deneyler ve Sonuclar",
        "11. EMA NaN Sorunu ve Cozumu",
        "12. Sonuc ve Degerlendirme",
    ]
    for item in toc_items:
        story.append(Paragraph(item, s['body']))
    story.append(PageBreak())

    # ================================================================
    # 1. GIRIS
    # ================================================================
    story.append(Paragraph("1. Giris ve Motivasyon", s['h1']))
    story.append(Paragraph(
        "Bu proje, H&amp;E (Hematoksilen ve Eozin) boyali meme kanseri histopatoloji "
        "goruntularinde mitotik hucrelerin otomatik tespitini amaclamaktadir. "
        "Mitotik aktivite, tumorun agresifligini gosteren en onemli prognostik "
        "faktorlerden biridir. Geleneksel yontemde patolog, mikroskop altinda "
        "belirli bir alandaki mitoz sayisini elle sayar. Bu islem zaman alici, "
        "subjektif ve yorucu bir surectir.", s['body']))
    story.append(Paragraph(
        "Yapay zeka tabanli otomatik tespit, bu sureci hizlandirabilir, "
        "tekrarlanabilirligini artirabilir ve patologa yardimci bir arac olarak "
        "kullanilabilir. Bu projede, GZMH v2 veri seti uzerinde YOLOv8n "
        "object detection modeli egitilerek mitoz tespiti yapilmistir.", s['body']))
    story.append(Paragraph(
        "Proje, 5 adimlik bir pipeline ile yurutulmustur: mask'tan bbox "
        "donusumu, renk normalizasyonu, augmentation/patching, model egitimi "
        "ve degerlendirme. Her adim ayri bir Python scripti olarak "
        "uygulanmis, her adimin ciktisi ayri klasorde tutulmustur.", s['body']))

    # ================================================================
    # 2. MITOZ NEDIR?
    # ================================================================
    story.append(Paragraph("2. Mitoz Nedir?", s['h1']))
    story.append(Paragraph(
        "Mitoz, bir hucrenin iki ozdes yavru hucreye bolunme suresidir. Normal dokularda "
        "mitoz kontrollü bir sekilde gerceklesir. Ancak kanser dokularinda bu kontrol "
        "mekanizmasi bozulmustur ve hucreler kontrolsuz, hizli bir sekilde bolunur.", s['body']))
    story.append(Paragraph(
        "<b>Mitotik Indeks:</b> Belirli bir alandaki (genellikle 10 HPF - High Power Field) "
        "mitoz sayisidir. Mitotik indeks ne kadar yuksekse, tumor o kadar agresiftir. "
        "Meme kanserinde Nottingham grading sisteminde mitotik indeks, 3 kriterden "
        "biridir (diger ikisi: tubuler formasyon ve nukleer pleomorfizm).", s['body']))

    story.append(Paragraph("<b>Histopatoloji goruntusunde mitoz ozellikleri:</b>", s['body']))
    features = [
        "- Kromozomlarin yogunlasmis, koyu boyanan yapilari (hiperkromatik)",
        "- Nukleer membranin kaybolmasi",
        "- Mitotik igsinin (spindle) gorunmesi",
        "- Genellikle 10-50 piksel boyutunda kucuk yapilar (HPF goruntusunde)",
        "- Farkli evreler: profaz, metafaz, anafaz, telofaz",
    ]
    for f in features:
        story.append(Paragraph(f, s['bullet']))

    story.append(Paragraph(
        "<b>Neden zor?</b> Mitozlar kucuk yapilardadir, apoptoz (hucre olumu) gibi "
        "benzer gorunumlu yapilarla karistirilabilir, ve goruntu kalitesi "
        "laboratuvardan laboratuvara degisir.", s['body']))

    # ================================================================
    # 3. VERI SETI
    # ================================================================
    story.append(PageBreak())
    story.append(Paragraph("3. Veri Seti: GZMH v2", s['h1']))
    story.append(Paragraph(
        "GZMH (Guizhou Medical University) v2 veri seti, meme kanseri histopatoloji "
        "goruntuleri icin acik erisimli bir mitoz tespit veri setidir. "
        "Toplam 14.63 GB boyutundadir.", s['body']))
    story.append(Paragraph(
        "Kaynak: https://www.scidb.cn/en/detail?dataSetId=da31601544ce42ec8badf85b689f64d2",
        s['small']))
    story.append(Spacer(1, 8))

    ds_data = [
        ['Ozellik', 'Train', 'Test (3 patolog)', 'Test (1-2 patolog)'],
        ['Hasta sayisi', '21', '4', '6'],
        ['WSI sayisi', '50', '8', '10'],
        ['Goruntu sayisi', '1,911', '384', '27'],
        ['Mitoz sayisi', '4,212', '1,052', '40'],
        ['Goruntu boyutu', '2084x2084 px', '2084x2084 px', '2084x2084 px'],
    ]
    story.append(make_table(ds_data, [3.5*cm, 3.5*cm, 4*cm, 4*cm]))
    story.append(Spacer(1, 8))

    story.append(Paragraph(
        "<b>Annotation turleri:</b> Her goruntu icin 3 tur annotation mevcuttur: "
        "(1) Orijinal H&amp;E boyali goruntu, "
        "(2) Siyah-beyaz mask goruntusu (mitoz pikselleri beyaz), "
        "(3) location.txt (bbox ve centroid koordinatlari).", s['body']))
    story.append(Paragraph(
        "<b>Onemli:</b> Train ve test farkli hastalardan gelmektedir, "
        "veri sizintisi (data leakage) riski yoktur. Test seti olarak "
        "3 patolog tarafindan onaylanan kesin mitozlar (test_3_score) "
        "kullanilmistir.", s['body']))

    story.append(Paragraph("3.1 Veri Dengesizligi Problemi", s['h2']))
    story.append(Paragraph(
        "Train setindeki 1,911 goruntunun yalnizca %19'unda (yaklasik) mitoz bulunmaktadir. "
        "Geri kalan %81'i arka plan goruntusudur (mitoz icermeyen). Bu ciddi bir sinif "
        "dengesizligi (class imbalance) problemidir. Dengesiz veri ile egitilen model, "
        "cogunluk sinifina (arka plan) yonelir ve mitozlari bulmakta basarisiz olur.", s['body']))
    story.append(Paragraph(
        "<b>Cozum:</b> Dengeli alt kumeler (balanced subsets) olusturulmustur. "
        "Her alt kumede 11,100 mitozlu + 11,100 mitozsuz = 22,200 goruntu yer alir. "
        "2 farkli alt kume hazirlanmistir (ayni mitozlular, farkli mitozsuzlar).", s['body']))

    # ================================================================
    # 4. PIPELINE
    # ================================================================
    story.append(PageBreak())
    story.append(Paragraph("4. Pipeline Tasarimi", s['h1']))
    story.append(Paragraph(
        "Proje, 5 adimlik modular bir pipeline ile yurutulmustur. Her adim ayri bir "
        "Python scripti olarak uygulanmistir. Her adimin ciktisi ayri bir klasore "
        "yazilir, ham veri asla degistirilmez. Boylece herhangi bir adimda hata olursa "
        "onceki adimin ciktisi hala mevcuttur.", s['body']))

    flow_data = [
        ['Adim', 'Script', 'Girdi', 'Cikti'],
        ['1', 'step1_mask_to_bbox.py', 'step0_raw/', 'step1_after_bbox/'],
        ['2', 'step2_color_normalization.py', 'step1_after_bbox/', 'step2_after_normalization/'],
        ['3', 'step3_augmentation.py', 'step2_after_normalization/', 'step3_after_augmentation/'],
        ['4', 'step4_train.py', 'step3_after_augmentation/', 'models/'],
        ['5', 'step5_evaluate.py', 'test/ + models/', 'results/'],
    ]
    story.append(make_table(flow_data, [1.3*cm, 5.5*cm, 4.5*cm, 4.5*cm]))
    story.append(Spacer(1, 8))

    story.append(Paragraph(
        "<b>Tasarim prensipleri:</b>", s['body']))
    principles = [
        "- Script numarasi = urettigi cikti klasorunun numarasi (step1.py -> step1_after_bbox/)",
        "- Her pipeline adimi ayri bir Python dosyasinda",
        "- Tum scriptler --runN komutu ile kismi calistirmayi destekler",
        "- Otomatik resume: zaten islenmis dosyalar atlanir",
        "- Ctrl+C ile temiz durdurma (mevcut dosya bittikten sonra)",
    ]
    for p in principles:
        story.append(Paragraph(p, s['bullet']))

    # ================================================================
    # 5. ADIM 1: MASK -> BBOX
    # ================================================================
    story.append(Paragraph("5. Adim 1: Mask'tan Bounding Box'a Donusum", s['h1']))
    story.append(Paragraph(
        "GZMH v2 veri seti piksel seviyesinde segmentasyon mask'lari sunmaktadir. "
        "Object detection modeli (YOLO) ise bounding box formatinda annotation bekler. "
        "Bu adimda mask goruntularinden bbox annotation'lar otomatik uretilmistir.", s['body']))

    story.append(Paragraph("<b>Yontem:</b>", s['body']))
    steps_1 = [
        "- Mask goruntusu okunur (siyah-beyaz, mitoz=beyaz)",
        "- Connected component analizi ile her mitoz bolgesi ayri tespit edilir",
        "- Her bolge icin minimum kapsayan dikdortgen (bounding box) hesaplanir",
        "- 5 pikselden kucuk bolgeler filtrelenir (gurultu)",
        "- YOLO formatina donusturulur: class x_center y_center width height (normalize)",
        "- Her goruntu icin ayri .txt label dosyasi olusturulur",
    ]
    for st in steps_1:
        story.append(Paragraph(st, s['bullet']))

    story.append(Spacer(1, 6))
    story.append(Paragraph(
        "<b>Neden YOLO formati?</b> YOLOv8 ile dogal uyumlu, donusum gerektirmez. "
        "Her satir bir mitoz: '0 0.45 0.32 0.02 0.03' (sinif, x, y, w, h).", s['body']))

    # ================================================================
    # 6. ADIM 2: RENK NORMALIZASYONU
    # ================================================================
    story.append(Paragraph("6. Adim 2: Renk Normalizasyonu (Reinhard)", s['h1']))
    story.append(Paragraph(
        "Histopatoloji goruntuleri farkli laboratuvarlar, tarayicilar ve boyama "
        "protokolleri nedeniyle farkli renk dagilimina sahip olabilir. Bu farklilik, "
        "modelin genelleme yetenegini olumsuz etkiler.", s['body']))

    story.append(Paragraph("<b>Reinhard Yontemi:</b>", s['body']))
    steps_2 = [
        "- Goruntu RGB'den LAB renk uzayina donusturulur",
        "- Her kanal icin (L, A, B) ortalama ve standart sapma hesaplanir",
        "- Referans goruntuye gore normalize edilir: pixel = (pixel - src_mean) * (ref_std / src_std) + ref_mean",
        "- LAB'dan RGB'ye geri donusturulur",
    ]
    for st in steps_2:
        story.append(Paragraph(st, s['bullet']))

    story.append(Spacer(1, 6))
    story.append(Paragraph(
        "<b>Neden Reinhard?</b> Ek kutuphane gerektirmez, hizli calisir (14GB+ veri icin "
        "onemli), implementasyonu basittir. Referans olarak tum train goruntularinin "
        "ortalamasi kullanilmistir - tek goruntuye bagimlilik yoktur.", s['body']))
    story.append(Paragraph(
        "<b>Not:</b> Label dosyalari bu adimda degistirilmez, oldugu gibi kopyalanir. "
        "Normalizasyon hem train hem test goruntulerine ayni sekilde uygulanir.", s['body']))

    # ================================================================
    # 7. ADIM 3: AUGMENTATION & PATCHING
    # ================================================================
    story.append(PageBreak())
    story.append(Paragraph("7. Adim 3: Augmentation ve Patching", s['h1']))
    story.append(Paragraph(
        "Bu adim projenin en kritik adimidir. Iki ana islem yapilir: "
        "(1) Buyuk goruntuler kucuk patch'lere bolunur, "
        "(2) Train verisi augmentation ile zenginlestirilir.", s['body']))

    story.append(Paragraph("7.1 Patching (3x3)", s['h2']))
    story.append(Paragraph(
        "Orijinal goruntular 2084x2084 pikseldir. YOLOv8 bunlari 640x640'a resize eder, "
        "bu durumda ortalama 35 piksel boyutundaki mitozlar 10 pikselin altina duser ve "
        "tespit edilemez hale gelir.", s['body']))
    story.append(Paragraph(
        "<b>Cozum:</b> Her goruntu 3x3 = 9 patch'e bolunmustur (695x695 piksel, overlap'li). "
        "Boylece 640x640'a resize edildiginde mitoz boyutu korunur.", s['body']))

    patch_data = [
        ['Ozellik', 'Deger'],
        ['Orijinal goruntu', '2084 x 2084 px'],
        ['Patch boyutu', '695 x 695 px'],
        ['Patch sayisi', '3 x 3 = 9 / goruntu'],
        ['Overlap', 'Evet (komsulara kaydirilmis)'],
        ['Resize sonrasi mitoz', '~25-35 px (tespit edilebilir)'],
    ]
    story.append(make_table(patch_data, [5*cm, 10*cm]))

    story.append(Paragraph("7.2 Augmentation", s['h2']))
    story.append(Paragraph(
        "Augmentation, mevcut train verisini yapay olarak cogaltarak modelin daha "
        "genis bir dagilim ogmesini saglar. Her orijinal patch icin 2 augmented "
        "kopya uretilmistir.", s['body']))

    aug_items = [
        "- Horizontal/Vertical Flip (yatay/dikey cevirme)",
        "- 90/180/270 derece rotasyon",
        "- Gaussian Noise (gurultu ekleme)",
        "- Gaussian Blur (bulaniklastirma)",
        "- Brightness/Contrast degisiklikleri",
    ]
    for a in aug_items:
        story.append(Paragraph(a, s['bullet']))

    story.append(Spacer(1, 6))
    story.append(Paragraph(
        "<b>Onemli:</b> Augmentation SADECE train setine uygulanir. Test seti oldugu "
        "gibi kopyalanir, hicbir degisiklik yapilmaz. Val seti train'den %15 oraninda ayrilir.", s['body']))

    veri_data = [
        ['Set', 'Goruntu Sayisi', 'Aciklama'],
        ['Train (augmented)', '58,500 patch', '1,911 x 9 patch x 3 (orijinal+2 aug) = ~51,600 + val ayirimi'],
        ['Validation', '2,574 patch', 'Train\'den %15 ayrilmis'],
        ['Test', '3,456 patch', '384 goruntu x 9 patch, DOKUNULMAMIS'],
    ]
    story.append(make_table(veri_data, [3.5*cm, 3.5*cm, 9*cm]))

    # ================================================================
    # 8. ADIM 4: MODEL EGITIMI
    # ================================================================
    story.append(PageBreak())
    story.append(Paragraph("8. Adim 4: YOLOv8 ile Model Egitimi", s['h1']))

    story.append(Paragraph("8.1 Model Secimi: YOLOv8n", s['h2']))
    story.append(Paragraph(
        "YOLOv8 (You Only Look Once v8), Ultralytics tarafindan gelistirilen tek asamali "
        "(single-stage) object detection modelidir. 'n' (nano) versiyonu en hafif modeldir, "
        "sinirli GPU kaynaklari (6GB) icin uygundur.", s['body']))

    model_reasons = [
        "- <b>Guncel ve aktif gelistirme:</b> Ultralytics ekosistemi, iyi dokumantasyon",
        "- <b>Kolay kurulum:</b> pip install ultralytics ile hazir",
        "- <b>Hizli egitim:</b> RTX 3060 6GB ile uyumlu",
        "- <b>Transfer learning:</b> COCO uzerinde on-egitimli agirliklar",
        "- <b>Built-in ozellikler:</b> Augmentation, early stopping, EMA, AdamW",
    ]
    for r in model_reasons:
        story.append(Paragraph(r, s['bullet']))

    story.append(Paragraph("8.2 Egitim Parametreleri", s['h2']))

    param_data = [
        ['Parametre', 'Deneme 1', 'Deneme 2-4', 'Deneme 5 (Final)'],
        ['Model', 'YOLOv8n', 'YOLOv8n', 'YOLOv8n'],
        ['Epoch', '5', '50 (ep11 stuck)', '50 (ep53 best, ep63 stop)'],
        ['Batch Size', '32', '32', '16'],
        ['Learning Rate', '0.01', '0.01', '0.005'],
        ['Optimizer', 'AdamW', 'AdamW', 'AdamW'],
        ['Image Size', '640', '640', '640'],
        ['AMP (Float16)', 'True', 'True', 'False'],
        ['Early Stopping', 'Yok', 'patience=10', 'patience=10'],
        ['Confidence', '0.25', '0.2', '0.2'],
        ['Veri Dengesi', 'Dengesiz (%19 mitoz)', 'Dengeli (%50)', 'Dengeli (%50)'],
    ]
    story.append(make_table(param_data, [3*cm, 3.2*cm, 4*cm, 5*cm]))

    story.append(Paragraph("8.3 Dengeli Set Stratejisi", s['h2']))
    story.append(Paragraph(
        "Deneme 1'de dengesiz veri ile egitim yapilmis ve model mitozlari neredeyse hic "
        "bulamamistir (Recall=%8). Cozum olarak 2 dengeli alt kume olusturulmustur:", s['body']))

    set_data = [
        ['', 'Mitozlu Patch', 'Mitozsuz Patch', 'Toplam'],
        ['Set 1', '11,100', '11,100', '22,200'],
        ['Set 2', '11,100', '11,100', '22,200'],
    ]
    story.append(make_table(set_data, [3*cm, 4*cm, 4*cm, 4*cm]))
    story.append(Paragraph(
        "Her iki sette mitozlu patch'ler aynidir, mitozsuzlar farklidir. "
        "Set 1 hizli test icin, Set 2 tam egitim icin kullanilmistir.", s['body']))

    # ================================================================
    # 9. ADIM 5: EVALUATION
    # ================================================================
    story.append(Paragraph("9. Adim 5: Test Seti Degerlendirmesi", s['h1']))
    story.append(Paragraph(
        "Egitilmis model, test seti (3 patolog onayli, 384 goruntu = 3,456 patch) uzerinde "
        "degerlendirilmistir. Test setine hicbir augmentation veya islem uygulanmamistir.", s['body']))

    eval_data = [
        ['Parametre', 'Deger', 'Aciklama'],
        ['IoU Esik', '0.3', 'Kucuk objeler icin dusuk tutuldu'],
        ['Confidence Esik', '0.25', 'Recall\'u yuksek tutmak icin'],
        ['Test Goruntusu', '384 (3,456 patch)', '3 patolog onaylari kesin mitozlar'],
    ]
    story.append(make_table(eval_data, [3.5*cm, 4*cm, 8*cm]))
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        "<b>IoU = 0.3 neden?</b> Mitozlar ortalama 35 piksel boyutundadir. Bu kadar kucuk "
        "objelerde birkaç piksellik kayma bile IoU'yu ciddi olcude dusurur. 0.5 kullanilsa "
        "bircok dogru tespit 'yanlis' olarak sayilirdi.", s['body']))

    # ================================================================
    # 10. DENEYLER VE SONUCLAR
    # ================================================================
    story.append(PageBreak())
    story.append(Paragraph("10. Deneyler ve Sonuclar", s['h1']))

    story.append(Paragraph(
        "Proje boyunca 6 farkli deney yapilmistir. Her deney farkli parametreler ve "
        "veri stratejileri denenmistir. Asagidaki tablo tum deneylerin karsilastirmasini "
        "icermektedir.", s['body']))
    story.append(Spacer(1, 8))

    # Ana karsilastirma tablosu
    comp_data = [
        ['Deneme', 'Epoch', 'Veri / Parametre', 'P', 'R', 'F1', 'mAP50'],
        ['1', '5', 'Dengesiz, amp=True, batch=32', '0.700', '0.080', '0.143', '0.059'],
        ['2-4', '11*', 'Dengeli %50, amp=True, batch=32', '0.545', '0.602', '0.572', '0.500'],
        ['5', '27', 'Dengeli %50, amp=False, lr=0.005, b=16', '0.572', '0.619', '0.594', '0.509'],
        ['5 v2', '53**', 'Ayni (sifirdan, temiz EMA)', '0.565', '0.634', '0.598', '0.499'],
        ['6', '10', '%60 mitoz, amp=False, lr=0.005, b=16', '0.494', '0.597', '0.541', '0.404'],
    ]
    comp_t = Table(comp_data, colWidths=[1.5*cm, 1.5*cm, 5.5*cm, 1.5*cm, 1.5*cm, 1.5*cm, 1.5*cm])
    comp_t.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), RED),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('FONTSIZE', (0, 0), (-1, 0), 9),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 1), (-1, -1), 8.5),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('ALIGN', (2, 0), (2, -1), 'LEFT'),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, LIGHT_RED]),
        ('BACKGROUND', (0, 4), (-1, 4), GREEN_BG),
        ('FONTNAME', (0, 4), (-1, 4), 'Helvetica-Bold'),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('TOPPADDING', (0, 0), (-1, -1), 5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
    ]))
    story.append(comp_t)
    story.append(Spacer(1, 4))
    story.append(Paragraph(
        "* EMA NaN nedeniyle epoch 11'de best.pt kaldi, sonraki iyilesmeler kaydedilemedi<br/>"
        "** Early stopping: epoch 63'te durdu, en iyi epoch 53", s['small']))

    story.append(Spacer(1, 12))
    story.append(Paragraph("10.1 Deneme 1: Ilk Egitim (Dengesiz Veri)", s['h2']))
    story.append(Paragraph(
        "Ilk denemede tum train verisi (dengesiz, %81 arka plan) ile 5 epoch egitim yapildi. "
        "Precision yuksek (%70) ama Recall cok dusuk (%8) - model cok az mitoz buluyor. "
        "Sebep: Dengesiz veri, model arka plani ogrenmis, mitozu ihmal etmis.", s['body']))

    story.append(Paragraph("10.2 Deneme 2-4: Dengeli Set + EMA Sorunu", s['h2']))
    story.append(Paragraph(
        "Dengeli set ile F1 dramatik sekilde artti: 0.143 -> 0.572. Ancak epoch 12'den "
        "itibaren EMA (Exponential Moving Average) NaN/Inf hatasi olustu ve checkpoint "
        "kaydedilemedi. best.pt epoch 11'de kaldi, modelin sonraki iyilesmesi kayboldu.", s['body']))

    story.append(Paragraph("10.3 Deneme 5: EMA Fix (En Iyi Sonuc)", s['h2']))
    story.append(Paragraph(
        "3 parametre degisikligi ile EMA sorunu cozuldu: amp=False (float16 kapatildi), "
        "lr0=0.005 (yarilandi), batch=16 (yarilandi). Model basariyla 53. epoch'a kadar "
        "iyilesti ve early stopping 63. epoch'ta egitimi durdurdu. "
        "<b>En iyi F1: 0.598</b>", s['body']))

    story.append(Paragraph("10.4 Deneme 6: %60 Mitoz Baskin (Basarisiz)", s['h2']))
    story.append(Paragraph(
        "Mitoz oranini %60'a cikarmak denendi (3,700 mitozsuz silindi). Sonuc: F1 dusus "
        "(0.594 -> 0.541). Precision ciddi sekilde dustu (0.572 -> 0.494). Model daha "
        "agresif tahmin yapiyor ama daha cok yanlis pozitif uretiyor. "
        "<b>Karar:</b> %50 dengeli set daha iyi, Deneme 5 ile devam edildi.", s['body']))

    # ================================================================
    # 11. EMA NaN SORUNU
    # ================================================================
    story.append(PageBreak())
    story.append(Paragraph("11. EMA NaN Sorunu ve Cozumu", s['h1']))
    story.append(Paragraph(
        "EMA (Exponential Moving Average), model agirliklarinin ustsel hareketli "
        "ortalamasini tutar. Egitim sirasinda model agirliklari her batch'te guncellenir "
        "ve EMA bu agirliklarin yumusatilmis versiyonunu saklar. Inference (tahmin) "
        "sirasinda EMA agirliklari kullanilir cunku daha stabil sonuc verir.", s['body']))

    story.append(Paragraph("<b>Sorun:</b>", s['body']))
    story.append(Paragraph(
        "Epoch 11-12 civarinda EMA agirliklarinda NaN (Not a Number) ve Inf (Infinity) "
        "degerleri olustu. YOLOv8, checkpoint kaydederken EMA agirliklarini da kaydeder. "
        "NaN/Inf iceren agirliklar gecersiz oldugu icin best.pt guncelenemedi. "
        "Model ogrenmeye devam etti ama iyilesmeler kaydedilemedi.", s['body']))

    story.append(Paragraph("<b>Sebep:</b>", s['body']))
    story.append(Paragraph(
        "AMP (Automatic Mixed Precision) etkinken, float16 formatinda buyuk gradyan "
        "degerleri tasma (overflow) yasadi. Bu tasma EMA hesaplamasini bozdu.", s['body']))

    story.append(Paragraph("<b>Cozum (3 parametre degisikligi):</b>", s['body']))

    fix_data = [
        ['Parametre', 'Onceki', 'Yeni', 'Neden'],
        ['amp', 'True', 'False', 'Float16 tasmasi ortadan kalkar'],
        ['lr0', '0.01', '0.005', 'Daha kucuk gradyanlar, tasma riski azalir'],
        ['batch_size', '32', '16', 'Her batch daha stabil, bellek rahatlar'],
    ]
    story.append(make_table(fix_data, [2.5*cm, 2.5*cm, 2.5*cm, 8*cm]))
    story.append(Spacer(1, 6))

    story.append(Paragraph(
        "<b>Onemli bulgu:</b> Resume (last.pt'den devam) bozuk EMA state'ini yukler. "
        "Sifirdan baslamak (yolov8n.pt) temiz EMA olusturur. Bu nedenle Deneme 5 v2 "
        "sifirdan basladi ve daha iyi sonuc verdi.", s['body']))

    # ================================================================
    # 12. SONUC
    # ================================================================
    story.append(Paragraph("12. Sonuc ve Degerlendirme", s['h1']))

    story.append(Paragraph("<b>Elde Edilen En Iyi Sonuc:</b>", s['body']))

    final_data = [
        ['Metrik', 'Deger'],
        ['Precision', '0.565'],
        ['Recall', '0.634'],
        ['F1-Score', '0.598'],
        ['mAP50', '0.499'],
    ]
    final_t = Table(final_data, colWidths=[5*cm, 5*cm])
    final_t.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), DARK_NAVY),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('FONTSIZE', (0, 0), (-1, 0), 11),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 1), (-1, -1), 12),
        ('FONTNAME', (0, 1), (-1, -1), 'Helvetica-Bold'),
        ('ALIGN', (1, 0), (1, -1), 'CENTER'),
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
        "<b>GZMH benchmark karsilastirmasi:</b> GZMH v2 veri setinde raporlanan en iyi F1 "
        "skoru 0.563'tur (FoCasNet). Bizim sonucumuz (F1=0.598) bu benchmark'i "
        "asmistir. Bu, basit bir YOLOv8n modeliyle bile dogru veri muhendisligi ve "
        "parametre optimizasyonu ile rekabetci sonuclar elde edilebilecegini gostermektedir.", s['body']))

    story.append(Paragraph("<b>Ogrenilen dersler:</b>", s['body']))
    lessons = [
        "- <b>Veri dengesi kritiktir:</b> Dengesiz veriden dengeli veriye gecis, F1'i 0.143'ten 0.572'ye cikardi",
        "- <b>Teknik sorunlar kaybi buyutur:</b> EMA NaN 10+ epoch'luk iyilesmeyi kaybettirdi",
        "- <b>AMP dikkatli kullanilmali:</b> Float16 kucuk objelerde sorun cikarabilir",
        "- <b>Patching zorunlu:</b> 2084px goruntuyu 640px'e resize etmek mitozlari gorünmez kilar",
        "- <b>%50 denge optimal:</b> %60 mitoz baskin denemesi basarisiz oldu",
        "- <b>Early stopping onemli:</b> Epoch 53'te en iyi sonuc, 63'te egitim durdu",
    ]
    for l in lessons:
        story.append(Paragraph(l, s['bullet']))

    story.append(Spacer(1, 12))
    story.append(Paragraph("<b>Gelecek calisma onerileri:</b>", s['body']))
    future = [
        "- Confidence esik optimizasyonu (sweep: 0.10 - 0.30 arasi)",
        "- Daha buyuk model denemesi (YOLOv8s veya YOLOv8m)",
        "- Two-stage model denemesi (Faster R-CNN) - kucuk objeler icin daha etkili",
        "- Patch boyutu optimizasyonu (512x512 veya 1024x1024)",
        "- Stain normalizasyonu karsilastirmasi (Macenko vs Vahadane vs Reinhard)",
        "- Test-time augmentation (TTA) ile ensemble",
    ]
    for f in future:
        story.append(Paragraph(f, s['bullet']))

    # ================================================================
    # Build PDF
    # ================================================================
    doc.build(story)
    print(f"PDF olusturuldu: {OUTPUT}")


if __name__ == "__main__":
    build_pdf()
