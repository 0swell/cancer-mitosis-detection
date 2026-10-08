# Mitoz Tespiti - YOLOv8 Object Detection

📅 **Başlangıç:** 15.03.2026 • **Bitiş:** 16.06.2026

H&E boyali meme kanseri histopatoloji goruntularinde mitotik hucre tespiti.

**Veri Seti:** GZMH v2 | **Model:** YOLOv8n | **GPU:** RTX 3060 6GB | **En Iyi F1:** 0.598

---

## Pipeline

```
step0_raw/ ──> step1_mask_to_bbox.py ──> step1_after_bbox/
           ──> step2_color_normalization.py ──> step2_after_normalization/
           ──> step3_augmentation.py ──> step3_after_augmentation/
           ──> step4_train.py ──> models/
           ──> step5_evaluate.py ──> results/
```

Her adimin ciktisi ayri klasorde tutulur. Ham veri asla degistirilmez.

---

## Veri Seti (GZMH v2)

| | Train | Test (3 patolog) |
|---|---|---|
| Hasta | 21 | 4 |
| Goruntu | 1,911 | 384 |
| Mitoz | 4,212 | 1,052 |
| Boyut | 2084x2084 px | 2084x2084 px |

Train ve test farkli hastalardan - veri sizintisi yok.

---

## Adim 1: BBox Donusumu

Location.txt'den YOLO formatina donusum.

| Parametre | Deger |
|---|---|
| Kaynak | `location.txt` (koordinatlar direkt) |
| Format | YOLO: `class x_center y_center w h` (0-1 normalize) |
| Goruntu boyutu | 2084x2084 sabit |
| Sinif | Tek sinif: `0` (mitoz) |

---

## Adim 2: Renk Normalizasyonu

| Parametre | Deger |
|---|---|
| Yontem | Reinhard |
| Renk uzayi | RGB -> LAB -> normalize -> RGB |
| Referans | Tum train goruntularinin ortalamasi |

---

## Adim 3: Patching & Augmentation

### Patching

| Parametre | Deger |
|---|---|
| Grid | 3x3 = 9 patch/goruntu |
| Patch boyutu | 695x695 px |
| Overlap | 50 px |
| Neden | 2084px -> 640px resize mitoz kaybettirir (35px -> 10px) |

### Augmentation (albumentations)

| Tur | Olasilik |
|---|---|
| HorizontalFlip | p=0.5 |
| VerticalFlip | p=0.5 |
| RandomRotate90 | p=0.5 |
| Rotate (+-45) | p=0.3 |
| GaussNoise | p=0.2 |
| Blur (limit=3) | p=0.1 |

| Parametre | Deger |
|---|---|
| Kopya/patch | 2 (orijinal + 2 aug = 3 versiyon) |
| Val orani | %15 |
| BBox min_visibility | 0.3 |
| Seed | 42 |
| Test augmentation | YOK (sadece patch) |

### Goruntu Sayilari

| Set | Goruntu Sayisi |
|---|---|
| Train patch (augmented) | ~51,600 |
| Dengeli set (egitimde kullanilan) | 22,200 (11,100 mitoz + 11,100 mitozsuz) |
| Validation patch | 2,574 |
| Test patch | 3,456 (384 goruntu x 9 patch) |

---

## Adim 4: YOLOv8 Egitim Parametreleri

| Parametre | Deger | Neden |
|---|---|---|
| Model | YOLOv8n | 6GB GPU icin uygun, COCO on-egitimli |
| Epoch | 50 (patience=10) | Early stopping gereksiz egitimi onler |
| Batch Size | 16 | 32'de EMA NaN, 16 daha stabil |
| Learning Rate | 0.005 | 0.01 gradyan patlamasina yol acti |
| Optimizer | AdamW | YOLOv8 varsayilani, weight decay |
| Image Size | 640 | YOLOv8 standardi |
| AMP | False | Float16 tasmasi EMA NaN yaratti |
| Confidence | 0.2 | Dusuk esik = yuksek recall |

### EMA NaN Sorunu

Epoch 11'den sonra EMA'da NaN/Inf olustu, best.pt guncellenemedi. Cozum: `amp=False` + `lr=0.005` + `batch=16`.

---

## Adim 5: Evaluation

| Parametre | Deger |
|---|---|
| IoU esik | 0.3 (kucuk obje icin) |
| Confidence esik | 0.25 |
| Test seti | 3,456 patch (3 patolog onayli) |

---

## Deney Sonuclari

| Deneme | Epoch | Degisiklik | P | R | F1 | mAP50 |
|---|---|---|---|---|---|---|
| 1 | 5 | Dengesiz veri, varsayilan param. | 0.700 | 0.080 | 0.143 | 0.059 |
| 2-4 | 11 | Dengeli %50 | 0.545 | 0.602 | 0.572 | 0.500 |
| 5 | 27 | amp=False, lr=0.005, batch=16 | 0.572 | 0.619 | 0.594 | 0.509 |
| **5v2** | **53** | **Sifirdan, temiz EMA** | **0.565** | **0.634** | **0.598** | **0.499** |
| 6 | 10 | %60 mitoz baskin | 0.494 | 0.597 | 0.541 | 0.404 |

GZMH v2 benchmark (FoCasNet): F1 = 0.563 --> Bizim sonuc: **F1 = 0.598**

### Literatur Karsilastirmasi (YOLOv8 tabanli)

| Yontem | Veri Seti | F1 |
|---|---|---|
| JMIDS: YOLOv8 + FRF siniflandirici (iki asamali) | ICPR 2012 | 0.839 |
| YOLOv8-m (Ensemble YOLO, ic dogrulama) | MIDOG++ / CMC / CCMCT | 0.827 |
| YOLOv5 + YOLOv8 ensemble (MIDOG 2025 on liderlik tablosu, 5.) | MIDOG 2025 | 0.792 |
| YOLOv8 (CNMI-YOLO makalesindeki karsilastirma modeli) | - | 0.786 |
| CNMI-YOLO (YOLO + ConvNeXt), harici test | TUPAC (yardimci set) | 0.685 |
| **Bizim YOLOv8n** | **GZMH v2** | **0.598** |
| FoCasNet (GZMH referansi) | GZMH v2 | 0.563 |

Not: Veri setleri ve degerlendirme yontemleri farkli oldugu icin skorlar dogrudan karsilastirilamaz. Yuksek skorlar genelde iki asamali yapilardan (YOLO aday + siniflandirici) veya buyuk model/ensemble'dan geliyor; bizim model en kucuk surum (YOLOv8n).

Kaynaklar: [Ensemble YOLO](https://arxiv.org/html/2509.02957), [CNMI-YOLO](https://www.laboratoryinvestigation.org/article/S0023-6837(24)01808-7/fulltext), [JMIDS](https://jmids.avestia.com/2023/005.html)

---

## Klasor Yapisi

```
sagliktaYapayZeka/
├── data/
│   ├── step0_raw/                    # Ham GZMH v2 verisi
│   ├── step1_after_bbox/             # BBox annotation eklenmis
│   ├── step2_after_normalization/    # Reinhard normalize edilmis
│   └── step3_after_augmentation/     # Patch + augmented
│       ├── train/                    # Augmented train
│       ├── val/                      # Validation (%15)
│       └── test/                     # Test (DOKUNULMAMIS)
├── scripts/
│   ├── step1_mask_to_bbox.py
│   ├── step2_color_normalization.py
│   ├── step3_augmentation.py
│   ├── step4_train.py
│   ├── step4_train_balanced.py
│   ├── step4_deneme5.py
│   ├── step5_evaluate.py
│   ├── create_balanced_sets.py
│   └── utils.py
├── models/                           # Egitilmis model agirliklari (.gitignore)
├── results/                          # Metrikler, grafikler (.gitignore)
├── requirements.txt
└── README.md
```

---

## Kurulum

```bash
pip install -r requirements.txt
```

## Kullanim

```bash
python scripts/step1_mask_to_bbox.py
python scripts/step2_color_normalization.py
python scripts/step3_augmentation.py
python scripts/step4_train.py            # veya step4_deneme5.py
python scripts/step5_evaluate.py
```

Her script `--runN` ile kismi calistirmayi destekler (ornek: `--run15` = %15 isler).
