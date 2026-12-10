# MLP ile Banka Pazarlaması Sınıflandırması: Nested CV ve Hiperparametre Araması

Yapay Sinir Ağları yüksek lisans ara sınav projesi. UCI Bank Marketing `bank-additional.csv` verisi (4.119 gözlem) ile müşterinin vadeli mevduata "yes" deyip demeyeceği PyTorch MLP ile tahmin edilir. 6 manuel (M1–M6) ve 6 otomatik (R1–R6, Random Search) konfigürasyon 3 dış × 3 iç katlı nested CV ile karşılaştırılır. Nihai model bağımsız %20 test kümesinde bir kez değerlendirilir.

## Veri
- Moro, S., Rita, P. ve Cortez, P. (2014). *Bank Marketing* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306
- İndirme: https://archive.ics.uci.edu/dataset/222/bank+marketing → `bank-additional.zip` → `bank-additional.csv`. Dosyayı proje klasörünün köküne koyun. Ham veri depoya yüklenmemiştir.
- `duration` bütün modellerden çıkarılmıştır (görüşme bitmeden bilinmez). Hedef: `yes` = 1, `no` = 0.

## Kurulum
```
python -m venv .venv
.venv\Scripts\activate          (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

## Çalıştırma sırası
1. `01_eda.ipynb`: stratified %80/%20 bölme (`results/dataset_split.csv`) ve yalnızca geliştirme kümesinde EDA.
2. `02_nested_cv.ipynb`: kırmızı **DUR** yazısına kadar çalıştırılır (aday konfigürasyonlar `configs/` klasörüne yazılır) ve **`configs/` commit'lenir**. Sonra nested CV (108 iç + 6 dış eğitim), Dummy ve Logistic Regression, tüm geliştirme kümesinde nihai seçim (36 eğitim) ve MLP mimari şeması.
3. `03_final_test.ipynb`: kırmızı **DUR** yazısına kadar çalıştırılır (nihai konfigürasyon 3 seed ile eğitilir, etiketsiz tahminler `results/test_predictions_locked.csv` dosyasına yazılır) ve **kilitli dosya ayrı commit ile yüklenir**. Sonra test metrikleri, bootstrap %95 güven aralıkları, grafikler ve hata analizi.
4. `sema_nested_cv.py`: nested CV akış şeması (`figures/nested_cv_flow.png`).

Ortak kod (ön işleme, MLP, eğitim döngüsü, metrikler): `mlp_araclari.py`.

## Seed politikası
Temel seed = öğrenci numarasının son beş hanesi + 2026 = 10901 + 2026 = **12927**. Alt seed'ler = 12927 + 27·k (`configs/seeds.json`).

| Kullanım | Seed |
|---|---|
| Train/test bölmesi, Python `random` | 12927 |
| PyTorch (ağırlık başlangıcı, batch sırası); nihai ana seed | 12954 |
| Nihai eğitim seed 2 / seed 3 | 12981 / 13008 |
| NumPy | 13035 |
| Dış CV / İç CV | 13062 / 13089 |
| Random Search (SGD / Adam / AdamW) | 13116 / 13143 / 13170 |
| %15 erken durdurma izleme bölmesi | 13197 |
| Bootstrap | 13224 |

## Eğitim ayarları
Tek logit çıkışı, `BCEWithLogitsLoss`, sigmoid, karar eşiği 0,50. En fazla 150 epoch; erken durdurma (patience 15, en iyi ağırlıklar geri yüklenir); `ReduceLROnPlateau` (factor 0,5, patience 5, min_lr 1e-5; M6'da kapalı). Eğitimi kontrol eden metrik: izleme kümesindeki BCE kaybı. Hiperparametre seçen metrik: iç CV Average Precision (AP). Ön işleme (medyan, isteğe bağlı %1–%99 kırpma: age, campaign, previous, cons.conf.idx; scaler; one-hot) yalnızca **fit alt kümesinde** öğrenilir.

## Klasörler
| Klasör | İçerik |
|---|---|
| `configs/` | `manual_configs.json`, `random_configs.json`, `search_space.json`, `training_settings.json`, `seeds.json` |
| `results/` | bölünme, iç/dış CV sonuçları, `training_logs.csv`, nihai hiperparametreler, kilitli tahminler, test metrikleri, bootstrap, seed kararlılığı, hata analizi |
| `results/models/` | nihai MLP ağırlıkları (`.pt`), öğrenilmiş ön işleme durumları ve Logistic Regression (`.joblib`) |
| `figures/` | EDA, aday karşılaştırması, dış CV, MLP mimarisi, nested CV akışı, karışıklık matrisleri, ROC/PR, eğitim eğrileri |

## Sistem ve kütüphaneler
Paket sürümleri `requirements.txt` dosyasında (`03_final_test.ipynb` son hücresi üretir). Donanım ve süre bilgisi aynı hücrenin çıktısındadır.

## Sınırlamalar
Veride müşteri kimliği yoktur. Rastgele bölme, farklı kişilere veya zamanlara genellemeyi kanıtlamaz. Dış CV'nin 3 katı bağımsız tekrar değildir, SD güven aralığı olarak yorumlanmamalıdır. Veri kamuya açık olduğu için kilitli tahmin commit'i kör test garantisi vermez, yalnızca deneyin zaman sırasını gösterir.
