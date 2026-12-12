# M3 — Olasılıksal sınıflandırıcılar

## 1. Amaç
Öznitelik vektörlerinden (M2) sınıf olasılıkları ve **epistemik belirsizlik** üreten, kalibrasyonu ölçülmüş modeller.
M4'teki IPP döngüsü bu modelleri az etiketle (onlarca–birkaç yüz) defalarca yeniden eğitir; bu yüzden **hız** ve
**küçük veride kararlılık** doğruluk kadar önemlidir.

Bu görev **sentetik veriyle** yapılır; gerçek öznitelikler M2'den sonra M5'te bağlanır.

## 2. Arayüz (`src/benthic/models/base.py`, main'de hazır)
Her model `ProbClassifier` protokolünü uygular:
- `fit(X (N,D), y (N,)) -> self` — her çağrıda sıfırdan eğitir (sıcak başlangıç serbest, ama sonuç tohumla belirlenmeli).
- `predict_proba(X) -> (N,K)` — satır toplamı 1 (M0 `PROB_SUM_ATOL`).
- `predict_proba_samples(X, S) -> (S,N,K)` — posterior örnekleri; epistemik belirsizliği olmayan modelde S kez aynı tahmin.
- `n_classes` kurucuda sabit. Eğitim etiketlerinde bazı sınıflar yoksa da çıktı `K` sütunlu olur (eksik sınıfın olasılığı
  modelin doğal davranışıyla küçük ama sıfır olmayan bir değer; NLL sonsuza gitmemeli).
- Öznitelik standardizasyonu (ortalama/std **yalnızca eğitim verisinden**) model sarmalayıcısının içindedir.
- Tahmin **parti (batch) halinde** yapılır (`batch_size` config'te); 1M nokta 8 GB RAM'i aşmadan tahmin edilebilmeli.
- Hiperparametreler `configs/models.yaml`'dan gelir; kodda sabit hiperparametre yok.

## 3. Modeller (`src/benthic/models/`)
1. **`LogisticBaseline`** (`logistic.py`): çok sınıflı lojistik regresyon (scikit-learn, L2, `C` config'te).
   Epistemik belirsizlik yok (MI = 0). Deterministik referans.
2. **`DeepEnsemble`** (`ensemble.py`): `M` (varsayılan 5) küçük MLP (ör. 2×64, ReLU), farklı tohumla başlatılır, NLL ile eğitilir;
   örnekler = üyelerin olasılıkları (`S` ≠ `M` ise üyeler döngüsel tekrarlanır ve bu raporda belirtilir).
   # Lakshminarayanan, Pritzel & Blundell 2017 (deep ensembles)
   Küçük veride erken durdurma yok; sabit epoch + ağırlık çürümesi (config). CPU varsayılan; `device` config'te.
3. **`SparseGPClassifier`** (`gp.py`): GPyTorch seyrek değişimsel GP, sınıf başına bağımsız gizil fonksiyon + softmax olabilirliği,
   ARD RBF çekirdek, `m` indükleme noktası (varsayılan 64; `N < m` ise `m = N`), k-means ile başlatma, Adam ile ELBO.
   Örnekler: gizil `f`'nin değişimsel posteriorundan `S` örnek → softmax. `predict_proba` = örneklerin ortalaması (`S` config'te, varsayılan 64).
   # Hensman, Matthews & Ghahramani 2015 (scalable variational GP classification)
4. **Sıcaklık ölçekleme** (`calibration.py`): `fit_temperature(logits_val, y_val) -> T` (NLL'i en aza indiren tek skaler, `T > 0`),
   `apply_temperature`. Lojistik ve ensemble için doğrulama kümesinde kullanılır. # Guo et al. 2017, Sec. 4.2

## 4. Sentetik veri (`src/benthic/models/synthetic.py`)
- `make_gaussian_classes(n, d, K, sep, seed)`: sınıf önselleri eşit, ortak kovaryanslı (Σ = I) Gauss karışımı; sınıf ortalamaları
  `sep` ölçekli. Döndürür: `X, y` ve **Bayes posterioru** `p_bayes (N,K)` (analitik: doğrusal-softmax).
- `make_ood(n, d, shift, seed)`: tüm sınıf ortalamalarından `shift` standart sapma uzakta noktalar (dağılım dışı).
- Beklenen değerler analitiktir: Bayes NLL = `-mean(log p_bayes[y])`, Bayes doğruluğu = `mean(argmax p_bayes == y)`.

## 5. Kabul ölçütleri (`tests/test_models_*.py`, CPU, toplam < 2 dk)
Varsayılan problem: `d = 2, K = 3, sep = 2.0`; eğitim `n = 2000`, test `n = 20000`, sabit tohum.
- **T3.1 Arayüz:** üç model `isinstance(m, ProbClassifier)`; çıktı şekilleri; satır toplamı 1; aynı tohum → aynı çıktı (tol 1e-6;
  GPU kullanılırsa testte CPU'ya zorlanır); eğitimde olmayan sınıf varken `K` sütun ve sonlu NLL.
- **T3.2 Bayes'e yakınlık:** test NLL'i Bayes NLL'inden en çok **0.03** (lojistik), **0.05** (ensemble, GP) fazla;
  doğruluk Bayes doğruluğundan en çok **0.02** düşük.
- **T3.3 Epistemik belirsizlik:** `make_ood(shift = 6)` üzerinde ortalama MI, dağılım içi test noktalarındaki ortalama MI'nin
  en az **3 katı** (ensemble ve GP). Lojistikte MI tam olarak 0.
- **T3.4 Sıcaklık ölçekleme:** Bayes logitleri 3 ile çarpılarak aşırı güvenli hale getirilir; `fit_temperature` `T = 3 ± 0.3` bulur
  ve ECE azalır (M0 `ece`).
- **T3.5 Az veri:** `n = 30` etiketle üç model hatasız eğitilir; test ortalama prediktif entropisi `n = 2000`'e göre daha yüksek.
- **T3.6 Parti tahmini:** 200 000 noktada partili ve partisiz `predict_proba` eşit (tol 1e-6).
- **T3.7 Hız (IPP için):** `n = 500, d = 16, K = 3`'te her modelin `fit + predict_proba(50 000)` süresi CPU'da < **20 s**
  (ölçülen süre rapora yazılır; test bu eşiği kontrol eder).

Toleranslar ilk değerdir: bir test geçmezse tolerans **gevşetilmez**, ölçülen değer ve neden raporlanır.

## 6. Sentetik kalibrasyon raporu
`scripts/m3_synthetic_report.py --config configs/models.yaml`: varsayılan problemde **10 tohum** × 3 model (+ sıcaklık ölçekli lojistik
ve ensemble) için doğruluk, makro F1, NLL, Brier, ECE (ortalama ± std) tablosu `results/m3/synthetic_metrics.csv`, güvenilirlik diyagramları
`results/figures/m3_reliability_synthetic.png`. Şekil başlığında **"synthetic data"** yazar.

## 7. Kapsam dışı
Gerçek veri, öznitelik çıkarımı (M2), IPP döngüsü (M4), istatistiksel karşılaştırma (M5).
