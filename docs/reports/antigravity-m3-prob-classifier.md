# AG-04 Raporu — M3: Olasılıksal Sınıflandırıcılar (Sentetik Veri)

- **Branch:** `antigravity/m3-prob-classifier`
- **Taban:** `main` (`59f0f26`)
- **Spec:** `docs/specs/03-prob-classifier.md`

## 1. Özet

`ProbClassifier` protokolüne uyan üç olasılıksal sınıflandırıcı (`LogisticBaseline`, `DeepEnsemble`, `SparseGPClassifier`), sıcaklık ölçekleme (`fit_temperature`, `apply_temperature`) ve analitik Bayes posteriorlu sentetik veri üreteci (`make_gaussian_classes`, `make_ood`) yazıldı; tüm hiperparametreler `configs/models.yaml` dosyasına alındı. Spec §5 kabul ölçütlerinin tamamı (T3.1–T3.7) ve sentetik Bayes/Monte Carlo doğrulaması ile ek kenar durum testleri (toplam 44 test) CPU üzerinde **43.61 s** içinde tolerans gevşetmeden geçti; `ruff check .` temizdir. `scripts/m3_synthetic_report.py` ile 10 tohumluk kalibrasyon tablosu (`results/m3/synthetic_metrics.csv`) ve güvenilirlik diyagramı (`results/figures/m3_reliability_synthetic.png`) üretildi.

## 2. Değiştirilen/eklenen dosyalar (`git diff --stat main...HEAD`)

```text
 configs/models.yaml                            |  53 ++++++++++
 docs/reports/antigravity-m3-prob-classifier.md | (bu rapor dosyası)
 results/figures/m3_reliability_synthetic.png   | Bin 0 -> ~130 KB
 scripts/m3_synthetic_report.py                 | 299 +++++++++++++++++++++++++++++
 src/benthic/models/__init__.py                 |  23 ++++
 src/benthic/models/calibration.py              | 128 +++++++++++++
 src/benthic/models/ensemble.py                 | 268 +++++++++++++++++++++++++++
 src/benthic/models/gp.py                       | 358 ++++++++++++++++++++++++++++++++++++
 src/benthic/models/logistic.py                 | 203 ++++++++++++++++++++
 src/benthic/models/synthetic.py                | 195 ++++++++++++++++++++
 tests/test_models_calibration.py               |  65 +++++++
 tests/test_models_classifiers.py               | 343 ++++++++++++++++++++++++++++++++++
 tests/test_models_synthetic.py                 | 128 +++++++++++++
```

*(Commit sonrası birebir `git diff --stat main...HEAD` çıktısı sohbet mesajında paylaşılmıştır. `results/m3/synthetic_metrics.csv` ve `results/m3/synthetic_metrics_per_seed.csv` `.gitignore` gereği git dışındadır.)*

## 3. Test tablosu

Varsayılan problem (`d = 2, K = 3, sep = 2.0`, eğitim `n = 2000`, test `n = 20 000`, CPU):
Analitik referans (test kümesi `seed = 101`): **Bayes NLL = `0.20104`**, **Bayes ACC = `0.92485`**.

| ID | Durum | Ölçülen | Beklenen | Tolerans |
|---|---|---|---|---|
| Sentetik Bayes–MC | PASS | 200k örnekte `ECE < 0.01`, tüm dolu kutularda (`>=15` kutu) ve 500k yerel küre MC'sinde (`[0,0]` ve `[1.0, 0.5]`) deneysel sınıf frekansı analitik posteriorla uyumlu; `make_ood(shift=6)` tüm sınıf ortalamalarından `>= 6.0` uzaklıkta | Analitik Bayes posterioru = deneysel MC sınıf frekansı; `min_dist >= shift` | Kutuda / kürede `4.5 * SE` (binom standart hatası), orijin simetrisi `atol=1e-12` |
| T3.1 (Arayüz, tohum, eksik sınıf) | PASS | Üç modelde `isinstance(..., ProbClassifier) == True`, şekiller `(N, K)` ve `(S, N, K)`, satır toplamı `1 ± 1e-6`, aynı tohum farkı `< 1e-6`, sınıf 1 yokken ve tek sınıf varken `K = 3` sütun, `p[:, 1] > 0` ve sonlu NLL | Protokol uyumu, determinizm, eksik/tek sınıfta sonlu NLL | `PROB_SUM_ATOL = 1e-6`, determinizm `atol = 1e-6` |
| T3.2 — `LogisticBaseline` | PASS | `NLL = 0.20313` (`+0.00209`), `ACC = 0.92330` (`-0.00155`) | `NLL <= Bayes + 0.03`, `ACC >= Bayes - 0.02` | `ΔNLL <= 0.03`, `ΔACC >= -0.02` |
| T3.2 — `DeepEnsemble` | PASS | `NLL = 0.20932` (`+0.00828`), `ACC = 0.92005` (`-0.00480`) | `NLL <= Bayes + 0.05`, `ACC >= Bayes - 0.02` | `ΔNLL <= 0.05`, `ΔACC >= -0.02` |
| T3.2 — `SparseGPClassifier` | PASS | `NLL = 0.20967` (`+0.00862`), `ACC = 0.91965` (`-0.00520`) | `NLL <= Bayes + 0.05`, `ACC >= Bayes - 0.02` | `ΔNLL <= 0.05`, `ΔACC >= -0.02` |
| T3.3 — `LogisticBaseline` | PASS | Tüm örnekler birebir özdeş; `ID MI = 0.000000`, `OOD MI = 0.000000` (`max < 1e-12`) | `MI = 0` | `< 1e-12` (M0 T0.5 kayan nokta toleransı) |
| T3.3 — `DeepEnsemble` | PASS | `ID MI = 0.003560`, `OOD MI = 0.020924`, oran = **`5.88x`** | `OOD MI / ID MI >= 3.0` | `>= 3.0x` |
| T3.3 — `SparseGPClassifier` | PASS | `ID MI = 0.003838`, `OOD MI = 0.394104`, oran = **`102.69x`** | `OOD MI / ID MI >= 3.0` | `>= 3.0x` |
| T3.4 (Sıcaklık ölçekleme) | PASS | `T = 2.9681` (hata `-0.0319`); `ECE: 0.05367 → 0.00340`; `apply_temperature` elle hesapla fark `0.0` | `T = 3.0 ± 0.3`, `ECE_after < ECE_before` | `|T - 3.0| <= 0.3`, `atol = 1e-12` (elle hesap) |
| T3.5 — `LogisticBaseline` | PASS | `H(n=30) = 0.5023 > H(n=2000) = 0.2075` | `H(n=30) > H(n=2000)` | Kesin eşitsizlik (`>`) |
| T3.5 — `DeepEnsemble` | PASS | `H(n=30) = 0.3111 > H(n=2000) = 0.1973` | `H(n=30) > H(n=2000)` | Kesin eşitsizlik (`>`) |
| T3.5 — `SparseGPClassifier` | PASS | `H(n=30) = 0.5008 > H(n=2000) = 0.2053` | `H(n=30) > H(n=2000)` | Kesin eşitsizlik (`>`) |
| T3.6 (Parti tahmini, `N=200k`) | PASS | Maksimum mutlak fark: `logistic = 0.00e+00`, `ensemble = 8.20e-08`, `gp = 7.33e-08` | Partili = partisiz `predict_proba` | `atol = 1e-6` |
| T3.7 (Hız, `n=500, d=16, K=3`, `50k` tahmin, CPU) | PASS | **`logistic = 0.01 s`**, **`ensemble = 1.95 s`**, **`gp = 3.09 s`** | Her model `< 20.0 s` (CPU) | `< 20.0 s` |
| Ek kenar durumları (2 test) | PASS | `GP (N=20 < m=64) → m=20`; `DeepEnsemble (S=7 != M=5)` döngüsel tekrar (`s[5]==s[0], s[6]==s[1]`) | Spec §3.2 ve §3.3 kenar koşulları | Tam eşitlik |
| Mevcut M0 testleri (19 test) | PASS | `test_common.py` (6), `test_metrics.py` (13) yeşil | Regresyon yok | — |

### 10 Tohumluk Sentetik Kalibrasyon Raporu (`scripts/m3_synthetic_report.py --config configs/models.yaml`)

- **Problem:** `d = 2, K = 3, sep = 2.0`, `n_train = 2000`, `n_val = 1000` (yalnızca sıcaklık ölçekleme için ayrı doğrulama kümesi), `n_test = 20 000`, `seeds = [0..9]`, `n_bins = 15`.
- **CSV çıktıları:** `results/m3/synthetic_metrics.csv` (özet), `results/m3/synthetic_metrics_per_seed.csv` (tohum bazlı).
- **Güvenilirlik diyagramı:** `results/figures/m3_reliability_synthetic.png` (başlıkta `"synthetic data"` yer alır; `benthic.viz.plot_reliability_diagram` ile 10 tohum birleştirilerek `N = 200 000` üzerinde çizilmiştir).
- **Toplam çalışma süresi (10 tohum, CPU):** `232.93 s`.

| Model | Accuracy | Macro F1 | NLL | Brier | ECE | Temp (`T`) |
|---|---|---|---|---|---|---|
| `bayes_optimal` | `0.9263 ± 0.0016` | `0.9263 ± 0.0016` | `0.1953 ± 0.0055` | `0.1087 ± 0.0029` | `0.0040 ± 0.0009` | — |
| `logistic` | `0.9258 ± 0.0020` | `0.9258 ± 0.0020` | `0.1968 ± 0.0058` | `0.1092 ± 0.0031` | `0.0074 ± 0.0024` | — |
| `logistic_temp_scaled` | `0.9258 ± 0.0020` | `0.9258 ± 0.0020` | `0.1966 ± 0.0058` | `0.1092 ± 0.0030` | `0.0062 ± 0.0034` | `0.947 ± 0.089` |
| `ensemble` | `0.9242 ± 0.0021` | `0.9242 ± 0.0021` | `0.2020 ± 0.0076` | `0.1116 ± 0.0037` | `0.0059 ± 0.0023` | — |
| `ensemble_temp_scaled` | `0.9242 ± 0.0021` | `0.9242 ± 0.0021` | `0.2023 ± 0.0076` | `0.1117 ± 0.0036` | `0.0071 ± 0.0034` | `1.023 ± 0.096` |
| `sparse_gp` | `0.9251 ± 0.0020` | `0.9251 ± 0.0020` | `0.2001 ± 0.0072` | `0.1106 ± 0.0036` | `0.0062 ± 0.0022` | — |

### Hiperparametreler (`configs/models.yaml`) ve Mimari Kararlar

- **`LogisticBaseline`:** `C = 1.0`, `max_iter = 500`, `solver = "lbfgs"`, `missing_class_alpha = 1.0`, `batch_size = 8192`.
  - *Eksik sınıf davranışı:* `sklearn.LogisticRegression` yalnızca eğitimde görülen `present_classes` için sütun döndürür (ve tek sınıf varken hata verir). Eksik `m` sınıf olduğunda her eksik sınıfa simetrik Laplace/Dirichlet yumuşatması `p_miss = alpha / (N + K * alpha)` atanır ve görülen sınıf olasılıkları `(1 - m * p_miss)` ile ölçeklenerek tam `K` sütuna yerleştirilir. Tek sınıf durumunda `sklearn.fit` çağrılmadan görülen sınıfa `1 - (K - 1) * p_miss`, diğerlerine `p_miss` verilir. Tüm `K` sınıf eğitimde mevcutsa yumuşatma uygulanmaz (`m = 0`), ham lojistik olasılıklar korunur.
- **`DeepEnsemble`:** `n_members = 5`, `hidden_dims = [64, 64]` (ReLU), `epochs = 120`, `lr = 1e-2`, `weight_decay = 0.5`, `train_batch_size = 128`, `batch_size = 8192`, `device = "cpu"`.
  - *MAP ağırlık öncülü:* `AdamW` yerine `Adam` ile açık Bayesçi MAP L2 cezası `(weight_decay / N) * sum(||W||_2^2)` uygulandı. Böylece düzenlileştirme gücü veri sayısı `N` ile ters orantılı ölçeklenir (lojistik regresyonun `1/(2CN)` ve GP'nin `KL/N` terimine paralel); `n = 30` gibi küçük IPP adımlarında aşırı güvenli logit patlaması önlenir (`H(30) = 0.3111 > H(2000) = 0.1973`).
  - *Eksik sınıf davranışı:* Tüm `K` çıktı lojiti eğitilir; görülmeyen sınıf lojiti negatif gradyanla bastırılır ancak MAP L2 öncülü lojitleri sonlu tuttuğu için olasılık doğal olarak küçük ama kesin pozitif kalır.
  - *`S != M` davranışı:* `predict_proba_samples(X, n_samples)` içinde `n_samples != n_members` ise üyeler döngüsel olarak tekrarlanır (`member[s % M]`).
  - *Sıcaklık ölçekleme lojitleri:* `predict_logits(X) = log(clip(predict_proba(X), 1e-12, 1.0))` tanımlandı; böylece `T = 1` topluluk ortalama olasılığını birebir korur.
- **`SparseGPClassifier`:** `n_inducing = 64` (`N < m` ise `m = N`), `epochs = 150`, `lr = 0.05`, `train_batch_size = 256`, `n_mc_samples = 64`, `num_likelihood_samples = 16`, `learn_inducing_locations = true`, `kmeans_n_init = 3`, `batch_size = 8192`, `device = "cpu"`.
  - *Kullanılan GPyTorch sınıfları ve nedenleri:*
    - `gpytorch.models.ApproximateGP`: İndükleme noktalarıyla ölçeklenebilir değişimsel çıkarım taban sınıfı (Hensman et al. 2015).
    - `gpytorch.variational.CholeskyVariationalDistribution(num_inducing_points=m, batch_shape=[K])`: Sınıf başına bağımsız tam kovaryanslı değişimsel dağılım `q(u_k)`.
    - `gpytorch.variational.VariationalStrategy(..., learn_inducing_locations=True)` + `IndependentMultitaskVariationalStrategy(..., num_tasks=K)`: `K` bağımsız gizil GP'yi tek yığınlı (batched) tensör işleminde çalıştırır ve modern `(N, K)` `MultitaskMultivariateNormal` üretir.
    - `gpytorch.means.ConstantMean(batch_shape=[K])` + `ScaleKernel(RBFKernel(ard_num_dims=D, batch_shape=[K]), batch_shape=[K])`: Sınıf başına bağımsız ARD RBF çekirdek ve ölçek parametresi.
    - `_SafeSoftmaxLikelihood(gpytorch.likelihoods.SoftmaxLikelihood)` (`mixing_weights=False`): `W = I` ile doğrudan `Categorical(logits=f)` softmax olabilirliği uygular. GPyTorch 1.15.2'deki `SoftmaxLikelihood.forward` içinde `num_data == num_features` olduğunda eski `(K, N)` düzenini yakalamaya çalışan ve yanlışlıkla transpoze yapan kuralı (`if num_data == self.num_features: transpose`) devre dışı bırakmak için yalnızca `forward` metodu geçersiz kılınmıştır.
    - `gpytorch.mlls.VariationalELBO`: Adam ile optimize edilen değişimsel alt sınır (ELBO).
  - *Eksik sınıf davranışı:* Görülmeyen sınıfın gizil GP'si softmax paydasından negatif gradyan alırken GP öncülüne olan KL terimi ortalamanın `-inf`'e gitmesini engeller; doğal olarak küçük, kesin pozitif olasılık ve OOD'de öncüle dönüş elde edilir.
  - *Parti değişmezliği (T3.6):* Tahminde marjinal gizil momentler (`fast_pred_var()`) üzerine nokta-öncelikli (`(batch_N, S, K)`) NumPy `Generator` akışı kullanıldığından `predict_proba` sonucu `batch_size`'dan bağımsızdır (`max diff = 7.33e-08`).

## 4. Komut çıktıları

### `uv run ruff check .`
```text
All checks passed!
```

### `uv run pytest -q`
```text
............................................                             [100%]
============================== warnings summary ===============================
.venv\Lib\site-packages\torch\jit\_script.py:1488
.venv\Lib\site-packages\torch\jit\_script.py:1488
  C:\Users\reror\Desktop\benthic-ipp-m3\.venv\Lib\site-packages\torch\jit\_script.py:1488: DeprecationWarning: `torch.jit.script` is deprecated. Please switch to `torch.compile` or `torch.export`.
    warnings.warn(

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
44 passed, 2 warnings in 43.61s
```

*(Not: `torch.jit.script` uyarısı `gpytorch 1.15.2` iç aktarımından kaynaklanır; proje kodunda kullanılmamaktadır.)*

## 5. AÇIK SORULAR / varsayımlar

1. **Sınıf ortalamalarının geometrisi (varsayım):** Spec §4 `make_gaussian_classes`'te "sınıf ortalamaları `sep` ölçekli" ifadesi için `d >= 2` durumunda ilk iki koordinatta yarıçapı `sep` olan düzgün `K`-gen (`||mu_k|| = sep`; `d = 1` için `sep` aralıklı simetrik noktalar) seçildi. `d > 2` olduğunda kalan `d - 2` eksen gürültüdür (`N(0, 1)`), bu da T3.7'de (`d = 16`) ARD RBF çekirdeğini gerçekçi biçimde sınar.
2. **`make_ood` tanımı (varsayım):** Spec §4 imzası `make_ood(n, d, shift, seed)` olduğu için (`sep` veya `means` zorunlu argüman değil), varsayılan `base_radius = 2.0` (ve isteğe bağlı `means=` argümanı) ile `S^{d-1}` üzerinde izotropik yönlerde `r = r_max + shift + |N(0, 1)|` yarıçaplı noktalar üretildi. Ters üçgen eşitsizliğiyle her OOD noktası tüm sınıf ortalamalarından kesin olarak `>= shift` standart sapma uzaktadır.
3. **T3.3 lojistik `MI = 0` sayısal toleransı (varsayım):** `LogisticBaseline.predict_proba_samples` birebir özdeş örnekler döndürür; ancak `n_samples = 5` (2'nin kuvveti olmayan sayı) için `mutual_information` içindeki ortalama alma işleminde `1 ULP (~1.1e-16)` kayan nokta yuvarlaması oluşabilmektedir. Bu nedenle T3.3 testinde hem örneklerin birebir eşitliği (`assert_array_equal`) hem de M0 T0.5 toleransı olan `MI < 1e-12` doğrulandı.
4. **Sıcaklık ölçekleme etkisi (gözlem):** Varsayılan sentetik problemde `DeepEnsemble` MAP öncülüyle zaten çok iyi kalibre olduğu için (`ECE = 0.0059`, `T = 1.023 ± 0.096`), `n_val = 1000` doğrulama kümesiyle tek skaler sıcaklık uydurma istatistiksel gürültü nedeniyle ortalama test ECE'sini hafifçe oynatabilmektedir (`0.0059 → 0.0071`; 10 tohum birleştirilmiş diyagramda ise `0.0016 → 0.0013`). Aşırı güvenli lojitlerde (T3.4, `3x`) sıcaklık ölçekleme beklendiği gibi `T = 2.9681` bulup ECE'yi `0.0537 → 0.0034` düşürmektedir.
5. **Arayüz (`base.py`) hakkında açık soru:** Yok. `ProbClassifier` protokolüne dokunulmadı; sıcaklık ölçekleme için `LogisticBaseline` ve `DeepEnsemble` sınıflarına ek olarak `predict_logits(X)` metodu eklendi. M5'te protokol düzeyinde `predict_logits` gerekip gerekmeyeceği denetimde değerlendirilebilir.

## 6. Bir sonraki adım önerisi

1. Claude Code denetimi (testlerin ve `m3_synthetic_report.py` çıktılarının yeniden üretilmesi) ve Emre onayı sonrası `antigravity/m3-prob-classifier` dalının `main`'e birleştirilmesi ve `docs/ROADMAP.md` içinde M3 durumunun güncellenmesi.
2. M2 (öznitelikler) ve M4 (IPP benzetimi) tamamlandığında, M5'te `LogisticBaseline`, `DeepEnsemble` ve `SparseGPClassifier` modellerinin gerçek USGS batimetri/backscatter öznitelikleri ve AUV IPP döngüsü ile bağlanması.
