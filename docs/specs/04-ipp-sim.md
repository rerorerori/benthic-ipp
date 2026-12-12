# M4 — Bilgi-güdümlü yol planlama (IPP) benzetimi

## 1. Amaç
Bir AUV, akustik öznitelik haritasının tamamını bilir ama sınıf etiketini yalnızca **kamerasıyla geçtiği hücrelerde** görür
(yerinde gözlem vekili; ROADMAP "Açık kararlar"). Sınırlı yol bütçesiyle hangi stratejinin haritayı en hızlı ve
**en iyi kalibre** ettiğini ölçmek için benzetim altyapısı.

Bu görev **sentetik dünya** ile yapılır. Gerçek dünya (M1b rasterleri + M2 öznitelikleri) ve M3 modelleri M5'te bağlanır;
bağlantı noktası `ProbClassifier` arayüzü (`src/benthic/models/base.py`) ve `World` veri yapısıdır.

## 2. Dünya (`src/benthic/ipp/world.py`)
- `World`: `labels (H,W) int` (ignore = −1), `features (H,W,D) float`, `cell_m` (hücre kenarı, m), `valid (H,W) bool`.
  Koordinatlar: hücre `(r, c)` merkezi `((c+0.5)·cell_m, (r+0.5)·cell_m)`; x sütun yönünde, y **satır yönünde** (aşağı doğru artar; raster düzeni). Belgelenir.
- `make_synthetic_world(H, W, K, D, corr_len_m, class_props, feature_noise, cell_m, seed)`:
  1. Gauss rastgele alanı (FFT ile, Gauss kovaryans, korelasyon uzunluğu `corr_len_m`) → kuantillerle `K` sınıfa eşiklenir,
     sınıf oranları `class_props`.
  2. Öznitelikler: sınıfa bağlı ortalama + ayrı bir düzgün (korelasyonlu) gürültü alanı + beyaz gürültü (`feature_noise`).
     Öznitelikler bilgilidir ama kusursuz değildir (Bayes doğruluğu < 1).
- Gerçek dünya için `World.from_rasters(...)` imzası yazılır, gövdesi `NotImplementedError` (M5).

## 3. Araç ve gözlem (`src/benthic/ipp/vehicle.py`)
- Durum: konum (m), kalan bütçe `budget_m`. Hareket: doğrusal parçalar; dönüş kısıtı yok (raporda sınırlılık olarak yazılır).
- Gözlem: bir parça boyunca, merkezi parçaya `obs_radius_m`'den yakın olan hücrelerin etiketi açığa çıkar
  (varsayılan `obs_radius_m = cell_m / 2` → izin geçtiği hücreler). İsteğe bağlı etiket gürültüsü `obs_flip_prob` (varsayılan 0).
- Bütçe bitince son parça kesilir; toplam yol `≤ budget_m` (eşitlik toleransı 1e-9).
- Araç dünya sınırları dışına çıkamaz; aday noktalar sınır içine kırpılır.

## 4. Stratejiler (`src/benthic/ipp/strategies.py`)
Hepsi aynı imza: `next_waypoint(state, world, belief) -> (x, y)`; `belief` = mevcut modelin hücre başına olasılıkları ve örnekleri.
Ortak aday kümesi: mevcut konum etrafında `step_m` yarıçaplı çemberde `n_candidates` eşit açılı nokta (sınır içine kırpılır).
Bir adayın faydası = parça boyunca **henüz gözlenmemiş** hücrelerin faydası toplamı / parça uzunluğu.
1. **`lawnmower`**: başlangıca en yakın köşeden, `lane_spacing_m` aralıklı şerit tarama (belief kullanmaz).
2. **`random`**: aday kümesinden düzgün rastgele (tohumlu).
3. **`entropy_greedy`**: fayda = prediktif entropi `H[p̄]`.
4. **`bald_greedy`**: fayda = karşılıklı bilgi `H[p̄] − E_s H[p_s]`. # Houlsby et al. 2011; Shields et al. 2020, Sec. III-B
5. **`thesis_hybrid`** (yazarın tezindeki planlayıcının uyarlaması): her `replan_m` metrede bir global hedef seçilir:
   dünya `goal_block_m` karelere bölünür, hedef = `mean_entropy(kare) · exp(−mesafe / goal_len_m)` en büyük kare merkezi.
   Yerel adım: adaylar arasından `0.85 · ilerleme_normalize + 0.15 · yerel_entropi_normalize` en büyük olan.
   (İlerleme = hedefe uzaklıktaki azalma / `step_m`; yerel entropi aday faydası / aday kümesindeki en büyük fayda.)

   Uygulama notu (M4 denetimi): Kare entropisi yalnızca gözlenmemiş geçerli hücreler üzerinden hesaplanır (toplam entropi / geçerli hücre sayısı).
   Araç hedef kare merkezine `step_m`'den yakın gelince kare ziyaret edildi sayılır ve yeni global hedef seçilir; tüm kareler ziyaret edilince küme sıfırlanır.
   Bu kural, aynı kareyi tekrar tekrar seçip merkez etrafında salınmayı önler.
Entropi ve MI M0 `predictive_entropy` / `mutual_information` ile hesaplanır.

## 5. Döngü (`src/benthic/ipp/loop.py`)
1. **Başlangıç:** tüm stratejiler aynı tohumla aynı başlangıç noktasından ve aynı ilk düz transektten (`init_transect_m`) başlar
   → aynı ilk etiketler.
2. Her parçadan sonra gözlenen hücreler eğitim kümesine eklenir (tekrarsız). Her `refit_every_m` metrede model **sıfırdan** `fit` edilir
   ve tüm geçerli hücreler için `predict_proba_samples(S)` yapılır (partili).
3. **Değerlendirme** (her yeniden eğitimde): gerçek etiketlere karşı doğruluk, makro F1, NLL, Brier, ECE —
   (a) tüm geçerli hücrelerde, (b) yalnızca gözlenmemiş hücrelerde. Ayrıca gözlenen hücre sayısı ve sınıf dağılımı.
4. Bütçe bitince durur. Çıktı (`results/ipp/<deney>/<strateji>_seed<k>/`): `curve.csv` (sütunlar: `dist_m, n_obs, acc, macro_f1, nll,
   brier, ece, acc_unobs, nll_unobs, ...`), `trajectory.npz` (waypoint'ler, gözlenen hücreler), `config.yaml` kopyası.
   Var olan çıktı varsa koşu atlanır (kaldığı yerden devam).

## 6. Yer tutucu model (yalnızca M4 içinde)
M3 paralel geliştirildiği için M4 testleri ve demo `src/benthic/ipp/reference_model.py` kullanır:
`BootstrapLogistic` — `B` (varsayılan 8) bootstrap örneklemiyle eğitilmiş scikit-learn lojistik regresyonlar; örnekler = üye olasılıkları;
`ProbClassifier` arayüzüne uyar, eksik sınıflarda `K` sütun döndürür. Belgesinde "M5'te M3 modelleriyle değiştirilir" yazar.

## 7. Kabul ölçütleri (`tests/test_ipp_*.py`, CPU, toplam < 2 dk)
- **T4.1 Şerit tarama:** yeterli bütçeyle `H×W` dünyada her hücre gözlenir; şeritler arası mesafe `lane_spacing_m`; yol ≤ bütçe.
- **T4.2 Bütçe:** beş stratejide de toplam yol ≤ bütçe (1e-9) ve bütçenin son parçası kesilerek tam kullanılır (fark < `step_m`).
- **T4.3 Gözlem geometrisi:** elle hesaplanmış birkaç parça (yatay, dikey, 45°, hücre köşesinden geçen) için açığa çıkan hücre kümesi
  analitik beklentiyle aynı.
- **T4.4 Tekrarlanabilirlik:** aynı tohum → aynı yol ve aynı eğri; farklı tohum → farklı (random stratejide).
- **T4.5 Sentetik dünya:** sınıf oranları `class_props`'a ±0.01; öznitelikler bilgili (lojistik doğruluk > `1/K + 0.2`) ama kusursuz değil (< 0.99);
  daha büyük `corr_len_m` daha büyük ortalama yama boyu verir.
- **T4.6 Fayda yönelimi:** sabit olasılık döndüren sahte bir belief ile (belirsizlik yalnızca dünyanın doğu yarısında)
  `entropy_greedy` ve `bald_greedy`'nin ilk adımı doğuya gider; `thesis_hybrid`'in global hedefi doğu yarısındadır.
- **T4.7 Sınırlar:** hiçbir waypoint dünya dışında değil; gözlenen hücreler `valid` içinde.
- **T4.8 Uçtan uca:** 64×64 dünyada 5 strateji × 2 tohum < 60 s; `curve.csv` belirtilen sütunlarla ve monoton artan `dist_m`, `n_obs` ile.

## 8. Demo
`scripts/ipp_synthetic_demo.py --config configs/ipp_synthetic.yaml`: 128×128 sentetik dünya, 5 strateji × 3 tohum,
`results/figures/m4_synthetic_demo.png`: (a) gerçek harita + her stratejinin yolu (tohum 0), (b) doğruluk ve NLL'in kat edilen yola göre
eğrileri (ortalama ± std). Başlıkta **"synthetic world"** yazar. İstatistiksel karşılaştırma yapılmaz (M5).

## M5 için not
Adil karşılaştırma için lawnmower'ın `lane_spacing_m` değeri bütçeye göre seçilir: şerit tarama verilen `budget_m` ile çalışma alanının tamamını bir kez kaplamalıdır
(yaklaşık `lane_spacing_m = alan / budget_m`). Sabit aralık, şerit taramayı alanın bir köşesine hapseder ve karşılaştırmayı bozar.

## 9. Kapsam dışı
Gerçek veri bağlantısı, M3 modelleri, Wilcoxon/istatistik (M5), çoklu AUV, akıntı ve dönüş dinamiği.
