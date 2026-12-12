# M5 — Gerçek veride IPP deneyleri

Durum: Claude Code tarafından yazıldı (2026-12-12). Kod: Antigravity (AG-08). Deney tasarımı ve istatistik: Claude Code.
Bu belge deneyden **önce** yazılmıştır; birincil hipotezler, metrikler ve testler sonuçlar görülmeden sabitlenir (§7).
Pilot dışında hiçbir hiperparametre, pencere veya metrik sonuçlara bakılarak değiştirilmez; değiştirilirse raporda "sapma" olarak yazılır.

## 1. Soru
Sınırlı yol bütçesiyle hareket eden ve etiketi yalnızca kamerasının geçtiği hücrelerde gören bir AUV için,
belirsizlik-güdümlü stratejiler (entropy_greedy, bald_greedy, thesis_hybrid) aynı bütçeyle alanı **eşit kaplayan** şerit taramaya göre
olasılıksal habitat haritasını daha iyi (daha düşük NLL) ve daha iyi kalibre (ECE) eder mi? Bu fark bölge dışında (Bodega Head) da görülür mü?

Kapsam notu: model her görevde **sıfırdan, yalnızca o görevde toplanan etiketlerle** eğitilir (önceden eğitilmiş bileşen yok).
Bu yüzden M2'deki bölgeler arası aktarım sorunu burada doğrudan ortaya çıkmaz; "iki bölge" burada iki farklı deniz tabanında tekrar anlamına gelir.

## 2. Dünya: görev pencereleri (`World.from_rasters`)
- Görev alanı = blok içinde **1 km × 1 km** pencere (5 m'de 200 × 200 hücre). Gerekçe: tipik bir REMUS-100 sınıfı görevin birkaç km'lik
  yol bütçesiyle anlamlı kaplama oranı (bkz. §4).
- `World.from_rasters(block_dir, window=(row0, col0, h, w), feature_bands=[...], n_classes=3)` (M4'teki imza bu biçimde güncellenir; eski
  imza kullanılmıyorsa değiştirilebilir):
  - `features` = `features.tif`'ten **ada göre** seçilen bantlar (`features_meta.json` `band_names`); `label` = `label.tif` (nodata 255 → −1);
  - `valid` = `feat_valid & (label != 255)`;
  - **`label.tif` ve `bs_source.tif` asla öznitelik değildir**; `ssl_*.tif` M5'te kullanılmaz (M2b negatif sonucu).
- Öznitelik seti: **H** (M2a, 17 bant). Mutlak derinlik dahil; görev içi eğitimde derinlik aralığı aynı pencereden geldiği için M2b'deki
  bölgeler arası derinlik kayması sorunu burada geçerli değildir. (Ablasyon "Hb" yalnızca zaman kalırsa, §9.)
- **Pencere seçimi** (`scripts/m5_select_windows.py`, deterministik, `window_seed`):
  1. Aday pencereler: blok üzerinde 100 hücre (500 m) adımlı ızgara.
  2. Ölçüt: geçerli oran ≥ 0.90 ve geçerli hücrelerde her sınıfın payı ≥ 0.05.
  3. Uygun adaylar `window_seed` ile karıştırılır; sırayla, öncekilerle **çakışmayan** ilk pencereler alınır.
  4. Half Moon Bay: önce **2 pilot** penceresi, sonra **10 değerlendirme** penceresi. Bodega Head: **10 değerlendirme** penceresi (pilot yok).
  - Fizibilite (Claude Code, 2026-12-12): ölçütü sağlayan çakışmayan pencere sayısı HMB'de ≈60, Bodega Head'de ≈41; 12 ve 10 rahat sığar.
  - Çıktı: `results/m5/windows.csv` (`block, role{pilot,eval}, window_id, row0, col0, h, w, valid_frac, p0, p1, p2, n_video`).
  - `n_video` = pencereye düşen video gözlem noktası sayısı (yalnızca bilgi; seçimde kullanılmaz).

## 3. Modeller (M3, `ProbClassifier`)
- **Birincil: `SparseGPClassifier`** (M3 sentetik deneyinde dağılım dışı karşılıklı bilgi oranı en yüksek model; BALD için epistemik belirsizlik gerekir).
- **İkincil: `DeepEnsemble`.** `BootstrapLogistic` (M4 yer tutucusu) M5'te kullanılmaz.
- Hiperparametreler `configs/m5.yaml`'da sabittir; yalnızca **pilot** (§6) ile, **lawnmower** stratejisi altında seçilir
  (seçimin uyarlanabilir stratejileri kayırmaması için). Pilot ızgarası:
  GP `n_inducing ∈ {64, 128}`; ensemble `weight_decay ∈ {5, 20, 50}` (M2b'de 5.0 ızgaranın üst ucunda seçildi).
- Her yeniden eğitim **sıfırdan** ve aynı model tohumuyla yapılır. Eğitimde görülmeyen sınıflar M3'teki gibi ele alınır (K sütun).
- Planlama için örnek sayısı `n_samples` (S) = 16. CPU'da her süreçte torch iş parçacığı sayısı `torch_threads` ile sınırlanır (paralel koşu için).

## 4. Görev, bütçe ve stratejiler
- Stratejiler: M4'teki beş strateji, kod değişikliği olmadan (yalnızca §4'teki şerit aralığı yardımcı fonksiyonu eklenir).
- **Başlangıç:** her `(pencere, tohum)` için başlangıç noktası ve `init_transect_m = 200` m'lik ilk düz transekt tohumla belirlenir ve **beş stratejide
  aynıdır** (M4 kuralı). Transekt bütçeden düşer.
- **Bütçeler:** `B ∈ {4000, 5500, 8000}` m. `refit_every_m = 500`; bütçeler bunun katıdır. (Sonuç öncesi düzeltme: 1 km × 1 km pencerede 2 şeritli tam tarama + başlangıç köşesine geçiş en az ~3100–3700 m gerektirdiğinden en küçük bütçe 4000 m seçildi.)
- **Bütçeye göre şerit aralığı (adil karşılaştırma):** her `B` için lawnmower ayrı koşulur. Şerit aralığı, transekt sonundaki konumdan
  başlayarak planlanan **tam** şerit yolunun (başlangıç köşesine geçiş dahil) kalan bütçeye sığdığı **en küçük** aralıktır
  (ikili arama, tolerans 1 m). Fonksiyon: `budget_matched_lane_spacing(world, start_xy, remaining_m) -> float` (`strategies.py`).
  Hesaplanan değerler (`200 × 200`, 5 m, 200 m transekt + köşeye geçiş dahil): `4000 m` → 2 şerit (aralık ≈ 995.1 m),
  `5500 m` → 3–4 şerit (aralık ≈ 332.5–497.6 m), `8000 m` → 6 şerit (aralık ≈ 199.3 m).
- **Uyarlanabilir stratejiler** bütçeden habersizdir (miyop). Bu yüzden her `(pencere, tohum)` için **bir kez** `B_max = 8000` ile koşulur ve
  4000 / 5500 m'deki değerler aynı eğriden okunur. Bunun doğruluğu T5.5 ile güvenceye alınır.
- **Döngü değişikliği (gerekli, `loop.py`):** M4 döngüsü yeniden eğitimi eşiği **geçen** adımdan sonra yapıyor ve sayacı sıfırlıyor
  (eğitim noktaları kayıyor: 512, 1037, …). M5 için yeniden eğitim ve değerlendirme **tam olarak** `k · refit_every_m` mesafesinde yapılır:
  eşiği geçen parça eşikte bölünür, araç eşik noktasında gözlemleri işler, model yeniden eğitilir, sonra aynı waypoint'e devam eder
  (strateji kararı değişmez; yeni belief yalnızca bir sonraki kararda kullanılır). Böylece `B` bütçeli bir koşu, `B_max` koşusunun
  `dist ≤ B` önekiyle **birebir aynıdır**. Bu davranış `exact_refit: true` bayrağıyla açılır; varsayılan `false` (M4 testleri ve demo değişmez).
- Planlayıcı parametreleri (1 km pencereye ölçeklenmiş, sonuçtan önce sabit): `step_m = 25`, `n_candidates = 16`, `replan_m = 300`,
  `goal_block_m = 200`, `goal_len_m = 400`, `obs_radius_m = 2.5`, `obs_flip_prob = 0`.
- Koşu sayısı (model başına): 2 bölge × 10 pencere × 3 tohum × (4 uyarlanabilir + 3 lawnmower) = **420**.
  Ölçüm (Claude Code, gerçek pencere, CPU): GP fit 300 etiket ≈ 4 s, 1600 etiket ≈ 11 s; tahmin < 0.2 s. 16 yeniden eğitimle koşu başı ≈ 2 dk
  → sıralı ≈ 14 saat; **4 paralel süreçle ≈ 3.5–4 saat**. Süre pilotta yeniden ölçülür (§6).

## 5. Metrikler
Her yeniden eğitimde (M4 `curve.csv`): acc, makro F1, NLL, Brier, ECE — (a) pencerenin **tüm geçerli hücrelerinde**, (b) gözlenmemiş hücrelerde.
- **Birincil metrik: NLL, (a) tüm geçerli hücreler, bütçe `B`'de.** Gerekçe: tüm stratejiler için değerlendirme kümesi aynı (eşleştirme temiz);
  gözlenen hücreler < %5 olduğundan ezberleme etkisi ihmal edilebilir. (b) ikincil olarak raporlanır.
- İkincil: acc, makro F1, ECE (a ve b); gözlenen hücre sayısı ve sınıf dağılımı; NLL–mesafe eğrisinin altındaki alan (0 → `B_max`).
- **Bağımsız video kontrolü (yalnızca betimsel):** `B_max`'taki son haritada pencerelere düşen video noktalarında 3 sınıflı ve "kaya mı, değil mi"
  doğruluğu; tüm pencereler birleştirilerek, strateji başına. Nokta sayısı az olacağı için test yapılmaz.

## 6. Pilot (yalnızca HMB'nin 2 pilot penceresi)
1. Süre ölçümü: GP ve ensemble ile birer lawnmower + bald_greedy koşusu (`B_max`), koşu süresi ve yeniden eğitim süresi.
2. Hiperparametre: §3 ızgarası, **yalnızca lawnmower `B = 8000`**, 3 tohum, birincil metrik NLL (a). En iyi değer `configs/m5.yaml`'a yazılır.
3. Pilot sonuçları raporda ayrı bir bölümde verilir ve **değerlendirmeye karışmaz**. Pilot pencereleri değerlendirmede kullanılmaz (T5.2).

## 7. Önceden kayıtlı hipotezler ve istatistik
**Eşleştirme ve bağımsızlık:** analiz birimi **pencere**dir. Her pencere için 3 tohumun ortalaması alınır (tohumlar başlangıç noktası ve model
başlatmasındaki değişkenliği ortalar); testler pencere düzeyindeki ortalamalar üzerinde yapılır (bölge başına n = 10).
Aynı pencerenin tohumları bağımsız sayılmaz.

**Birincil aile (GP, NLL (a)):** her uyarlanabilir strateji `s ∈ {entropy_greedy, bald_greedy, thesis_hybrid, random}` için,
her bütçe `B ∈ {3000, 5000, 8000}` ve her bölge için `Δ = NLL(s) − NLL(lawnmower)`; iki yönlü Wilcoxon işaretli sıra testi (exact).
Aile = 4 × 3 × 2 = **24 test, Holm düzeltmesi**. Raporlanan: ortalama Δ, medyan Δ, pencere bazında Δ'nın %95 bootstrap güven aralığı
(10 000 yeniden örnekleme, tohumlu), `p_raw`, `p_holm`, kaç pencerede `Δ < 0` olduğu.
- Not: n = 10'da en küçük iki yönlü exact p = 0.00195; 24 testlik Holm'da en küçük düzeltilmiş p ≈ 0.047. Yani en güçlü etki bile ancak sınırda anlamlı
  çıkabilir; bu tasarımın bilinen gücüdür ve raporda yazılır.

**İkincil (ayrı Holm aileleri, betimsel ağırlıklı):**
- GP: thesis_hybrid vs bald_greedy ve bald_greedy vs entropy_greedy (NLL (a), 3 bütçe × 2 bölge).
- GP: ECE (a) ve acc (a) için birincil karşılaştırmaların aynısı.
- Ensemble: birincil karşılaştırmaların aynısı (koşulduysa, §9).

**Önceden yazılmış yorum kuralları:**
- "X daha iyi" yalnızca `p_holm < 0.05` ise yazılır; aksi halde "fark gösterilemedi" yazılır (yön ve pencere sayısı ile).
- Lawnmower bazı bütçelerde kazanırsa bu da bir sonuçtur; özellikle yüksek bütçede eşit kaplamanın avantajı beklenebilir.
- Etiketler (SeafloorCharacter) akustik girdilerden türetilmiştir; "harita doğruluğu" gerçek deniz tabanı doğruluğu değildir. Video kontrolü bu yüzden ayrıca verilir.

## 8. Kabul ölçütleri (`tests/test_m5_*.py`; birim testleri CPU, toplam < 2 dk; gerçek veri testleri `@pytest.mark.data`)
- **T5.1 `from_rasters`:** rastgele 20 hücrede değerler `rasterio` ile doğrudan okunanla aynı (seçili bantlar, ada göre); nodata etiket → −1 ve `valid = False`;
  istenen bant adı yoksa açık hata; öznitelik bant adları arasında `label` / `bs_source` yok. (`@pytest.mark.data`, küçük pencere.)
- **T5.2 Pencere seçimi:** aynı `window_seed` → aynı pencereler; pencereler çakışmıyor; ölçütler sağlanıyor; pilot ve değerlendirme kümeleri ayrık.
  Ölçüt mantığı küçük sentetik bir raster üzerinde elle hesaplanan beklentiyle test edilir; gerçek veride yalnızca özellikler doğrulanır.
- **T5.3 Bütçeye göre şerit aralığı:** sentetik 200 × 200 dünyada her `B` için planlanan tam şerit yolu ≤ kalan bütçe; aralık 0.95 ile çarpılınca
  yol bütçeyi aşar (en küçük aralık); son şerit pencerenin karşı kenarına ulaşır (kaplama).
- **T5.4 Model fabrikası:** `make_model(cfg, seed)` GP ve ensemble için `ProbClassifier`'a uyar; tek sınıflı eğitim kümesinde `(N, 3)` döndürür.
- **T5.5 İç içe bütçe:** küçük sentetik dünyada (`exact_refit: true`) her uyarlanabilir strateji için `B_max` koşusunun `dist_m = B` satırı, aynı tohumla
  ayrıca `B` bütçesiyle yapılan koşunun son satırıyla aynıdır (metrikler 1e-9, o ana kadar gözlenen hücre kümesi birebir); `dist_m` değerleri tam
  olarak `k · refit_every_m` (1e-9). Bu, §4'teki tek koşu kısayolunun geçerliliğidir. M4 testleri (`exact_refit: false`) değişmeden yeşil kalır.
- **T5.6 İstatistik:** tohum → pencere ortalaması doğru; Wilcoxon `scipy.stats.wilcoxon(..., method="exact")` ile elle kurulmuş bir örnekte bilinen p;
  Holm bilinen bir örnekte doğru; bootstrap güven aralığı tohumla tekrarlanabilir.
- **T5.7 Sızıntı:** gerçek küçük bir pencerede, gözlenmemiş hücrelerin etiketleri karıştırılınca entropy_greedy, bald_greedy ve thesis_hybrid'in
  ilk 3 yeniden eğitime kadarki yolu değişmez (`@pytest.mark.data`).
- **T5.8 Uçtan uca:** 60 × 60'lık kırpılmış gerçek pencerede 2 strateji × 1 tohum, GP, `B = 1000`, < 90 s; `curve.csv` sütunları ve monoton `dist_m`
  (`@pytest.mark.data`).

## 9. Kapsam, öncelik ve kesme sırası
Toplam hesaplama hedefi ≤ 12 saat (4 paralel süreç). Pilot süre ölçümü bunu aşacağını gösterirse, **sırayla** kesilir:
1. Hb ablasyonu (zaten isteğe bağlı) — koşulmaz.
2. Ensemble: yalnızca `B = 8000`, lawnmower + 4 uyarlanabilir, 3 tohum.
3. Ensemble tamamen kaldırılır (M6'da "gelecek çalışma").
4. Tohum sayısı 3 → 2 (pencere sayısı **asla** 10'un altına inmez; analiz birimi pencere).
Birincil aile (GP, 24 test) hiçbir koşulda kesilmez.

## 10. Çıktılar
- `results/m5/windows.csv`, `results/m5/pilot/…`, `results/m5/runs/<model>/<block>/<window_id>/<strategy>_B<budget>_seed<k>/curve.csv` (lawnmower) ve
  `<strategy>_seed<k>/curve.csv` (uyarlanabilir, `B_max`), `results/m5/summary.csv` (pencere × strateji × bütçe × metrik),
  `results/m5/stats_primary.csv`, `results/m5/stats_secondary.csv`, `results/m5/video.csv`.
- Şekiller (`results/figures/`):
  - `m5_trajectories.png`: her bölgeden bir pencerede etiket haritası + beş stratejinin `B = 8000` yolu (tohum 0) + GP'nin son belirsizlik haritası.
  - `m5_curves.png`: NLL (a) ve ECE (a)'nın kat edilen yola göre eğrileri, pencere ortalaması ± %95 GA; lawnmower'ın üç bütçesi ayrı nokta olarak.
  - `m5_paired.png`: her bütçe ve bölge için pencere bazında Δ NLL (uyarlanabilir − lawnmower), noktalar + medyan.
- Rapor: `docs/reports/antigravity-m5-experiments.md` (AG-00 formatı; pilot, birincil tablo, ikincil tablolar, video tablosu, süreler, sapmalar).

## 11. Kapsam dışı
Dönüş dinamiği ve akıntı; gözlem gürültüsü duyarlılığı; çoklu AUV; önceden eğitilmiş (bölgeler arası) model; SSL öznitelikleri;
sıcaklık ölçekleme (görev içinde ayrı doğrulama etiketi yok).
