# M5c — Harita geneli varyans azaltımı (IBV'den esinlenen planlayıcı)

Durum: Claude Code tarafından yazıldı (2026-12-12). Kod: Antigravity (AG-11). Deney tasarımı ve istatistik: Claude Code.
Bu belge M5c sonuçlarından **önce** yazılmıştır. Hipotezler §7'de sabitlenir. Sonuçlara bakılarak yapılan her değişiklik "SAPMA" olarak raporlanır.
Ön koşullar: M5 tam koşusu bitmiş (`results/m5/` GP koşuları) ve AG-10 kodu (spec 05b) commit edilmiş. M5c, `antigravity/m5b-calibration`
dalının üstüne kurulur; çünkü ikisi de `loop.py` ve `strategies.py`'ye ek yapar.
Bu çalışma **keşifseldir**: M5 ve M5b'nin birincil sonuçlarını değiştirmez, ayrı bir Holm ailesiyle raporlanır.

## 1. Soru ve gerekçe
M5'teki uyarlanabilir stratejiler hücre başına belirsizliği (entropi, BALD) toplar. Hücre başına ölçüt, bir gözlemin **haritanın geri kalanına**
etkisini hesaba katmaz. Bu, M5 pilotunda görülen miyopik davranışın (BALD'ın ilk 3.5 km boyunca pencerenin bir yarısında kalması) olası bir nedenidir.
Anyosa, Eidsvik ve Pizarro (2023, *Computational Statistics & Data Analysis* 179:107643) bentik habitat haritalamada örnekleme tasarımını,
uzamsal lojistik modelde **integrated Bernoulli variance** (IBV, haritanın toplam Bernoulli varyansı) beklenen azalmasıyla seçer.

Soru: aynı GP ile, bir gözlemin **harita genelindeki** beklenen Bernoulli varyansı azalmasını en büyükleyen açgözlü planlayıcı (`ibv_greedy`),
hücre başına belirsizlik toplayan planlayıcılardan ve bütçesi eşlenmiş şerit taramadan daha iyi harita (daha düşük NLL) üretir mi?

Dürüstlük notu: bu, Anyosa ve ark.'ın yönteminin birebir yeniden üretimi **değildir**. Onlar uzamsal lojistik model ve Laplace yaklaşımı kullanır;
biz aynı ölçütü çok sınıflı SVGP'nin gizli kovaryansından delta yöntemiyle yaklaşıklarız (§2). Makalede "IBV'den esinlenen" diye adlandırılır.

## 2. Fayda (utility) tanımı
Model: M3 `SparseGPClassifier`, K = 3 bağımsız gizli SVGP (sınıf başına bir gizli fonksiyon f_k). Her refit'ten sonra:
- R: pencerenin geçerli hücrelerinden **tohumlu** rastgele seçilmiş M = 1024 referans hücresi (`seed`, refit sırası ile türetilir).
- p_jk: referans hücresi j'de sınıf k'nın planlama inancındaki ortalama olasılığı (M5b varsa T_plan = 1; M5c'de her zaman 1).
- Her geçerli aday hücre c ve her k için, değişimsel sonsal (q) altında: `Var_k(c)` ve `Cov_k(c, j)`, j ∈ R.

Hücre faydası:

    u(c) = Σ_k Σ_{j∈R} ( p_jk (1 − p_jk) )² · Cov_k(c, j)² / ( Var_k(c) + τ² )

Türetim (rapora ve makaleye girecek): c'de f_k'ya gürültü varyansı τ² olan sözde Gauss gözlem yapıldığında j'deki gizli varyans
`Cov_k(c,j)² / (Var_k(c) + τ²)` kadar azalır. Bire-karşı-hepsi sigmoid yaklaşımıyla `∂p/∂f ≈ p(1−p)` olduğundan, delta yöntemiyle
p_jk'nın gözleme göre varyansı `(p(1−p))² · Cov²/(Var+τ²)` olur. `E_y[p'(1−p')] = p(1−p) − Var_y(p')` olduğundan bu terim, j'deki
**beklenen Bernoulli varyansı azalmasıdır**. j üzerinden toplam = IBV azalmasının Monte Carlo tahmini (sabit çarpan |valid|/M hariç).

- `τ²` ∈ {0.25, 1, 4}: pilotta seçilir (§5). Seçilen değer sabitlenir.
- Gözlenmiş hücreler için u(c) yine hesaplanır; `segment_utility` zaten yalnızca gözlenmemiş hücreleri toplar.
- Planlayıcı: `_UtilityGreedyBase` ile **aynı** aday üretimi, `segment_utility` (metre başına fayda), eşitlik bozma ve tohum.
  Tek fark fayda haritası: `belief.extras["ibv"]`.

### 2.1 Hesaplama
- Kovaryanslar, `model._model.variational_strategy.base_variational_strategy` (toplu, batch_shape [K]) ile **değişimsel sonsaldan** alınır.
  `gpytorch.settings.fast_pred_var()` **kullanılmaz** (tam kovaryans). Girdi, modelin kendi standardizasyonundan geçer.
- Aday hücreler 1024'lük gruplar halinde işlenir: her grup için [grup ∪ R] üzerinde (K, n, n) kovaryans, gerekli bloklar alınır.
- Hesap float64'te yapılır. Bellek ve süre (40 000 hücre, M = 1024, K = 3) pilotta raporlanır.
- Gerekli erişim için `src/benthic/models/gp.py` **değiştirilmez**; hesap yeni modülde yapılır (`src/benthic/ipp/ibv.py`) ve
  modelin `_model`, `_standardize` üyelerini okur. Model GP değilse açık bir `TypeError` verilir.

### 2.2 Döngüye bağlantı
- `Belief`'e varsayılanı `None` olan isteğe bağlı `extras: dict[str, np.ndarray] | None` alanı eklenir.
- `run_mission`'a varsayılanı `None` olan `belief_hook: Callable[[model, world, belief, refit_index], dict[str, np.ndarray]] | None`
  parametresi eklenir. Her refit'te belief kurulduktan sonra çağrılır, sonucu `belief.extras`'a yazılır.
- Varsayılanlarla davranış ve çıktı bit düzeyinde aynı kalır (T5c.4).
- `make_strategy("ibv_greedy", ...)` eklenir; `belief.extras` içinde `"ibv"` yoksa açık hata verir.

## 3. Dünya, model, görev
M5 ile aynı: `results/m5/windows.csv` (HMB 10 + Bodega Head 10 değerlendirme penceresi), öznitelik seti H, `configs/m5.yaml` görev
parametreleri, tohumlar {0, 1, 2}, `exact_refit: true`. Yalnızca GP (M5 pilotunda seçilen ayarlar). `ibv_greedy` B_max = 8000'de bir kez
koşulur; 4000 ve 5500 değerleri aynı eğriden okunur.
Karşılaştırma koşuları (lawnmower, entropy_greedy, bald_greedy) **M5'ten yeniden kullanılır**; yeniden koşulmaz.

## 4. Metrikler
M5 ile aynı (`nll`, `ece`, `acc`, `nll_unobs`, …; birincil `nll`, tüm geçerli hücrelerde). Ek, betimleyici:
- Yörünge yayılımı: dist ≤ 4000 m'de gözlenen hücrelerin eksen hizalı sınırlayıcı kutu alanı / pencere alanı (M5 analizinde aynı
  tanımla bir kaplama metriği varsa o kod kullanılır) ve 200 m × 200 m ızgarada en az bir gözlem içeren kare sayısı (25 üzerinden).
  Karşılaştırma için aynı metrikler M5'in entropy_greedy, bald_greedy ve lawnmower yörüngelerinden de hesaplanır.
- Refit başına IBV hesap süresi (s).
- Video uyumu (B = 8000 son harita; M5 video kontrol koduyla aynı yöntem).

## 5. Pilot (HMB'nin 2 pilot penceresi, tohum {0, 1, 2}, B = 8000)
- τ² ∈ {0.25, 1, 4}: ortalama son NLL'i en düşük olan seçilir (eşitlikte 1). Seçim yalnızca pilot pencerelerinde yapılır.
- Süre ölçümü ve toplam süre tahmini. Tahmin > 6 saat ise M'yi 512'ye indir ve SAPMA olarak yaz.
- Pilot pencereleri analizde kullanılmaz.

## 6. Koşu sayısı
`ibv_greedy` × 20 pencere × 3 tohum = 60 koşu (B = 8000) + pilot 3 × 2 × 3 = 18 koşu.

## 7. Önceden kayıtlı hipotezler ve istatistik (keşifsel aile C)
Analiz birimi pencere (önce 3 tohumun ortalaması). İki bölge birlikte, n = 20 (gerekçe: spec 05b §8). Eşleştirilmiş kesin iki yönlü Wilcoxon
(`zsplit`), farkların medyanı, pencere düzeyinde bootstrap %95 GA (10 000, tohum 42). Holm, α = 0.05. Pratik eşdeğerlik bandı ±0.01 nat.

**Aile C (9 test), metrik `nll`:** `ibv_greedy` − {lawnmower, entropy_greedy, bald_greedy} × B ∈ {4000, 5500, 8000}.
Bölge bazında sonuçlar betimleyici verilir. `thesis_hybrid` ile karşılaştırma betimleyici olarak tabloya eklenir (test yok).

**Yorum kuralları (önceden):**
- `ibv_greedy`, bald_greedy'den anlamlı daha iyiyse ve yayılım metrikleri daha yüksekse: "harita geneli ölçüt miyopik davranışı azaltır"
  açıklaması öne sürülür (yayılım yalnızca destekleyici kanıttır).
- Lawnmower'a karşı fark yoksa ve GA eşdeğerlik bandındaysa: "bu ölçekte bütçesi eşlenmiş düzenli kaplama, harita geneli bilgi ölçütüne
  yakın bir taban sağlar" denir.
- Sonuçlar "keşifsel" etiketiyle raporlanır; M5'in birincil yorumunu değiştirmez.

## 8. Kabul ölçütleri (`tests/test_m5c_*.py`; birim testleri CPU, toplam < 2 dk; gerçek veri testleri `@pytest.mark.data`)
- **T5c.1**: Fayda formülü, elle hesaplanmış küçük bir örnekte (K = 1 ve K = 2; verilen p, Var, Cov değerleriyle) doğru.
- **T5c.2**: Sentetik veride eğitilmiş küçük bir `SparseGPClassifier` üzerinde, `ibv.py`'nin kullandığı `Var_k(c)` ve `Cov_k(c, j)` değerleri,
  aynı noktaların birleşik değişimsel sonsal kovaryansıyla (gpytorch, tam yoğun matris) atol 1e-6 içinde eşit; gruplamanın (1024'lük)
  sonucu değiştirmediği tek-grup hesapla karşılaştırılarak doğrulanır.
- **T5c.3**: u(c) ≥ 0 her yerde. Referans kümesinden öznitelik uzayında çok uzak bir hücrenin faydası, referans kümesinin içindeki bir hücreninkinden küçük.
- **T5c.4** (data): `belief_hook=None` ve `extras=None` varsayılanlarıyla, M5'te bitmiş 2 GP koşusu yeni kodla bit düzeyinde aynı `curve.csv`'yi verir.
- **T5c.5**: Aynı tohumla `ibv_greedy` yörüngesi tekrarlanabilir; farklı tohumla R değişir.
- **T5c.6**: Ensemble ile `ibv_greedy` istenirse açık `TypeError`; `extras` içinde `"ibv"` yoksa açık `ValueError`.
- M4, M5 ve M5b testleri değişmeden yeşil; `uv run ruff check .` temiz.

## 9. Çıktılar
- `results/m5c/runs/gp/<blok>/<pencere>/ibv_greedy/b8000/s<tohum>/{curve.csv, trajectory.npz, config.yaml}`
- `results/m5c/summary.csv`, `results/m5c/stats_familyC.csv`
- `results/figures/m5c_ibv.png`: (sol) bütçeye göre NLL eğrileri, ibv_greedy ve M5 stratejileri, pencere ortalaması ± GA;
  (sağ) aynı pencere ve tohumda bald_greedy ve ibv_greedy yörüngeleri yan yana (bir HMB, bir Bodega örneği).
- `docs/reports/antigravity-m5c-ibv.md`: pilot, τ² seçimi, süreler, sapmalar, aile C tablosu, yayılım ve video tabloları.

## 10. Kapsam dışı
- Toplu (batch) veya ufuklu (çok adımlı) IBV planlama; yol maliyetli IBV (thesis_hybrid'e IBV eklemek).
- Ensemble veya EDL ile IBV.
- Laplace yaklaşımlı uzamsal lojistik modelin birebir yeniden üretimi.
- IBV'nin sıcaklık koşullarıyla (M5b) birleştirilmesi.
