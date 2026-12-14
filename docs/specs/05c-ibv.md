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

## 11. SAPMA-1 (2026-12-13, M5c sonuçlarından **önce**): düzeltilmiş fayda `ibv_v2` ve `bv_greedy`
Gerekçe: Anyosa vd. 2023 ve Ge vd. 2023 tam metin okundu (`MultiAgentConsensus/research_notes/Literatur PDF okuma/ibv_papers.md`).
§2'deki u(c) üç noktada kaba: (i) softmax'in sınıflar arası terimleri yok, K=3'te sıralamayı değiştirir; (ii) referans hücrenin
kendi gizli varyansıyla sönümleme yok, veriden uzak hücreleri ~2,3× fazla ağırlıklandırır; (iii) τ² sabit, oysa ikili lojistik
doğrusallaştırmada 1/(p(1−p)) ≥ 4. Claude'un sayısal kontrolü (ikili durum): kapalı form = Gauss–Hermite integrali (5 durumda
5 basamak); probit tutarlı birinci dereceden ifade ≤ %5 hata. Aşağıdaki u₁ ağırlığı (lojistik p(1−p) ile) kesin değerin 0,87–1,17 katı
(p ≈ 0,04 kuyruğunda 0,62), §2'deki u₀ ise 1,02–2,74 katı; fark yüksek gizli varyansta büyüyor.
**§2'deki `ibv_greedy` değişmeden koşulur** (ön kayıt korunur). İki strateji eklenir:

### 11.1 `ibv_v2`
    u₁(c) = Σ_{j∈R} min( Σ_l w_jl · Cov_l(c,j)² / (Var_l(c) + τ²_cl) ,  Σ_k p_jk(1−p_jk) )
    w_jl  = p_jl² · [ (1 − p_jl)² + Σ_{k≠l} p_jk² ] / ( 1 + λ² · Var_l(j) ),   λ² = π/8 ≈ 0.3927  (Bishop 2006 s.219; GPML s.45; Murphy 2023 Denk. 15.150)
    τ²_cl = min( 1 / ( p_cl (1 − p_cl) ), 1e4 )        (1/(p(1−p)) ≥ 4 her zaman; alt sınır gereksiz)
- p: §2 ile aynı ortalama olasılıklar (T_plan = 1). Var_l(j): referans hücrelerin değişimsel sonsal gizli varyansı
  (`extract_svgp_var_and_cov` R üzerinde çağrılarak; ek maliyet M hücre).
- Türetim: J_kl = ∂p_k/∂f_l = p_k(δ_kl − p_l) ⇒ Σ_k J_kl² = p_l²[(1−p_l)² + Σ_{k≠l} p_k²]. Sönümleme: moderated tahmin σ(κμ), κ = (1+λ²σ²)^(−1/2),
  eğimi κ·p̄(1−p̄) ⇒ kare duyarlılık κ² taşır (Gibbs genelleştirilmiş probit; sınıf başına κ_l). Üst sınır: tek bir gözlem, j'deki Bernoulli varyansından fazlasını azaltamaz.
- τ² ızgarası yok; pilot yalnızca süre ölçer.
- Diğer her şey (`_UtilityGreedyBase`, aday üretimi, `segment_utility`, R, tohum) §2 ile aynı.

### 11.2 `bv_greedy` (ablasyon)
Hücre faydası Σ_k p_ck(1 − p_ck) (anlık Bernoulli varyansı; Anyosa'nın "Prediction Var" karşılığı), entropy_greedy ile aynı döngü.
Amaç: IBV kazancının harita geneli entegrasyondan mı, entropiden Bernoulli varyansına geçişten mi geldiğini ayırmak.

### 11.3 Ek metrikler (tüm M5c koşularında, curve.csv'ye)
- `ibv_realised` = Σ_j (1 − Σ_k p_jk²) / N_valid (tüm geçerli hücreler; ibv stratejilerinin hedeflediği büyüklüğün azalıyor mu kontrolü).
- `mcp` = Σ_j (1 − p_{j,y_true}) / N_valid (entegre yanlış sınıflama olasılığı; Anyosa'nın MCP'si).

### 11.4 Koşu sayısı
`ibv_v2` 60 + `bv_greedy` 60 koşu (20 pencere × 3 tohum, B = 8000; ara bütçeler eğriden) + `ibv_v2` süre pilotu 6 koşu.
Toplam M5c: 60 (ibv_greedy) + 120 + pilotlar.

### 11.5 Analiz (keşifsel aile C', 6 test, Holm ayrı)
§7 ile aynı yöntem. `nll`: `ibv_v2` − {ibv_greedy, lawnmower} × B ∈ {4000, 5500, 8000}. `bv_greedy` betimleyici (test yok).
Yorum kuralı: `ibv_v2` ile `ibv_greedy` arasında fark yoksa "birinci dereceden düzeltmeler planlamayı değiştirmiyor" denir;
`ibv_v2` daha iyiyse §2'deki formülün kabalığı sınırlılık olarak raporlanır ve makalede birincil IBV sonucu olarak `ibv_v2` **gösterilmez**
(ön kayıtlı olan `ibv_greedy`'dir); ikisi yan yana verilir.

### 11.6 Testler
- **T5c.7** (ikili kahin): `Δ_exact = Φ(m)Φ(−m) − Φ₂(m, −m; ρ)`, m = αμ/√(1+α²σ²), ρ = −α²ξ²/(1+α²σ²).
  (a) Gauss–Hermite (80 nokta) ile 1e-4 içinde aynı; (b) 0 ≤ Δ_exact ≤ p(1−p); (c) K = 2'de u₁'in referans hücre başına terimi
  (K=2'de sınıflar arası terim sabit 2 çarpanı verir; testte 2·Δ_exact ile kıyaslanır) 0.1 ≤ p ≤ 0.9 ve ξ²/σ² ≤ 0.1 iken
  oran [0.7, 1.25] içinde (ölçülen: p=0.5 → 1.17, p=0.1 → 0.75), ve σ² ≥ 2 durumlarında u₀'dan kesin değere daha yakın;
  (d) sentetik 1-B ikili GP'de ~200 adayda Spearman(u₁, Σ_j Δ_exact) ≥ 0.9.
- **T5c.8**: K = 3 elle hesap: p = (⅓,⅓,⅓) ve p = (0.5, 0.5, 0) için w_jl formülü; üst sınır kırpması çalışıyor.
- **T5c.9**: `ibv_greedy` çıktısı bu değişiklikten sonra bit düzeyinde aynı (T5c.4 ile aynı yöntem, 2 koşu).
- **T5c.10**: `bv_greedy` faydası elle hesapla aynı; T=1'de entropy_greedy'den farklı ama aynı aday kümesini kullanıyor.

### 11.7 Kapsam dışı (sonraki adım)
Segment düzeyinde ortak koşullama (Anyosa Denk. 14; segment içi çift saymayı giderir), çok sınıflı MC "altın standart" kıyası,
coğrafi çekirdek terimi. Bunlar M6 adayıdır.

### 11.8 Not (2026-12-13, kitap okuması sonrası, sonuçlardan önce)
- λ² = π/8 ders kitabı sabiti; ilk taslaktaki 0.3364 (=0.58², Anyosa'nın lojistik→probit uydurması) değiştirildi. Etki küçük (Var=1'de ~%4).
  T5c.7 kahini Anyosa'nın kendi α = 0.58'ini kullanmaya devam eder; tolerans [0.7, 1.25] değişmez.
- Bilinen kalan yaklaşım: softmax etiket eğriliği W = diag(p) − ppᵀ (rank K−1) yerine yalnızca köşegen p(1−p) kullanılıyor; sınıfları
  bağımsız sözde gözlem sayar, p düzgüne yakınken bilgiyi fazla sayar. Tam W sürümü (S_j = C W (I+ΣW)⁻¹ C) M6 adayı; makalede sınırlılık.
- Örtük/örnek bazlı alternatif: J̄ = örnekler üzerinden ortalama p_s(δ − p_s) (α gerektirmez). M6 adayı.

### 11.9 SAPMA-2 (2026-12-14, M5c koşusundan önce, AG-13 incelemesi sonrası): T5c.7 (c) toleransı
- Ölçüm: [0.7, 1.25] bandı p = 0.1/0.9, σ² = 4'te tutmadı (oran 0.68). AG-13 bağımsız analizi: ξ² → 0'da oran
  R_p(p) · R_σ(σ²), R_p = (p(1−p)/(α φ(Φ⁻¹(p))))², R_σ = (1+α²σ²)/(1+λ²σ²). Sapmanın nedeni §11.8'de u₁'in λ² = π/8'e geçmesi,
  kahinin α = 0.58'de kalması (R_σ(4) = 0.912); formül hatası değil. Analitik en küçük değer ≈ 0.71, sonlu ξ²'de ≈ 0.68.
- Değişiklik: T5c.7 (c) bandı tüm σ² ≤ 4 ızgarasında [0.65, 1.25]. "u₀'dan kesin değere daha yakın" koşulu σ² ≥ 4 ya da
  (σ² ≥ 2 ve 0.3 ≤ p ≤ 0.7) için iddia edilir; p ∈ {0.1, 0.9}, σ² = 2'de u₀ daha yakın (0.72'ye karşı 1.29). Makalede belirtilir.
- Ek (AG-13): T5c.9 gerçek veri sürümü eklendi (hmb_p00, hmb_p01; tohum 0; B = 1500 m; 3183b67 ile bit düzeyinde aynı, geçti).
  T5c.10 aynı aday kümesi ve farklı seçim davranışsal olarak sınanıyor. `ibv_v2`'de p_c [0, 1]'e kırpılıyor (savunma; çıktı değişmez).
