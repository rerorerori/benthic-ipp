# M2 — Öznitelikler (M2a El Yapımı Terrain & Backscatter + M2b Öz-denetimli Kodlayıcı)

> **Durum:** M2a bölümü (§1–6) AG-06 sırasında yazıldı, Claude Code denetiminden geçip main'e birleşti.
> M2b (öz-denetimli evrişimli kodlayıcı) aşağıda ayrı bölüm olarak eklendi (AG-07).

## 1. Amaç
`data/processed/<blok>/{bathy,bs,valid}.tif` (5 m, `EPSG:32610`, kuzey-yukarı GeoTIFF) rasterlerinden
her hücre için çok ölçekli el yapımı **terrain** ve **backscatter** öznitelik rasteri (`features.tif`)
ve geçerlilik maskesi (`feat_valid.tif`) üretmek.

**Sızıntı yasağı:** `label.tif` ve `bs_source.tif` hiçbir aşamada öznitelik hesabında **kullanılmaz**.

## 2. Koordinat ve Türev Sözleşmesi
- Standart kuzey-yukarı GeoTIFF (`transform.a = +Δ`, `transform.e = -Δ`, `Δ = cell_m`):
  - `x` doğuya doğru artar (sütun `c + 1`),
  - `y` kuzeye doğru artar (satır `r - 1`).
- 3×3 komşuluk (`z1..z9`, merkez `z5`, kuzey üst satır `z1, z2, z3`, güney alt satır `z7, z8, z9`):
  - **Horn (1981)** ağırlıklı gradyan:
    `dz/dx = ((z3 + 2·z6 + z9) − (z1 + 2·z4 + z7)) / (8·Δ)`
    `dz/dy = ((z1 + 2·z2 + z3) − (z7 + 2·z8 + z9)) / (8·Δ)`
  - **Eğim (`slope_deg`):** `atan(sqrt(dz/dx² + dz/dy²))` derece cinsinden.
  - **Bakı (`aspect_sin`, `aspect_cos`):** yokuş aşağı azimut (kuzeyden saat yönünde, `atan2(-dz/dx, -dz/dy)`):
    `aspect_sin = -dz/dx / ||∇z||`, `aspect_cos = -dz/dy / ||∇z||`; düz yüzeyde (`||∇z|| ≤ flat_grad_eps`) her ikisi de `0.0`.
  - **Eğrilik (`curv_plan`, `curv_profile`; Zevenbergen & Thorne 1987):**
    `D = ((z4 + z6)/2 − z5) / Δ²`, `E = ((z2 + z8)/2 − z5) / Δ²`, `F = (−z1 + z3 + z7 − z9) / (4·Δ²)`,
    `G = (z6 − z4) / (2·Δ)`, `H = (z2 − z8) / (2·Δ)`, `p = G² + H²`.
    `curv_profile = −2·(D·G² + E·H² + F·G·H) / p` (`1/m`),
    `curv_plan = +2·(D·H² + E·G² − F·G·H) / p` (`1/m`); düz yüzeyde (`p ≤ flat_grad_eps²`) `0.0`.

## 3. Çok Ölçekli Pencere Öznitelikleri (`configs/features.yaml`)
Varsayılan dairesel pencere yarıçapları `radii_px = [3, 9]` hücre (`5 m`'de `15 m` ve `45 m`):
- **VRM (`vrm_r<R>`; Sappington et al. 2007):** birim yüzey normali `(sin(s)·sin(α), sin(s)·cos(α), cos(s))`
  bileşenlerinin `R` yarıçaplı dairesel diskteki geçerli pikseller üzerinden vektörel toplamı `||∑n|| / n_valid`,
  `VRM = max(0, 1 − ||∑n|| / n_valid)`.
- **BPI (`bpi_r<R>`; Lundblad et al. 2006):** `depth − mean_annulus(depth)`, dairesel halka
  `r_in² < dx² + dy² ≤ R²` (varsayılan `bpi_inner_radii_px = [1, 3]`, yani `r=3 → (1, 3]`, `r=9 → (3, 9]`).
- **Backscatter (`bs`, `bs_mean_r<R>`, `bs_std_r<R>`, `bs_median_r<R>`):** `bs` değeri kendisi ile
  her ölçekte `R` yarıçaplı dairesel diskteki geçerli piksellerin yerel ortalaması, popülasyon standart sapması
  ve tam NaN-duyarlı medyanı.

## 4. Kenar, Geçersiz Pikseller ve Çıktı Biçimi
- Çok ölçekli pencere özniteliklerinde (VRM, BPI, backscatter istatistikleri) penceredeki geçerli piksel oranı
  `< min_valid_frac` (varsayılan `0.50`) ise veya merkez piksel geçersizse çıktı `NaN` olur; geçerli pikseller
  yalnızca geçerli komşular üzerinden hesaplanır.
- 3×3 sonlu fark türevlerinde (`slope_deg`, `aspect_sin`, `aspect_cos`, `curv_plan`, `curv_profile`)
  yapay kenar gradyanı üretmemek için 3×3 şablonun tamamının geçerli olması gerekir (1 piksellik kenar bandı `NaN`).
- Çıktılar (`data/processed/<blok>/`):
  - `features.tif`: 17 bant `float32` (`nodata=NaN`, GeoTIFF bant açıklamaları bant adlarıyla aynı),
  - `feat_valid.tif`: `uint8` (`1`: giriş `valid==1` ve tüm öznitelik bantları sonlu; `0`: diğerleri),
  - `features_meta.json`: bant adları, ölçekler, `feat_valid` istatistikleri, her bandın min/max/ort/std ve işlem süresi.
- **Sınırlılık notu (2026-12-12):** M2a'da `valid.tif` etiket geçerliliğini de içerir; etiket kapsamı sonar kapsamıyla neredeyse
  özdeş olduğundan etki ihmal edilebilir ve M2a yeniden üretilmez. M2b kodlayıcısında girdi maskesi doğrudan `isfinite(bathy) & isfinite(bs)`
  olarak alınır (§M2b.2).

## 5. Bant Sırası (Varsayılan `radii_px = [3, 9]`, 17 Bant)
Batimetri grubu (10 bant):
`depth`, `slope_deg`, `aspect_sin`, `aspect_cos`, `curv_plan`, `curv_profile`, `vrm_r3`, `vrm_r9`, `bpi_r3`, `bpi_r9`.

Backscatter grubu (7 bant):
`bs`, `bs_mean_r3`, `bs_std_r3`, `bs_median_r3`, `bs_mean_r9`, `bs_std_r9`, `bs_median_r9`.

## 6. Kabul Ölçütleri (`tests/test_features_*.py`)
- **T2.1 Eğik düzlem (`z = a·x + b·y`):** iç piksellerde `slope_deg = atan(sqrt(a²+b²))` (°), `aspect_sin/cos` analitik,
  `curv_plan = curv_profile = 0`, `BPI = 0`, `VRM ≈ 0` (`atol = 1e-6`).
- **T2.2 Düz zemin üzerinde tek çukur:** çukur merkezinde `BPI < 0`, halka dışındaki çevrede `BPI ≈ 0` (`atol = 1e-6`).
- **T2.3 Sabit backscatter:** iç piksellerde `bs_std = 0`, `bs_mean = bs_median = sabit değer` (`atol = 1e-6`).
- **T2.4 NaN / valid maskesi:** pencerede geçerli piksel oranı `< 0.50` olan pikseller `NaN`, `>= 0.50` olanlar sonlu;
  `feat_valid` yalnızca tüm bantların sonlu olduğu geçerli piksellerde `True`.
- **T2.5 (`@pytest.mark.data`) Gerçek veri:** Half Moon Bay ve Bodega Head bloklarında `features.tif` bant sayısı ve
  adları `features_meta.json` ile özdeş; HMB tam blok üretimi CPU'da `< 5 dk`.
- **Doğrusal sonda (rapor çıktısı):** HMB `tiles_offshore_half_moon_bay.csv` train/val/test karo merkezleriyle
  `LogisticBaseline` (`val` ile `C` seçimi); HMB test ve Bodega Head'de (a) tüm öznitelikler ve
  (b) yalnızca batimetri öznitelikleri için ACC, makro F1, NLL, ECE tablosu.

---

# M2b — Öz-denetimli kodlayıcı

## M2b.1 Amaç ve çıkış noktası
Etiketsiz akustik veriden (batimetri + backscatter), **az etiketle daha iyi** ve **bölgeler arası daha iyi** genelleyen
hücre temsili öğrenmek ve bunu M2a el yapımı özniteliklerle **aynı protokolle, dürüstçe** karşılaştırmak.

Esin: Shields, Pizarro & Williams, *Towards Adaptive Benthic Habitat Mapping*, ICRA 2020 (arXiv:2006.11453) — batimetri
parçalarından otokodlayıcı ile 32 boyutlu gizil vektör. Bu görev o fikrin backscatter kanalı eklenmiş bir uyarlamasıdır.

M2a doğrusal sonda sonuçları (raporundan aynen; `LogisticBaseline`, HMB train `n = 8,834`, `C` HMB val ile seçildi):

| Varyant | Bant | Seçilen `C` | Küme | `n` | ACC | Makro F1 | NLL | ECE |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| Tüm öznitelikler (H) | 17 | `100.0` | HMB `test` | 3,061 | 0.8406 | 0.7662 | 0.3408 | 0.0362 |
| Tüm öznitelikler (H) | 17 | `100.0` | Bodega Head `test` | 21,052 | 0.7804 | 0.6864 | 0.5406 | 0.0438 |
| Yalnızca batimetri (Hb) | 10 | `1.0` | HMB `test` | 3,061 | 0.8314 | 0.7288 | 0.4401 | 0.0220 |
| Yalnızca batimetri (Hb) | 10 | `1.0` | Bodega Head `test` | 21,052 | 0.8124 | 0.7098 | 0.5229 | 0.0686 |

Gözlem: yalnızca-batimetri Bodega'da daha iyi doğruluk verdi (0.812 vs 0.780) → backscatter'ın bölgeler arası kayması
(farklı sensör/normalizasyon) şüphesi. M2b'nin "yalnızca depth" varyantı bunu SSL tarafında da test eder.
M2a raporunda Brier yoktur; M2b H ve Hb'yi aynı protokolle yeniden hesaplar (§M2b.7.6).

**Kapsam:** TEK yöntem, evrişimli otokodlayıcı (CAE). Karşıtsal yöntemler (SimCLR, BYOL vb.) **kapsam dışıdır**; ileride
aynı değerlendirme çerçevesine eklenebilir.

**Sızıntı yasağı (M2a ile aynı):** `label.tif` ve `bs_source.tif` kodlayıcının girdisi, maskesi ya da örnekleme ağırlığı olarak
**hiçbir aşamada** kullanılmaz.

## M2b.2 Girdi parçası
- **Boyut:** hücre merkezli `patch_px = 32` piksel kare parça (5 m'de 160 m). Merkez kuralı `src/benthic/data/tiles.py` ile aynıdır:
  `half = patch_px // 2`, merkez `(r, c)` için satırlar `r − 16 … r + 15`, sütunlar `c − 16 … c + 15`.
- **Kanallar** (`configs/ssl.yaml` → `variant`):
  - `depth_bs` (varsayılan, 2 kanal): (a) **yerel kabartma** = `bathy − mean_valid(bathy, parça)`, `relief_scale_m` ile bölünür;
    (b) `bs` (M1b'de sensör başına `(x − medyan)/IQR` ile normalize edilmiş `bs.tif`; ek normalizasyon yok).
  - `depth` (1 kanal): yalnızca (a).
  - Mutlak derinlik kodlayıcıya girmez; değerlendirmede ayrı skaler olarak eklenir (§M2b.7.1).
- `relief_scale_m`: SSL **eğitim** parçalarındaki yerel kabartmanın (geçerli pikseller) standart sapması; bir kez hesaplanır,
  checkpoint ve meta json'a yazılır, çıkarımda aynı değer kullanılır.
- **Girdi geçerlilik maskesi:** `isfinite(bathy) & isfinite(bs)` (her iki varyantta da aynı maske; böylece Z ve Zd aynı hücre kümesinde
  tanımlıdır). `valid.tif` **kullanılmaz**, çünkü etiketin geçerliliğini de içerir (sızıntı yasağı).
- **Geçersiz piksel kuralı:** parçada geçersiz piksel oranı `> max_invalid_frac` (varsayılan `0.10`) ise parça atılır. Raster
  dışına taşan pikseller geçersiz sayılır. 32×32 = 1024 pikselde: 102 geçersiz → tutulur, 103 → atılır.
  (Bu eşik M1b karo kuralı `min_valid_frac = 0.9` ile aynıdır.) Merkez piksel geçersizse parça atılır.
- Kalan parçalarda geçersiz pikseller normalizasyondan sonra `0.0` ile doldurulur ve **kayba girmez** (§M2b.4).

## M2b.3 Mimari (`src/benthic/features/ssl/model.py`)
- Evrişimli otokodlayıcı: kodlayıcı = adımı 2 olan evrişim blokları (32 → 16 → 8 → 4) + tam bağlı katman → `latent_dim`;
  çözücü = ayna simetriği (tam bağlı + transpoze evrişim) → girdiyle aynı kanal sayısı. Aktivasyon ReLU; çıkış doğrusal.
- `latent_dim` varsayılan **32** (config). Kanal genişlikleri, katman sayısı config'tedir; parametre sayısı rapora yazılır.
- Gizil vektör = kodlayıcının tam bağlı çıkışı (doğrusal, aktivasyonsuz). # Shields et al. 2020 (otokodlayıcı gizil temsili)

## M2b.4 Kayıp ve eğitim (`src/benthic/features/ssl/train.py`, `scripts/train_ssl.py --config configs/ssl.yaml`)
- **Maskeli yeniden yapılandırma kaybı:** `L = Σ m·(x − x̂)² / Σ m` (toplam tüm kanal ve geçerli pikseller üzerinden; `m` = geçerlilik
  maskesi, kanallara yayınır). Geçersiz pikselde `x̂` ne olursa olsun kayıp değişmez.
- **Eğitim alanı: YALNIZCA Half Moon Bay** train ve val karolarının kapladığı alan. HMB test kareleri ve Bodega Head eğitimde ve
  erken durdurmada **kullanılmaz** (SSL etiketsiz olsa da temiz karşılaştırma için).
  - Alan tanımı: `tiles_offshore_half_moon_bay.csv`'deki ilgili kümenin karolarının 32×32 izlerinin bileşimi (union).
    Bir parça ancak **tüm pikselleri** bu bileşimin içindeyse aday olur.
  - SSL eğitim parçaları: **train** karo izleri içinden. SSL doğrulama kaybı (en iyi checkpoint seçimi): **val** karo izleri içinden.
    (Train ve val kareleri ayrık olduğu için iki parça kümesi pikselce ayrıktır.)
- **Örnekleme:** her epoch'ta aday merkezlerden `patches_per_epoch` tane düzgün rastgele, tohumlu (`numpy.random.Generator`).
  Doğrulama parçaları bir kez, sabit tohumla seçilir (`n_val_patches`).
- **Veri artırma:** 90° döndürmeler ve yansımalar (dihedral grup D4, 8 dönüşüm), parça ve maskeye **aynı** dönüşüm uygulanır.
  Gerekçe: deniz tabanı dokusunun (kaya çıkıntısı, sediment yüzeyi) sınıfının kuzey yönüne göre değişmediği varsayımı; kare
  ızgarada 90° döndürme ve yansıma interpolasyonsuz ve kayıpsızdır. Sınırlılık (raporda yazılır): kum dalgası gibi yönlü
  yapılar ve M2a'daki bakı (`aspect_*`) bilgisi bu varsayımla çelişebilir; artırma gizil uzayı yönden **bağımsız yapmaz**, yalnızca
  eğitim dağılımını genişletir.
- **Optimizasyon:** Adam, `lr`, `batch_size`, `max_epochs`, `weight_decay` config'te. Her epoch sonunda doğrulama kaybı; en düşük
  doğrulama kaybı `ckpt_best.pt`, son durum `ckpt_last.pt` (model + optimizer + RNG durumu + epoch).
- **Kaldığı yerden devam:** `ckpt_last.pt` varsa eğitim oradan sürer; aynı tohumla kesintisiz ve kesintili eğitim aynı epoch sayısında
  aynı ağırlıklara ulaşır (CPU'da; GPU'da cuDNN deterministik olmayabilir — raporda belirtilir).
- **Kayıt:** `results/m2b/ssl_<varyant>/train_log.csv` (epoch, train_loss, val_loss, süre_s), `meta.json` (en iyi val kaybı ve epoch'u,
  toplam süre, cihaz, `relief_scale_m`, aday parça sayıları, parametre sayısı, config kopyası).
- **Donanım:** varsayılan `device: cuda` (RTX 5060 Laptop, 8 GB); CUDA yoksa CPU'ya düşer ve bunu loglar. Kod CPU'da da çalışır.
  **HoloOcean çalışırken eğitim başlatılmaz** (GPU/RAM paylaşımı; raporda not edilir).
- Hedef süre: varyant başına GPU'da ≤ 1 saat (`max_epochs` buna göre seçilir, seçim raporda gerekçelenir).

## M2b.5 Çıkarım ve çıktı (`src/benthic/features/ssl/extract.py`, `scripts/extract_ssl.py --config configs/ssl.yaml`)
- `ckpt_best.pt` ile **her blok için** (HMB ve Bodega Head) her geçerli hücrenin parçası kodlanır; parti halinde (`infer_batch_size`).
  Çıkarım HMB test karelerinde ve Bodega'da da yapılır (yalnızca eğitimde kullanılmamaları gerekir).
- Çıktı: `data/processed/<blok>/ssl_<varyant>.tif` — `latent_dim` bant `float32`, `nodata = NaN`, bant açıklamaları `z00 … z31`;
  **şekil, CRS ve transform `features.tif` ile birebir aynı**. §M2b.2 kuralıyla atılan hücrelerde tüm bantlar `NaN`.
- `data/processed/<blok>/ssl_<varyant>_meta.json`: checkpoint yolu ve SHA256, varyant, `latent_dim`, `relief_scale_m`, geçerli hücre sayısı,
  bant başına min/max/ort/std, süre, cihaz.
- Partili çıkarım partisiz çıkarımla aynı sonucu verir (tol `1e-5`). Bellek 8 GB'ı aşmaz (parçalar parti parti üretilir).

## M2b.6 Kabul ölçütleri — birim testleri (`tests/test_ssl_*.py`, CPU, toplam < 2 dk)
Tümü küçük sentetik diziler/GeoTIFF'lerle (testte üretilir); gerçek veri gerektirmez. Beklenen değerler elle/analitik hesaplanır.
- **T2b.1 Maskeli kayıp:** el ile hesaplanabilen küçük örnek (ör. 1×2×2×2, bilinen `x`, `x̂`, `m`) → `L` analitik değere eşit (tol `1e-12`, float64);
  geçersiz piksellerde `x̂` değiştirilince `L` değişmez; tüm maske 1 iken `L` = sıradan MSE.
- **T2b.2 Artırma tutarlılığı:** asimetrik desenli parça + maske; 8 D4 dönüşümünün her birinde (i) `(i, j)` pikselinin analitik
  hedef konuma taşındığı, (ii) maskenin parçayla birlikte taşındığı (`maske == geçerli piksel konumları`), (iii) 8 dönüşümün birbirinden
  farklı olduğu ve ters dönüşümle başa dönüldüğü.
- **T2b.3 Parça çıkarma, kenar ve geçersiz oran:** 102 geçersiz piksel → tutulur, 103 → atılır; kenarda `c = 13` (3 sütun = 96 piksel
  dışarıda) → tutulur, `c = 12` (4 sütun = 128) → atılır (sağ, üst, alt kenar için de simetrik durumlar); merkez geçersiz → atılır;
  yerel kabartma kanalının geçerli piksellerdeki ortalaması 0.
- **T2b.4 Eğitim alanı / sızıntı:** sentetik karo tablosu (train/val/test kareleri) ile aday merkez maskesi: seçilen hiçbir eğitim veya
  doğrulama parçasının pikseli test karelerine ya da karo izi dışına düşmez; train ve val parça kümeleri pikselce ayrık.
  *(Planlayıcı eki: §4 sızıntı yasağını güvenceye almak için.)*
- **T2b.5 Tohum:** aynı tohumla CPU'da 2 kısa eğitim (birkaç adım) → ağırlıklar birebir aynı; farklı tohum → farklı.
- **T2b.6 Öğrenme:** sabit küçük sentetik parça kümesinde (ör. 64 parça) `N` adım sonrası yeniden yapılandırma kaybı başlangıç kaybının
  en çok yarısı (`N` ve oran test içinde adı konmuş sabit).
- **T2b.7 Partili çıkarım:** partili ve partisiz gizil vektörler eşit (tol `1e-5`).
- **T2b.8 Raster sözleşmesi:** sentetik GeoTIFF'lerle çıkarım → `ssl_<varyant>.tif` şekli, CRS'i ve transform'u karşı gelen `features.tif` ile aynı;
  bant sayısı `latent_dim`; atılan hücrelerde tüm bantlar `NaN`, diğerlerinde sonlu.
- **T2b.9 Devam:** eğitim `k` epoch sonra kesilip `ckpt_last.pt`'den devam edildiğinde, kesintisiz eğitimle aynı ağırlıklar (CPU, tol `1e-6`).
- **T2b.10 (`@pytest.mark.data`) Gerçek veri:** iki blokta iki varyantın `ssl_<varyant>.tif` dosyası var, şekil/CRS/transform `features.tif`
  ile aynı, meta json ile tutarlı; HMB test karolarının merkezlerinde gizil vektör sonlu oranı raporlanır; kayıtlı eğitim parça
  merkezlerinin (veya aday maskesinin) hiçbir pikseli HMB test karelerine düşmez.

Toleranslar ilk değerdir: test geçmezse tolerans **gevşetilmez**, ölçülen değer ve neden raporlanır.

## M2b.7 Değerlendirme (`scripts/eval_features.py --config configs/eval_features.yaml`)
Bu bölüm M2b'nin asıl çıktısıdır. Protokol, sonuçlara bakılmadan **önceden** sabitlenmiştir; sonuç görüldükten sonra değiştirilmez.

### M2b.7.1 Öznitelik setleri (karo merkez hücresinde okunur)
| Ad | İçerik | Boyut |
|---|---|---:|
| `H` | M2a el yapımı, tüm bantlar (`features.tif`) | 17 |
| `Hb` | M2a yalnızca-batimetri bantları (`depth … bpi_r9`) | 10 |
| `Z` | SSL `depth_bs` gizil vektörü | 32 |
| `Zd` | SSL `depth` gizil vektörü | 32 |
| `H+Z` | `H` ‖ `Z` | 49 |
| `Z+d` | `Z` ‖ mutlak `depth` (M2a `depth` bandı) | 33 |
| `Zd+d` | `Zd` ‖ mutlak `depth` | 33 |

- **Ortak hücre kümesi:** bir karo ancak tüm setlerde sonluysa kullanılır; dışlanan karo sayısı küme başına raporlanır.
  (Beklenti: yalnızca M2a'daki 4 HMB test karosu düşer; farkı raporda açıklanır.)
- Standardizasyon M3 sarmalayıcılarının içindedir (yalnızca eğitim alt örneğinden).
- Bağlam farkı (sınırlılık, raporda yazılır): `Z` 160 m'lik parça görür, `H` en çok 45 m yarıçaplı pencere. `Z` > `H` çıkarsa bunun bir
  kısmı "öğrenilmiş temsil" değil "daha geniş bağlam" olabilir.

### M2b.7.2 Sınıflandırıcılar ve hiperparametre seçimi
- **Doğrulama etiket bütçesi kuralı:** Az etiket rejiminde (`n = 50, 200, 1000`) 3,009 etiketli tüm HMB `val` kümesini hiperparametre
  seçiminde kullanmak, etiket bütçesini fiilen aşarak az-etiket performansını gerçekçi olmayan biçimde iyimserleştirir. Bu nedenle her
  `n` ve tohum `s` için doğrulama da aynı etiket bütçesiyle sınırlandırılır: HMB `val` karolarının tohum `s` ile çekilen permütasyonunun
  ilk `min(n, |val|)` elemanı (tüm öznitelik setlerinde aynı `val` karoları); `n = tümü` için tüm `val` kümesi kullanılır.
- **`LogisticBaseline`** (M3, doğrusal sonda): `C` ızgarası `{0.001, 0.01, 0.1, 1, 10, 100, 1000}` (M2a'da `C = 100` üst uçta kaldığı
  için `1000` eklendi); her `(set, n, tohum)` için yukarıdaki `min(n, |val|)` HMB **val** alt kümesinde NLL'i en düşük olan `C` seçilir.
- **`DeepEnsemble`** (M3): `configs/models.yaml` varsayılanları; yalnızca `weight_decay` en fazla **3 değerlik** bir ızgaradan
  (`eval_features.yaml`; değerleri ajan önerir ve raporda gerekçelendirir) her `(set, n)` için (tohum `s`'in — süre kısıtlıysa tohum 0'ın —
  `min(n, |val|)` HMB **val** alt kümesinde) NLL ile seçilir.
- HMB **test** ve Bodega Head hiçbir seçimde kullanılmaz. Sıcaklık ölçekleme bu görevde **yok** (M5).

### M2b.7.3 Etiket sayısı eğrisi
- `n ∈ {50, 200, 1000, tümü}`; `tümü` = ortak kümedeki tüm HMB train karoları (~8,834).
- Alt örnek: **tabakalı olmayan**, tohumlu rastgele. Tohum `s` için HMB train karolarının bir permutasyonu `π_s` çekilir; `n` etiketli
  alt küme = `π_s`'nin ilk `n` elemanı (iç içe). **Aynı `s` tüm öznitelik setlerinde aynı karoları seçer** (eşleştirme bunun üzerine kurulur).
- Tohumlar: en az 10 (`seeds: [0..9]`). Model tohumu da `s`'ten türetilir.
- Not: `n = tümü`'de lojistik deterministiktir (tohumlar arası std = 0); bu hücre tek değerle raporlanır ve Wilcoxon'a girmez.
- `n = 50`'de bazı sınıflar eksik olabilir; M3 sarmalayıcısı `K = 3` sütun döndürür. Eksik sınıflı alt örnek sayısı raporlanır.

### M2b.7.4 Metrikler ve değerlendirme kümeleri
- M0 metrikleri: ACC, makro F1, NLL, Brier, ECE (15 kutu).
- **HMB test** (bölge içi) ve **Bodega Head** (bölge dışı) **ayrı** raporlanır; hiçbir zaman birleştirilmez.
- **Birincil metrik: NLL** (proje kalibrasyon odaklı); ACC ikincil. Diğerleri betimleyici.
- **Bağımsız kontrol — video gözlem noktaları** (`data/processed/<blok>/video_obs.csv`, `video_class ≥ 0` ve tüm setlerde sonlu
  öznitelik): tahmin edilen sınıfın `video_class` ile doğruluğu ve **"kaya vs değil"** ikili doğruluk (video: `video_class == 2`;
  tahmin: `argmax == 2`).
  - HMB'de yalnızca **test karelerine** düşen noktalar kullanılır (kare kimliği `src/benthic/data/split.py` kuralıyla, `block_m = 1000`);
    karosu olmayan karelere düşen noktalar dışlanır. Bodega'da tüm noktalar.
  - Nokta sayıları raporlanır. Bodega'da video sınıfı 1 yoktur (M1b raporu) — 3 sınıflı doğruluk bu nedenle yalnızca sınıf 0/2 noktalarında.
  - Bağlam: video ↔ SeafloorCharacter genel uyumu HMB'de %54.99, Bodega'da %69.49 (M1b). Video doğruluğu bu yeniden üretimin
    üst sınırı değildir; ama etiketin girdilerden türetilmiş olmasına karşı tek bağımsız kontrolümüzdür.
  - Video sonuçları için yalnızca ortalama ± std (küçük `n`; Wilcoxon yok).

### M2b.7.5 İstatistik
- Her hücre: tohumlar üzerinden ortalama ± std.
- **Eşleştirilmiş karşılaştırmalar:** `Z` vs `H` ve `Zd` vs `Hb`; eşleştirme aynı tohum = aynı alt örnek. Wilcoxon işaretli sıra testi
  (iki yönlü, `scipy.stats.wilcoxon`), etki büyüklüğü = eşleştirilmiş farkların ortalaması ve medyanı.
- **Holm düzeltmesi**, sınıflandırıcı başına ve metrik başına ayrı aile: lojistikte {2 karşılaştırma} × {`n` = 50, 200, 1000} ×
  {HMB test, Bodega} = 12 test; ensemble'da `n = tümü` da dahil 16 test. Holm düzeltmesi elle (scipy/numpy ile) yazılır, yeni bağımlılık yok.
- Not: 10 çiftle iki yönlü tam Wilcoxon'un ulaşabileceği en küçük p = 2/1024 ≈ 0.00195; 12 testlik Holm ailesinde ilk eşik
  0.05/12 ≈ 0.0042 olduğundan anlamlılık ilkesel olarak ulaşılabilirdir. Tüm farkları sıfır olan karşılaştırma "test edilemez" diye raporlanır.

### M2b.7.6 Yeniden üretim kontrolü
`H` ve `Hb`, lojistik, `n = tümü` satırları, M2a'nın **eski `C` ızgarasıyla** (`{0.001, 0.01, 0.1, 1, 10, 100}`) ve tüm HMB `val`
kümesiyle çalıştırıldığında M2a tablosuyla (§M2b.1) aynı olmalıdır (4 ondalıkta; ortak küme M2a kümesiyle aynıysa).
Uyuşmazsa değerlendirme betiklerine güvenilmeden önce nedeni raporda açıklanır. (Ana deney koşuları §M2b.7.2'deki genişletilmiş
`{0.001, …, 1000}` ızgarasıyla yapılır.)

### M2b.7.7 Görselleştirme (`results/figures/m2b_*.png`, her biri < 1 MB)
- `m2b_latent_pca.png`: `Z` ve `Zd` gizil uzayının 2B PCA izdüşümü (sklearn), sınıfa göre renkli; HMB test ve Bodega ayrı paneller;
  açıklanan varyans oranı eksende. (UMAP yok — yeni bağımlılık eklenmez.) Etiket yalnızca renklendirmede kullanılır.
- `m2b_label_curve_nll.png`: x = etiket sayısı (log), y = NLL (ortalama ± std), her set bir çizgi; HMB test ve Bodega ayrı paneller;
  lojistik ve ensemble ayrı satırlar.
- `m2b_recon_examples.png`: birkaç HMB val parçası için girdi / yeniden yapılandırma / maske (akıl sağlığı kontrolü).

### M2b.7.8 Çıktılar
`results/m2b/eval/metrics.csv` (uzun biçim: `feature_set, model, n, seed, region, metric, value, C_or_wd`),
`results/m2b/eval/stats.csv` (`model, metric, comparison, n, region, mean_diff, median_diff, p_raw, p_holm, n_pairs`),
`results/m2b/eval/video.csv`. Var olan sonuç satırları atlanır (kaldığı yerden devam).

### M2b.7.9 Önceden yazılmış yorum kuralları
- **SSL el yapımını geçmezse bu da bir sonuçtur; raporda abartma yok.**
- "Z, H'den iyi" ancak Holm düzeltilmiş `p < 0.05` **ve** ortalama fark doğru yönde ise söylenir; aksi halde "fark gösterilemedi".
- Sonuç her `n` ve her bölge için ayrı yazılır; tek bir iyi hücre seçilip öne çıkarılmaz. NLL ve ACC çelişiyorsa ikisi de yazılır.
- Bağlam farkı (160 m vs 45 m) ve etiketin akustik girdilerden türetilmiş olması sınırlılık olarak her yorumun yanında anılır.

## M2b.8 Takvim ve kesme sırası (2–3 gün)
| Gün | İş |
|---|---|
| 1 | `ssl/` paketi + T2b.1–T2b.9; iki varyantın eğitimi (GPU, arka planda) |
| 2 | Çıkarım (2 blok × 2 varyant) + T2b.10; lojistik değerlendirme, video kontrolü, istatistik, şekiller |
| 3 | DeepEnsemble değerlendirmesi + rapor |

Süre aşılırsa kesme sırası (önce birincisi kesilir): (1) DeepEnsemble yalnızca `n ∈ {200, tümü}` ve `{H, Hb, Z, Zd}`;
(2) DeepEnsemble tamamen M5'e; (3) `H+Z`, `Z+d`, `Zd+d` yalnızca `n = tümü`. Kesilen her şey raporda açıkça yazılır.
Lojistik eğrisi, video kontrolü ve `Z vs H` / `Zd vs Hb` istatistiği **kesilmez**.

## M2b.9 Kapsam dışı
Karşıtsal / diğer SSL yöntemleri, kodlayıcının etiketle ince ayarı (fine-tuning), GP sınıflandırıcı ile değerlendirme, sıcaklık
ölçekleme, IPP döngüsüne bağlama (M5), UMAP/t-SNE, yeni bağımlılık, mevcut `features/*.py` ve `models/*` değişikliği.

## M2b.10 KARARLAR (2026-12-12)
Claude Code ve Emre denetimiyle kesinleştirilen tasarım kararları:
1. **Girdi maskesi:** M2b maskesi `isfinite(bathy) & isfinite(bs)` olarak onaylandı. M2a yeniden üretilmez; `valid.tif` kapsamına
   ilişkin sınırlılık notu §4'e eklendi (etiket kapsamı ≈ sonar kapsamı, etki ihmal edilebilir).
2. **SSL doğrulama alanı:** Eğitim = HMB `train` karo izleri, checkpoint seçimi = HMB `val` karo izleri — onaylandı.
3. **Metrik önceliği:** NLL birincil, doğruluk (ACC) ikincil — onaylandı.
4. **`C` ızgarası:** Yeni koşularda `{0.001, 0.01, 0.1, 1, 10, 100, 1000}` kullanılır; §M2b.7.6 M2a yeniden üretim kontrolü eski
   ızgarayla (`{0.001, …, 100}`) yapılır.
5. **Doğrulama etiket bütçesi:** Her `n` için `C` ve ensemble `weight_decay` seçimi HMB `val`'dan tohumlu çekilen `min(n, |val|)`
   boyutlu alt kümeyle yapılır (`n = tümü` için tüm `val`); gerekçe §M2b.7.2'de.
6. **Geçersiz piksel doldurma:** Geçersiz pikseller `0.0` ile doldurulur, ek maske kanalı verilmez — onaylandı.
7. **Ensemble `weight_decay` ızgarası:** Ajan en fazla 3 değer önerir, yalnızca (5)'teki `val` alt kümesiyle seçer ve raporda gerekçelendirir.
