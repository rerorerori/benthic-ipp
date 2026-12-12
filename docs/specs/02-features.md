# M2 — Öznitelikler (TASLAK — M2a El Yapımı Terrain & Backscatter)

> **Durum:** TASLAK (AG-M2a sırasında yazıldı; Claude Code denetimi sonrası kesinleştirilir).
> M2b (öz-denetimli CNN kodlayıcı) ayrı alt görev olarak bu spesifikasyona eklenecektir.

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
