# M2a — El Yapımı Terrain ve Backscatter Öznitelikleri Raporu (`antigravity/m2a-handcrafted-features`)

## 1. Özet
- `data/processed/<blok>/{bathy,bs,valid}.tif` (5 m, `EPSG:32610`) üzerinden 17 bantlı çok ölçekli terrain + backscatter öznitelik yığını üreten saf, vektörize `src/benthic/features/` modülleri (`terrain.py`, `backscatter.py`, `stack.py`) ve `scripts/make_features.py` geliştirildi (`label.tif` ve `bs_source.tif` hiçbir aşamada öznitelik olarak kullanılmadı).
- Varsayılan ölçekler `configs/features.yaml` içinde `radii_px = [3, 9]` (15 m, 45 m) ve `bpi_inner_radii_px = [1, 3]` olarak tanımlandı; pencere geçerli piksel oranı `< 0.50` ise `NaN` atanır ve tam geçerlilik maskesi `feat_valid.tif` olarak yazılır.
- Tam blok CPU işlem süreleri: Half Moon Bay (3580×3174) **37.48 s**, Bodega Head (3541×3541) **40.73 s** (`< 5 dk` hedefinin çok altında).
- Tüm analitik ve gerçek veri testleri yeşildir (`ruff` temiz, `86 passed` birim testi, `4 passed` gerçek veri testi); `docs/specs/02-features.md` taslak olarak yazıldı.

---

## 2. Değiştirilen / Eklenen Dosyalar

Sadece görevde izin verilen dosyalar eklendi (`src/benthic/models/*`, `ipp/*`, `data/*`, `configs/label_map.yaml`, `data_manifest.yaml` değiştirilmedi):
- `src/benthic/features/__init__.py`
- `src/benthic/features/terrain.py` — Horn (1981) 3×3 eğim & bakı (`sin`/`cos`), Zevenbergen & Thorne (1987) plan/profil eğrilikleri, Sappington et al. (2007) çok ölçekli VRM, Lundblad et al. (2006) dairesel halka BPI
- `src/benthic/features/backscatter.py` — FFT tabanlı dairesel ortalama/popülasyon std ve hibrit (C `median_filter` + kenar parçalı `nanmedian`) tam NaN-duyarlı medyan
- `src/benthic/features/stack.py` — 17 bant yığınlama, `feat_valid`, `features.tif` + `feat_valid.tif` + `features_meta.json` yazımı
- `scripts/make_features.py` — CLI giriş noktası + `LogisticBaseline` doğrusal sonda tanılama
- `configs/features.yaml` — pencere yarıçapları, geçerlilik eşiği, sonda C ızgarası
- `tests/test_features_handcrafted.py` ve `tests/test_features_real.py` — T2.1–T2.5
- `docs/specs/02-features.md` — M2a taslak spesifikasyonu
- `docs/reports/antigravity-m2a-handcrafted-features.md` — bu rapor

*(Git dışı üretilen veri çıktıları: `data/processed/{offshore_half_moon_bay,offshore_bodega_head}/{features.tif,feat_valid.tif,features_meta.json}`, `results/m2a/linear_probe.json`.)*

---

## 3. Test Tablosu

| ID | Durum | Ölçülen | Beklenen | Tolerans |
|---|---|---|---|---|
| **T2.1** Eğik düzlem `z = a·x + b·y` (4 eğim) | PASS | `slope_deg`, `aspect_sin`, `aspect_cos`, `curv_plan=0`, `curv_profile=0`, `bpi_r3/r9=0`, `vrm_r3/r9=0` iç piksellerde tam eşleşti | Analitik formüller (`atan(sqrt(a²+b²))`, `-a/‖∇z‖`, `-b/‖∇z‖`, `0`) | `1e-6` |
| **T2.1b** Düz zemin | PASS | `slope_deg=0`, `aspect_sin=0`, `aspect_cos=0`, `curv=0`, `vrm=0` | Hepsi `0.0` | `1e-6` |
| **T2.2** Düz zemin + tek çukur (`-8 m`) | PASS | Çukur merkezinde `bpi_r3 = bpi_r9 = -8.0 < 0`; halka dışında `0.0` | Merkezde `-8.0 < 0`, çevrede `0.0` | `1e-6` |
| **T2.3** Sabit backscatter (`1234.5`) | PASS | `bs_std_r3 = bs_std_r9 = 0.0`, `bs_mean = bs_median = 1234.5` | `std = 0`, `mean = median = 1234.5` | `1e-6` |
| **T2.4** NaN / `< %50` geçerlilik sınırı (`r=3`, 29 hücre) | PASS | `14/29` (%48.3) → `NaN` & `feat_valid=False`; `15/29` (%51.7) → elle `mean/std/median` ile birebir eşit | `< 0.50 → NaN`, `≥ 0.50 →` sonlu ve tam | `1e-6` |
| **T2.4b** Sentetik GeoTIFF yazım/okuma döngüsü | PASS | 17 bant, `descriptions == meta["band_names"]`, `feat_valid` içinde 0 NaN | Meta ve GeoTIFF birebir uyumlu | — |
| **T2.5** (`@pytest.mark.data`) Gerçek bloklar (HMB + Bodega) | PASS | İki blokta da 17 bant, `ds.descriptions == band_names`, `feat_valid` içinde tüm bantlar sonlu, CRS/dönüşüm `bathy.tif` ile özdeş; HMB süre `37.48 s` | Meta uyumlu, `label`/`bs_source` yok, HMB `< 300 s` | `< 300 s` |

---

## 4. Gerçek Veri Özetleri

### 4.1 Üretim Süreleri ve Geçerlilik
| Blok | Boyut (H×W) | Bant | `input_valid` | `feat_valid` | Korunma (%) | CPU Süresi (s) |
|---|---:|---:|---:|---:|---:|---:|
| `offshore_half_moon_bay` | 3580×3174 | 17 | 5,077,387 | 5,051,116 | 99.48 | **37.48** |
| `offshore_bodega_head` | 3541×3541 | 17 | 5,565,854 | 5,536,308 | 99.47 | **40.73** |

### 4.2 Half Moon Bay — Sınıf Başına Öznitelik Ortalamaları (`feat_valid`, n = 5,051,116)
Sınıf piksel sayıları: Sınıf 0 = `2,845,842`, Sınıf 1 = `1,040,579`, Sınıf 2 = `1,164,695`.

| Bant | Sınıf 0 Ort. (`± std`) | Sınıf 1 Ort. (`± std`) | Sınıf 2 Ort. (`± std`) |
|---|---:|---:|---:|
| `depth` | `-35.9982 (±11.6920)` | `-30.7747 (±11.9751)` | `-20.6746 (±8.2296)` |
| `slope_deg` | `0.3601 (±0.2339)` | `1.0307 (±0.7129)` | `4.7456 (±4.3207)` |
| `aspect_sin` | `-0.6691 (±0.4546)` | `-0.4107 (±0.6255)` | `-0.1271 (±0.6927)` |
| `aspect_cos` | `-0.2586 (±0.5280)` | `-0.1951 (±0.6341)` | `-0.0540 (±0.7079)` |
| `curv_plan` | `-0.000015 (±0.001035)` | `0.000205 (±0.003191)` | `-0.002170 (±0.019202)` |
| `curv_profile` | `0.000021 (±0.001385)` | `-0.000452 (±0.004588)` | `-0.001722 (±0.024778)` |
| `vrm_r3` | `0.000031 (±0.000295)` | `0.000293 (±0.001046)` | `0.004096 (±0.006667)` |
| `vrm_r9` | `0.000092 (±0.000685)` | `0.000629 (±0.001819)` | `0.005140 (±0.006562)` |
| `bpi_r3` | `0.000397 (±0.037000)` | `-0.021211 (±0.122133)` | `0.016977 (±0.556618)` |
| `bpi_r9` | `-0.003379 (±0.112297)` | `-0.077391 (±0.306299)` | `0.075911 (±0.944351)` |
| `bs` | `-0.2390 (±0.5229)` | `0.5052 (±0.6777)` | `0.4938 (±0.5778)` |
| `bs_mean_r3` | `-0.2328 (±0.4930)` | `0.4955 (±0.6227)` | `0.4870 (±0.5064)` |
| `bs_std_r3` | `0.1573 (±0.0924)` | `0.2392 (±0.1382)` | `0.2585 (±0.1489)` |
| `bs_median_r3` | `-0.2353 (±0.4981)` | `0.5031 (±0.6407)` | `0.5067 (±0.5147)` |
| `bs_mean_r9` | `-0.2186 (±0.4807)` | `0.4692 (±0.5918)` | `0.4752 (±0.4880)` |
| `bs_std_r9` | `0.2043 (±0.1200)` | `0.3202 (±0.1508)` | `0.3156 (±0.1469)` |
| `bs_median_r9` | `-0.2273 (±0.4882)` | `0.4858 (±0.6196)` | `0.5032 (±0.4991)` |

### 4.3 Doğrusal Sonda (`LogisticBaseline`, HMB `tiles_offshore_half_moon_bay.csv` bölmesi)
- Eğitim: HMB `train` (`n = 8,834`), `C` seçimi: HMB `val` (`n = 3,009`, en düşük NLL, `C ∈ {0.001, 0.01, 0.1, 1, 10, 100}`, `seed = 42`).
- HMB `test` kümesinde 3,065 karodan 4 karo merkezi 3×3 kenar bandında `feat_valid == False` olduğu için `n = 3,061` ile değerlendirildi; `hmb_val` (`3,009/3,009`) ve `bodega_test` (`21,052/21,052`) eksiksizdir.

| Varyant | Bant Sayısı | Seçilen `C` | Küme | `n` | ACC | Makro F1 | NLL | ECE |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| Tüm öznitelikler | 17 | `100.0` | HMB `val` | 3,009 | 0.8458 | 0.7962 | 0.3641 | 0.0198 |
| Tüm öznitelikler | 17 | `100.0` | HMB `test` | 3,061 | 0.8406 | 0.7662 | 0.3408 | 0.0362 |
| Tüm öznitelikler | 17 | `100.0` | Bodega Head `test` | 21,052 | 0.7804 | 0.6864 | 0.5406 | 0.0438 |
| Yalnızca batimetri | 10 | `1.0` | HMB `val` | 3,009 | 0.8335 | 0.7649 | 0.4404 | 0.0258 |
| Yalnızca batimetri | 10 | `1.0` | HMB `test` | 3,061 | 0.8314 | 0.7288 | 0.4401 | 0.0220 |
| Yalnızca batimetri | 10 | `1.0` | Bodega Head `test` | 21,052 | 0.8124 | 0.7098 | 0.5229 | 0.0686 |

---

## 5. Komut Çıktıları (AG-00 #4)

```text
> uv run ruff check .
All checks passed!

> uv run pytest -q
........................................................................ [ 83%]
..............                                                           [100%]
86 passed, 4 deselected, 13 warnings in 43.59s

> uv run pytest -m data -q
....                                                                     [100%]
4 passed, 86 deselected, 2 warnings in 9.34s

> uv run python scripts/make_features.py --config configs/features.yaml --probe
[offshore_half_moon_bay] bands=17 feat_valid=5051116/5077387 (99.48%) elapsed=37.48s
[offshore_bodega_head] bands=17 feat_valid=5536308/5565854 (99.47%) elapsed=40.73s
Saved linear probe summary to results\m2a\linear_probe.json
=== all_features (D=17, best C=100.0) ===
  hmb_val     (n= 3009): acc=0.8458 macro_f1=0.7962 nll=0.3641 ece=0.0198
  hmb_test    (n= 3061): acc=0.8406 macro_f1=0.7662 nll=0.3408 ece=0.0362
  bodega_test (n=21052): acc=0.7804 macro_f1=0.6864 nll=0.5406 ece=0.0438
=== bathy_only (D=10, best C=1.0) ===
  hmb_val     (n= 3009): acc=0.8335 macro_f1=0.7649 nll=0.4404 ece=0.0258
  hmb_test    (n= 3061): acc=0.8314 macro_f1=0.7288 nll=0.4401 ece=0.0220
  bodega_test (n=21052): acc=0.8124 macro_f1=0.7098 nll=0.5229 ece=0.0686
```

---

## 6. AÇIK SORULAR / Varsayımlar
1. **3×3 sonlu fark kenar kuralı:** Çok ölçekli pencere özniteliklerinde (VRM, BPI, backscatter istatistikleri) `< 0.50` geçerlilik kuralı tam uygulanmıştır. 3×3 türevlerde (`slope_deg`, `aspect_sin/cos`, `curv_plan/profile`) nodata sınırında yapay eğim üretmemek için 9/9 geçerli komşu şartı uygulanmıştır (HMB `feat_valid` korunumu %99.48; HMB test karolarında 4/3065 merkez bu 1 piksellik kenara denk gelmiştir).
2. **BPI iç yarıçapı (`bpi_inner_radii_px: [1, 3]`):** Lundblad et al. (2006) halka tanımı için `radii_px = [3, 9]` ile eşleşen `bpi_inner_radii_px = [1, 3]` seçilip `configs/features.yaml`'a konmuştur; farklı iç yarıçap istenirse yalnızca config değişir.
3. **VRM ve backscatter pencere şekli:** Tüm çok ölçekli özniteliklerde yön izotropisi için dairesel disk (`dx² + dy² ≤ r²`) kullanılmıştır.
4. **`feat_valid` depolama biçimi:** 17 `float32` öznitelik bandını temiz tutmak için `feat_valid` ayrı bir `uint8` GeoTIFF (`feat_valid.tif`) olarak `features.tif` yanına yazılmıştır (M1b `valid.tif` düzeniyle tutarlı).
5. **Doğrusal sonda `C` ızgarası:** `all_features` varyantında seçilen `C = 100.0` ızgaranın üst ucundadır (`C=1.0: 0.3647`, `C=10.0: 0.3642`, `C=100.0: 0.3641` — neredeyse düzleşmiş). Daha geniş bir `C` ızgarası gerekip gerekmediği Claude Code incelemesinde değerlendirilebilir.

---

## 7. Bir Sonraki Adım Önerisi
1. Claude Code'un `docs/specs/02-features.md` taslağını ve `antigravity/m2a-handcrafted-features` dalını denetleyip `main`'e birleştirmesi.
2. Ardından M2b (öz-denetimli CNN kodlayıcı + doğrusal sonda karşılaştırması) veya M3 modellerinin bu 17 el yapımı öznitelik (ve yalnızca batimetri alt kümesi) üzerinde gerçek veriyle eğitilmesi.
