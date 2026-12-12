# AG-03 Raporu — M1b: İndirme, Hizalama, Karo ve Mekânsal Bölme

- **Branch:** `antigravity/m1b-data-align`
- **Taban:** `main` (`cd6ecc9`, M0 + M1a birleştirilmiş)
- **Spec:** `docs/specs/01-data.md` §3–5

## 1. Emre İçin Özet (5 satır)

1. **Sınıf oranları (Spec §2.2, her sınıf ≥ %3):** İki blok da ölçütü rahatlıkla karşılıyor — **Half Moon Bay (dev):** sınıf 0 `%56.31`, sınıf 1 `%20.60`, sınıf 2 `%23.09` (`126.93 km²`); **Bodega Head (test):** sınıf 0 `%69.29`, sınıf 1 `%15.28`, sınıf 2 `%15.44` (`139.15 km²`).
2. **Bağımsız video × SeafloorCharacter uyumu:** **Half Moon Bay** genel uyum **`%54.99`** (`n = 1082` eşleşen nokta; 2 `shell hash` harita dışı), **Bodega Head** genel uyum **`%69.49`** (`n = 272` eşleşen nokta; 83 boş `""` harita dışı, blok içinde `gravel`/`cobble` yok). HMB'deki düşük uyumun ana nedeni video'da `rock`/`sand` olan 359 noktanın SeafloorCharacter'da ara sınıf 1 (`smooth_high_bs`) çıkmasıdır.
3. **Datum / CRS bulgusu:** Her iki bloğun da batimetrisi gerçekte **NAD83 / UTM 10N (`EPSG:26910`)**, backscatter ve SeafloorCharacter katmanları ise **WGS 84 / UTM 10N (`EPSG:32610`)** çıktı. PROJ `NAD83 to WGS 84 (1)` (`ellps=GRS80 -> WGS84`, doğruluk `4.0 m`, ballpark değil) kullandı; Kaliforniya'daki ~1–2 m kayma 5 m ızgarada kabul edilebilir.
4. **Sensör ek yerleri ve şerit izleri:** HMB'de Reson 7125 (%70.90) / Reson 8101 (%29.10) ek yerinde (13 141 piksel, %53.86 sınıf 2) hafif parlaklık basamağı var; Bodega Head'de Reson 8101 (%76.75) üzerinde belirgin nadir/şerit izleri ve SWATHplus (%21.09) / Reson 7125 (%2.17) ek yerleri (15 865 piksel) görülüyor. Her iki blokta da survey içi büyük veri boşluğu yok.
5. **Teknik notlar:** Video shapefile'larındaki `MAJOR_GEO` değerleri gerçekte küçük harfliydi (`video.py` büyük/küçük harf duyarsız eşlendi). Ayrıca `.gitignore`'daki `data/` satırı `src/benthic/data/` dizinini de yoksaydığı için `.gitignore`'a dokunmadan `git add -f` kullanıldı (`AÇIK SORULAR` §9'a bakınız).

---

## 2. Değiştirilen/eklenen dosyalar (`git diff --stat main...HEAD`)

```text
 configs/data.yaml                               |  23 ++
 docs/reports/antigravity-m1b-data-align.md      | (bu rapor dosyası)
 pyproject.toml                                  |   1 +
 results/figures/data_offshore_bodega_head.png   | Bin 0 -> 247858 bytes
 results/figures/data_offshore_half_moon_bay.png | Bin 0 -> 256587 bytes
 scripts/download.py                             |  53 ++++
 scripts/prepare_data.py                         | 313 +++++++++++++++++++
 src/benthic/data/__init__.py                    |  64 ++++
 src/benthic/data/align.py                       | 384 ++++++++++++++++++++++++
 src/benthic/data/download.py                    | 201 +++++++++++++
 src/benthic/data/habitat.py                     |  66 ++++
 src/benthic/data/labels.py                      | 157 ++++++++++
 src/benthic/data/mosaic.py                      | 183 +++++++++++
 src/benthic/data/split.py                       | 105 +++++++
 src/benthic/data/tiles.py                       | 167 +++++++++++
 src/benthic/data/video.py                       | 189 ++++++++++++
 tests/conftest.py                               |  69 +++++
 tests/test_data_align.py                        | 190 ++++++++++++
 tests/test_data_download.py                     | 152 ++++++++++
 tests/test_data_labels.py                       | 195 ++++++++++++
 tests/test_data_real.py                         |  87 ++++++
 tests/test_data_tiles.py                        | 103 +++++++
 uv.lock                                         |  21 ++
```

*(Commit sonrası tam `git diff --stat main...HEAD` çıktısı sohbet yanıtında birebir yer almaktadır.)*

---

## 3. İndirilen dosyalar (`configs/data_manifest.yaml`, 13 dosya, toplam 257.96 MiB)

Tüm dosyalar `Content-Length` ile bayt-bayt doğrulandı, `data/raw/<blok>/SHA256SUMS` yazıldı ve zip-slip denetiminden geçirilerek açıldı.

| Blok | Dosya | Boyut (B) | Boyut (MiB) | SHA256 |
|---|---|---:|---:|---|
| `offshore_half_moon_bay` | `Bathymetry_OffshoreHalfMoonBay.zip` | 117,417,285 | 111.98 | `a795d1dc482a0c81d5a12d8680554b9f37acb64241864d4772906912bfa53d27` |
| `offshore_half_moon_bay` | `BackscatterA_8101_OffshoreHalfMoonBay.zip` | 11,249,794 | 10.73 | `937aacf52f46e9e58061c7e26a986081fed9b2a91ebd7130549b76d67c58db2f` |
| `offshore_half_moon_bay` | `BackscatterB_7125_OffshoreHalfMoonBay.zip` | 25,032,372 | 23.87 | `607eb3988928c913c895da295e48c55bfd74f0d9dfb635ddb4cd2e5a9f24c296` |
| `offshore_half_moon_bay` | `SeafloorCharacter_OffshoreHalfMoonBay.zip` | 3,393,850 | 3.24 | `eb90a9b78b60d9ae11f1c464e37659360a45e19c52fb655983d21f63ab351025` |
| `offshore_half_moon_bay` | `Habitat_OffshoreHalfMoonBay.zip` | 2,815,790 | 2.69 | `58f99975808c8d311a048a306753cae413cf15e347b224011b7f3eee7f5db49e` |
| `offshore_half_moon_bay` | `f307nc_video_observations.zip` | 259,539 | 0.25 | `5a524a75155d953ac7b0808213741c9f0681d63a2c4f682fc39238413dec1d07` |
| `offshore_bodega_head` | `Bathymetry_OffshoreBodegaHead.zip` | 50,548,187 | 48.21 | `77175d106076709b8c8aeb12b2a38a25b19d0259c4bf5fa11ee93ef02458af60` |
| `offshore_bodega_head` | `BackscatterA_8101_OffshoreBodegaHead.zip` | 43,753,173 | 41.73 | `c545ebb87298d8ff5f392643fa592fb4d61cf9060a48851e6f7f5d57e16a2d62` |
| `offshore_bodega_head` | `BackscatterB_7125_OffshoreBodegaHead.zip` | 1,693,442 | 1.61 | `bba23d904f49595de094ea9266359fdead2d1a8c1c9e6b682498dbc79a913f86` |
| `offshore_bodega_head` | `BackscatterC_Swath_OffshoreBodegaHead.zip` | 11,338,311 | 10.81 | `55b19633a6de3783bc054fe1506055e711c6dbc37e5e69044bc9ba527f539fc6` |
| `offshore_bodega_head` | `SeafloorCharacter_OffshoreBodegaHead.zip` | 2,184,077 | 2.08 | `eb4868872e954b883d74e39fed53e5baf5dc698324896fc1f314671a3e1116f0` |
| `offshore_bodega_head` | `Habitat_OffshoreBodegaHead.zip` | 627,345 | 0.60 | `2d25f69824d73c36c3b0b1e450eed86de7237c86e62c7c1135ae8e9c8aeae71a` |
| `offshore_bodega_head` | `l908nc_video_observations.zip` | 182,145 | 0.17 | `4970e9a26395cdf47868d72dab37ce1732eef4c65ea0fbb304a557ef5214d902` |

---

## 4. Girdi raster envanteri ve CRS dönüşümü (`rasterio` ile okundu)

| Blok | Katman | Dosya | Gerçek CRS | dtype | nodata | Boyut (W×H, çöz.) | Değer aralığı `[min, max]` | Kapsam `[left, bottom, right, top]` (m) |
|---|---|---|---|---|---|---|---|---|
| HMB | `bathy` | `Bathymetry_OffshoreHalfMoonBay.tif` | `EPSG:26910` (NAD83 / UTM 10N) | `float32` | `-3.402823e+38` | `8971×8981` (`2×2 m`) | `[-55.1309, -1.6559]` | `[535600.00, 4137778.00, 553542.00, 4155740.00]` |
| HMB | `label` | `SeafloorCharacter_OffshoreHalfMoonBay.tif` | `EPSG:32610` (WGS 84 / UTM 10N) | `uint8` | `null` (`0` nodata) | `7939×8951` (`2×2 m`) | `[0, 14]` (VAT: 8 satır doğrulandı) | `[536295.38, 4137833.70, 552173.38, 4155735.70]` |
| HMB | `backscatter:Reson 8101` | `BackscatterA_8101_OffshoreHalfMoonBay.tif` | `EPSG:32610` | `uint8` | `255` | `8975×8980` (`2×2 m`) | `[0, 254]` | `[535610.00, 4137800.00, 553560.00, 4155760.00]` |
| HMB | `backscatter:Reson 7125` | `BackscatterB_7125_OffshoreHalfMoonBay.tif` | `EPSG:32610` | `uint8` | `255` | `8975×8980` (`2×2 m`) | `[0, 254]` | `[535610.00, 4137800.00, 553560.00, 4155760.00]` |
| Bodega | `bathy` | `Bathymetry_OffshoreBodegaHead.tif` | `EPSG:26910` (NAD83 / UTM 10N) | `float32` | `-3.402823e+38` | `8865×8860` (`2×2 m`) | `[-82.9000, +0.3500]` | `[484920.00, 4233780.00, 502650.00, 4251500.00]` |
| Bodega | `label` | `SeafloorCharacter_OffshoreBodegaHead.tif` | `EPSG:32610` (WGS 84 / UTM 10N) | `uint8` | `0` | `8865×8855` (`2×2 m`) | `[1, 63]` (VAT: 15 satır doğrulandı) | `[484903.78, 4233782.97, 502633.78, 4251492.97]` |
| Bodega | `backscatter:Reson 8101` | `BackscatterA_8101_OffshoreBodegaHead.tif` | `EPSG:32610` | `int32` | `-2147483648` | `8866×8861` (`2×2 m`) | `[0, 254]` | `[484918.84, 4233778.55, 502650.84, 4251500.55]` |
| Bodega | `backscatter:Reson 7125` | `BackscatterB_7125_OffshoreBodegaHead.tif` | `EPSG:32610` | `int32` | `-2147483648` | `8866×8861` (`2×2 m`) | `[0, 254]` | `[484918.84, 4233778.55, 502650.84, 4251500.55]` |
| Bodega | `backscatter:SWATHplus` | `BackscatterC_Swath_OffshoreBodegaHead.tif` | `EPSG:32610` | `int32` | `-2147483648` | `8866×8861` (`2×2 m`) | `[0, 253]` | `[484918.84, 4233778.55, 502650.84, 4251500.55]` |

- **NAD83 (`EPSG:26910`) → WGS 84 (`EPSG:32610`) PROJ dönüşümü** (her iki bloğun batimetrisi için):
  - Açıklama: `Inverse of UTM zone 10N + NAD83 to WGS 84 (1) + UTM zone 10N`
  - PROJ pipeline: `proj=pipeline step inv proj=utm zone=10 ellps=GRS80 step proj=utm zone=10 ellps=WGS84`
  - Doğruluk: `4.0 m`, `best_available = True`, `is_ballpark = False`.
  - Diğer tüm rasterler zaten `EPSG:32610` olduğu için `Identity (noop)`.

---

## 5. Hizalanmış 5 m ızgaralar, geçerli alan, sınıf dağılımı ve backscatter mozaiği

### 5.1 Geçerli alan ve sınıf dağılımı (üç katmanın kesişimi `valid == 1`)

| Blok | Hedef 5 m ızgara (W×H) | Kapsam (`EPSG:32610`) | Geçerli piksel | Geçerli alan (km²) | Sınıf 0 (`smooth_low_bs`) | Sınıf 1 (`smooth_high_bs`) | Sınıf 2 (`rugose`) |
|---|---|---|---:|---:|---:|---:|---:|
| `offshore_half_moon_bay` (dev) | `3174×3580` | `[536300, 4137835, 552170, 4155735]` | 5,077,387 | **126.9347** | 2,859,025 (**%56.31**) | 1,045,989 (**%20.60**) | 1,172,373 (**%23.09**) |
| `offshore_bodega_head` (test) | `3541×3541` | `[484925, 4233785, 502630, 4251490]` | 5,565,854 | **139.1464** | 3,856,413 (**%69.29**) | 850,348 (**%15.28**) | 859,093 (**%15.44**) |

*(Yuvarlama: alan 4 ondalık, yüzdeler 2 ondalık. USGS OFR referanslarıyla uyumlu: HMB Sheet 5 `%56.5 / %21.0 / %22.6`; Bodega Tablo 1 `%69.3 / — / %15.2`.)*

### 5.2 Backscatter mozaiği, normalizasyon parametreleri ve ek yeri analizi

| Blok | `bs_source` | Sensör | Dosya | Hedef geçerli px | Mozaik px | Pay (%) | Medyan | Q25 | Q75 | IQR |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| HMB | `0` | Reson 7125 | `BackscatterB_7125_OffshoreHalfMoonBay.tif` | 3,607,294 | 3,607,294 | 70.90 | 139.40 | 122.80 | 169.16 | 46.36 |
| HMB | `1` | Reson 8101 | `BackscatterA_8101_OffshoreHalfMoonBay.tif` | 1,616,525 | 1,480,703 | 29.10 | 156.80 | 110.88 | 190.76 | 79.88 |
| Bodega | `0` | Reson 8101 | `BackscatterA_8101_OffshoreBodegaHead.tif` | 4,356,662 | 4,356,662 | 76.75 | 140.66 | 117.35 | 157.53 | 40.19 |
| Bodega | `1` | SWATHplus | `BackscatterC_Swath_OffshoreBodegaHead.tif` | 1,282,613 | 1,197,033 | 21.09 | 133.25 | 113.74 | 152.61 | 38.87 |
| Bodega | `2` | Reson 7125 | `BackscatterB_7125_OffshoreBodegaHead.tif` | 215,220 | 123,067 | 2.17 | 155.63 | 144.99 | 168.72 | 23.73 |

- **Ek yeri (4-komşulu sensör sınırı) etiket dağılımı:**
  - **HMB:** 13,141 piksel → sınıf 0: 3,701 (`%28.16`), sınıf 1: 2,362 (`%17.97`), sınıf 2: 7,078 (`%53.86`) *(sığ kayalık/açık deniz geçiş hattında yer aldığı için sınıf 2 ağırlıklı)*.
  - **Bodega Head:** 15,865 piksel → sınıf 0: 8,740 (`%55.09`), sınıf 1: 1,593 (`%10.04`), sınıf 2: 5,532 (`%34.87`).

---

## 6. Bağımsız kontrol katmanları: Video gözlemleri ve Habitat envanteri

### 6.1 Video gözlemleri (`video_obs.csv`) ve karışıklık matrisleri

#### Half Moon Bay (`F307NC_video_observations.shp`, CRS: `WGS 84`)
- Toplam nokta: `2,790` | Blok kapsamında: `1,084` | Geçerli raster üzerinde: `1,084` | Eşleşen (`video_class >= 0 & sc_class >= 0`): **`1,082`**
- Blok içi `MAJOR_GEO` değerleri (tam liste): `rock` (532), `sand` (422), `boulder` (52), `cobble` (46), `mud` (26), `gravel` (4), **`shell hash` (2 → haritada yok, `video_class = -1`)**.
- Karışıklık matrisi (satır: `video_class`, sütun: `SeafloorCharacter` 5 m sınıfı) — **Genel uyum: `%54.99`** (`595 / 1,082`):

| Video \ SeafloorCharacter | SC 0 (`smooth_low_bs`) | SC 1 (`smooth_high_bs`) | SC 2 (`rugose`) | Satır toplam |
|---|---:|---:|---:|---:|
| **Video 0** (`mud`, `sand`) | **250** | 155 | 43 | 448 |
| **Video 1** (`gravel`, `cobble`) | 12 | **21** | 17 | 50 |
| **Video 2** (`boulder`, `rock`) | 56 | 204 | **324** | 584 |

#### Bodega Head (`L908NC_video_observations.shp`, CRS: `WGS 84`)
- Toplam nokta: `1,917` | Blok kapsamında: `355` | Geçerli raster üzerinde: `355` | Eşleşen: **`272`**
- Blok içi `MAJOR_GEO` değerleri (tam liste): `rock` (131), `sand` (104), **`""` boş (83 → haritada yok, `video_class = -1`)**, `mud` (24), `boulder` (13). *(Tüm shapefile genelinde `gravel`: 11, `cobble`: 8 nokta var ancak blok kapsamına düşen 0.)*
- Karışıklık matrisi (satır: `video_class`, sütun: `SeafloorCharacter` 5 m sınıfı) — **Genel uyum: `%69.49`** (`189 / 272`):

| Video \ SeafloorCharacter | SC 0 (`smooth_low_bs`) | SC 1 (`smooth_high_bs`) | SC 2 (`rugose`) | Satır toplam |
|---|---:|---:|---:|---:|
| **Video 0** (`mud`, `sand`) | **74** | 42 | 12 | 128 |
| **Video 1** (`gravel`, `cobble`) | 0 | **0** | 0 | 0 |
| **Video 2** (`boulder`, `rock`) | 2 | 27 | **115** | 144 |

### 6.2 Habitat poligonları `.dbf` envanteri (rasterleştirme ve eşleme yapılmadı)

- **Half Moon Bay** (`Habitat_OffshoreHalfMoonBay.dbf`, `613` kayıt):
  - **Alan adları (16):** `Id, HabCode, Hab_Type, Mega_ID, Mega, Ind_ID, Ind, Mes_Mac_ID, Mes_Mac, Mod_ID, Mod, Hab_Desc, Sed_ID, Sed, area_m2, ET_ID`
  - **`Ind` (5 benzersiz):** `hard` (269), `soft` (171), `mixed` (137), `<NULL>` (33), `hard substrate` (3)
  - **`Hab_Type` (11 benzersiz):** `Deformed sedimentary bedrock outcrop` (261), `Sediment overlying bedrock` (137), `Rippled scour depressions (sand/gravel)` (129), `Unconsolidated sediment (sand)` (38), `Boulders or pinnacles surrounded by unconsolidated sediment` (22), `Flat, differentially eroded, and deformed sedimentary bedrock outcrop` (8), `Hummocky sediment` (8), `Exposed granite bedrock outcrop` (3), `Sediment covered bedrock` (3), `Unconsolidated sediment (sand and gravel)` (3), `Possible dredge spoils` (1)
  - **`Sed` (4 benzersiz):** `<NULL>` (435), `sand/gravel` (132), `sand` (38), `Sand, coarse sand, and gravel` (8)

- **Bodega Head** (`Habitat_OffshoreBodegaHead.dbf`, `635` kayıt):
  - **Alan adları (18):** `OBJECTID, Hab_Code, Hab_Type, Mega_ID, Mega, Ind_ID, Ind, Sed_ID, Sed, Mes_Mac_ID, Mes_Mac, Mod_ID, Mod, Hab_Desc, Area, Type, Shape_Leng, Shape_Area`
  - **`Ind` (3 benzersiz):** `hard` (411), `soft` (166), `mixed` (58)
  - **`Hab_Type` (19 benzersiz):** `Boulder or pinnacle (sedimentary)` (156), `Boulder or pinnacle (granite)` (147), `Mobile sediment depression (coarse sand/gravel)` (95), `Granitic bedrock` (62), `Sediment covered granitic bedrock` (42), `Sedimentary bedrock outcrop` (40), `Unconsolidated sediment (fine sand/mud), predominantly rippled` (23), `Unconsolidated dynamic mound of sediment (sand/mud)` (21), `Mixed habitat of sedimentary boulders or pinnacles, with unconsolidated sediment` (14), `Hummocky mound in soft unconsolidated sediment (sand and mud)` (7), `Depression in soft, unconsolidated sediment` (6), `Unconsolidated sediment (sand/gravel), predominantly rippled` (5), `Groin or jetty` (3), `Anthropogenic - dredged channel` (3), `Unconsolidated sediment (sand), predominantly rippled` (3), `Volcanic sedimentary bedrock outcrop` (3), `Sediment covered sedimentary bedrock` (2), `Sediment waves` (2), `Current scour in unconsolidated coarse sediment` (1)
  - **`Sed` (8 benzersiz):** `boulder` (317), `<NULL>` (161), `coarse sand/gravel` (95), `fine sand/mud` (28), `mud` (16), `sand/mud` (7), `sand/gravel` (6), `sand` (5)

---

## 7. Karo ve mekânsal bölme tablosu (`configs/data.yaml`: `patch_px=32`, `stride_px=16`, `min_valid_frac=0.9`, `block_m=1000`, `seed=42`)

| Blok | Küme | Karo sayısı | Sınıf 0 | Sınıf 1 | Sınıf 2 |
|---|---|---:|---:|---:|---:|
| `offshore_half_moon_bay` (dev) | `train` | 8,834 | 4,919 (%55.68) | 1,853 (%20.98) | 2,062 (%23.34) |
| `offshore_half_moon_bay` (dev) | `val` | 3,009 | 1,465 (%48.69) | 592 (%19.67) | 952 (%31.64) |
| `offshore_half_moon_bay` (dev) | `test` (bölge içi) | 3,065 | 2,086 (%68.06) | 576 (%18.79) | 403 (%13.15) |
| `offshore_half_moon_bay` (dev) | **Toplam** | **14,908** | 8,470 | 3,021 | 3,417 |
| `offshore_bodega_head` (test) | `test` (bölge dışı) | **21,052** | 14,651 (%69.59) | 3,186 (%15.13) | 3,215 (%15.27) |

- HMB `train` / `val` / `test` arasında **0 ortak piksel** (`verify_no_pixel_overlap == True`, T1.8 içinde tüm 14,908 karo üzerinde doğrulandı).
- **Önizleme PNG dosyaları:**
  - `results/figures/data_offshore_half_moon_bay.png` — `256,587 B` (`250.6 KiB`, `< 1 MiB`)
  - `results/figures/data_offshore_bodega_head.png` — `247,858 B` (`242.0 KiB`, `< 1 MiB`)

---

## 8. Test tablosu ve komut çıktıları

| ID | Durum | Ölçülen | Beklenen | Tolerans |
|---|---|---|---|---|
| T1.1 | PASS | +10 m kaydırmalı 2→5 m average hedef sütunları `[12.0, 28.0, 12.0, 28.0, 12.0, 28.0]` | Analitik ağırlıklı ortalama `(4*10+1*20)/5=12.0`, `(1*20+4*30)/5=28.0` | `atol=1e-6` |
| T1.2 | PASS | 5×5 desende mode çıktı `[[2, 0]]`, benzersiz değerler `{0, 2}` | Çoğunluk sınıfı `[2, 0]`, ara sınıf `1` oluşmaz | Tam eşitlik |
| T1.3 | PASS | 600×600 sentetik 9 blokta `verify_no_pixel_overlap == True`, tüm karolar `>= 0.9` geçerli | `train ∩ val = train ∩ test = val ∩ test = ∅` | Tam (0 ortak piksel) |
| T1.4 | PASS | `seed=42` iki koşuda birebir eşit; `seed=99` farklı `split` | Aynı tohum = aynı bölme; farklı tohum = farklı bölme | Tam eşitlik / farklılık |
| T1.5 | PASS | Sentetik `VALUE`+VAT çözme `[[0,1,2,1],[255,255,255,2]]`, bellek `-1`, VAT hatasında `ValueError` | Elle hesaplanan `VALUE % 10` + `substrate_to_class` | Tam eşitlik |
| T1.6 | PASS | Boyut uyuşmazlığında `.part` silinir + `ValueError`; mevcut dosya `skipped`; 4 zip-slip yolu reddedildi | Spec §3.1 kuralları | Tam |
| T1.7 | PASS | Öncelik `SensorA(0) > SensorB(1)`, `bs_source` beklenen matrisle aynı; `medyan=0.0`, `IQR=1.0` | Medyan `0.0`, IQR `1.0`, `[-1, -0.5, 0, 0.5, 1]` | `atol=1e-6` |
| T1.8 (`@pytest.mark.data`) | PASS | HMB ve Bodega tüm raster/CSV/JSON/PNG dosyaları, CRS/transform tutarlılığı, 0 piksel sızıntısı, PNG `< 1 MiB` | Spec §5 T1.8 ölçütleri | Tam |
| Ek (ağsız) | PASS | Video/habitat sentetik testi + test-rolü bloğu + geçersiz oran kontrolü + M0 testleri (toplam 35 ağsız test) | Beklenen değerler | Tam |

### `uv run ruff check .`
```text
All checks passed!
```

### `uv run pytest -q` (ağsız)
```text
...................................                                      [100%]
============================== warnings summary ===============================
tests/test_data_align.py: 8 warnings
tests/test_data_labels.py: 2 warnings
  C:\Users\reror\Desktop\benthic-ipp\.venv\Lib\site-packages\rasterio\transform.py:178: PendingDeprecationWarning: Use `@` matmul instead of `*` mul operator for matrix multiplication
    return Affine.translation(west, north) * Affine.scale(xsize, -ysize)

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
35 passed, 2 deselected, 10 warnings in 3.63s
```

### `uv run pytest -m data -q` (gerçek veri, T1.8)
```text
..                                                                       [100%]
2 passed, 35 deselected in 6.64s
```

---

## 9. AÇIK SORULAR / varsayımlar

1. **AÇIK SORU — `.gitignore` kuralı (`data/` → `/data/`):** M0'da eklenen `.gitignore` dosyasındaki `data/` satırı kök dizin dışındaki `src/benthic/data/` paketini de yoksayıyor. AG-03'te `.gitignore` izinli dosyalar arasında olmadığı için ona dokunulmadı; `src/benthic/data/*.py` dosyaları `git add -f` ile commit'e dahil edildi. `main`'de `data/` → `/data/` (ve tutarlılık için `results/*` → `/results/*`, `!results/figures/` → `!/results/figures/`) düzeltmesi önerilir.
2. **Varsayım — `stride_px = 16` (`configs/data.yaml`):** Spec §4 `patch_px = 32` ve `block_m = 1000` tanımlamış ancak karo adım aralığını (`stride`) sabitlememiş. Yarım pencere adımı `stride_px = 16` (80 m) seçilerek HMB'de 14,908, Bodega Head'de 21,052 karo üretildi (blok sınırını aşan her karo atıldığı için kümeler arası piksel sızıntısı 0). İstenirse `configs/data.yaml` üzerinden `--set tiles.stride_px=32` ile çakışmasız karolara geçilebilir.
3. **Varsayım — `MAJOR_GEO` büyük/küçük harf duyarsızlığı:** Gerçek USGS shapefile'larında (`F307NC`, `L908NC`) `MAJOR_GEO` değerleri küçük harfli (`sand`, `rock`, `boulder`, `cobble`, `mud`, `gravel`), `configs/label_map.yaml` ise baş harfi büyük yazılmış. `configs/label_map.yaml`'a dokunmadan `video.py` içinde küçük/büyük harf duyarsız eşleme yapıldı; gerçekte haritada olmayan `shell hash` (HMB: 2) ve `""` (Bodega: 83) değerleri `-1` bırakıldı.
4. **Varsayım — Backscatter normalizasyon sırası:** Her sensör dosyası hedef 5 m ızgaraya `average` ile izdüşürüldükten sonra kendi hedef-içi geçerli pikselleri üzerinde `(x - medyan) / IQR` ile normalize edildi; böylece hem T1.7'nin hedef ızgarada tam `medyan=0, IQR=1` koşulu sağlandı hem de 2 m'deki tüm dosyayı belleğe alma maliyeti önlendi.
5. **Bilgi — Bodega Head `video_obs` sınıf 1 eksikliği:** Bodega Head blok kapsamına düşen 355 video noktasında `gravel` ve `cobble` bulunmuyor (83 nokta ise boş `MAJOR_GEO`). M3'te Bodega Head üzerindeki bağımsız video değerlendirmesi bu nedenle yalnızca sınıf 0 (`mud`/`sand`, n=128) ve sınıf 2 (`rock`/`boulder`, n=144) üzerinde yapılabilir.

---

## 10. Bir sonraki adım önerisi

1. Claude Code denetimi ve Emre onayıyla `antigravity/m1b-data-align` branch'inin `main`'e alınması, `.gitignore` içindeki `data/` satırının `/data/` olarak düzeltilmesi ve `docs/ROADMAP.md`'de M1b'nin `DONE` işaretlenmesi.
2. Habitat poligonları (`Ind`: `hard`/`soft`/`mixed`) için eşleme yapılıp yapılmayacağına karar verilmesi ve **M2 (el yapımı terrain öznitelikleri + öz-denetimli CNN kodlayıcı)** spesifikasyonunun (`docs/specs/02-features.md`) yazılması.
