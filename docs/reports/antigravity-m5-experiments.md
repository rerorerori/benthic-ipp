# M5 Raporu — Gerçek Veride IPP Deneyleri (`antigravity/m5-experiments`)

## Emre İçin 5 Satırlık Özet (Önceden Kayıtlı Birincil Aile: GP, NLL (a), 24 Test, Holm)

1. **`thesis_hybrid` vs `lawnmower` (GP, NLL):** Half Moon Bay'de düşük ve orta bütçede **`thesis_hybrid` anlamlı biçimde daha iyidir** (`B = 4000 m`: `Δ = −0.0319`, `10/10` pencere `Δ < 0`, `p_holm = 0.0469`; `B = 5500 m`: `Δ = −0.0285`, `10/10` pencere `Δ < 0`, `p_holm = 0.0469`). Bodega Head'de aynı yön (`7/10` pencere `Δ < 0`, `Δ = −0.0233` ve `−0.0249`) görülmüş ancak **fark gösterilemedi** (`p_holm = 0.6973` ve `0.3359`). Yüksek bütçede (`B = 8000 m`) her iki bölgede **fark gösterilemedi** (`p_holm = 0.6973`).
2. **Miyop açgözlü stratejiler (`entropy_greedy`, `bald_greedy`) ve `random` vs `lawnmower`:** Her iki bölgede ve tüm bütçelerde `lawnmower`'dan daha kötü NLL vermiştir (`18` testin `15`'inde `lawnmower` anlamlı biçimde daha iyidir, `p_holm = 0.0469`; kalan `3`'ünde fark gösterilemedi, yön yine `lawnmower` lehine).
3. **`thesis_hybrid` vs `bald_greedy` (ikincil aile, 12 test):** Her iki bölgede ve tüm üç bütçede **`thesis_hybrid` anlamlı biçimde daha iyidir** (`6/6` hücrede `10/10` pencere `Δ < 0`, `p_holm = 0.0234`). `bald_greedy` ile `entropy_greedy` arasında hiçbir hücrede **fark gösterilemedi** (`p_holm ≥ 0.3867`).
4. **Mekanizma (4000 m bounding-box kapsama gözlemi):** `4000 m`'de gözlenen hücrelerin bounding-box alan oranı `lawnmower`'da `%100`, `thesis_hybrid`'de `%61–62` iken `bald_greedy` (`%31–32`), `entropy_greedy` (`%29–30`) ve `random` (`%14`) yerel bölgelerde sıkışarak pencerenin büyük bölümünü örneklemeden bırakmaktadır.
5. **Sınırlılık ve video kontrolü:** SeafloorCharacter etiketleri akustik girdilerden türetilmiştir (gerçek deniz tabanı doğruluğu değildir). Bağımsız video gözlemlerinde (`B = 8000 m`, HMB `n = 69`, Bodega `n = 102`) `thesis_hybrid` HMB'de en yüksek 3-sınıflı/kaya doğruluğunu (`GP: 0.565 / 0.744`, `Ensemble: 0.585 / 0.725`), Bodega'da ise `lawnmower` ile eşdeğer performansı (`GP: 0.660 / 0.775`) vermiştir.

---

## 1. Özet

M5 kapsamında [world.py](file:///c:/Users/reror/Desktop/benthic-ipp/src/benthic/ipp/world.py) içine `World.from_rasters`, [strategies.py](file:///c:/Users/reror/Desktop/benthic-ipp/src/benthic/ipp/strategies.py) içine `budget_matched_lane_spacing` ve [loop.py](file:///c:/Users/reror/Desktop/benthic-ipp/src/benthic/ipp/loop.py) içine `exact_refit` bayrağı eklendi (M4 testleri değişmeden yeşil kaldı). `src/benthic/experiments/m5/` paketi, [m5.yaml](file:///c:/Users/reror/Desktop/benthic-ipp/configs/m5.yaml), 4 CLI betiği (`m5_select_windows.py`, `m5_pilot.py`, `m5_run.py`, `m5_analyze.py`) ve `T5.1–T5.8` testleri yazıldı. Pilotla `gp.n_inducing = 128` ve `ensemble.weight_decay = 5.0` seçildi; hiçbir kapsam kesintisi yapılmadan **840 koşunun tamamı** (420 GP + 420 DeepEnsemble) CPU'da tamamlandı ve önceden kayıtlı analiz, video kontrolü ve 3 şekil üretildi.

---

## 2. Değiştirilen / Eklenen Dosyalar

- Güncellenen mevcut dosyalar (yalnızca izinli kapsamda):
  - `src/benthic/ipp/world.py` (`World.from_rasters`)
  - `src/benthic/ipp/strategies.py` (`budget_matched_lane_spacing`)
  - `src/benthic/ipp/loop.py` (`exact_refit` bayrağı, varsayılan `False`)
  - `docs/specs/05-experiments.md` (yalnızca §4 bütçe `{4000, 5500, 8000}` ve hesaplanan şerit değerleri — sonuç öncesi onaylı düzeltme)
- Yeni dosyalar:
  - `configs/m5.yaml`
  - `src/benthic/experiments/__init__.py`
  - `src/benthic/experiments/m5/{__init__,windows,models,runner,analysis,plots}.py`
  - `scripts/{m5_select_windows,m5_pilot,m5_run,m5_analyze}.py`
  - `tests/{test_m5_unit,test_m5_data}.py`
  - `results/figures/{m5_trajectories,m5_curves,m5_paired}.png`
  - `docs/reports/antigravity-m5-experiments.md`

---

## 3. Test Tablosu (`T5.1–T5.8`)

| ID | Durum | Ölçülen | Beklenen | Tolerans |
|---|---|---|---|---|
| `T5.1` (`@data`) | PASS | HMB gerçek pencerede 20 rastgele hücrede seçili 4 bant `rasterio` ile eşleşti; `nodata 255 -> -1` ve `valid=False`; bilinmeyen bant ve `label`/`bs_source` `ValueError` fırlattı | `rasterio` ile birebir, sıfır sızıntı | `atol = 1e-6` |
| `T5.2` | PASS | Aynı `window_seed` özdeş pencereler; `valid_frac ≥ 0.90`, `p_k ≥ 0.05` (elenen 2 sentetik pencere seçilmedi); çakışma `0`; pilot ve eval ayrık | Analitik uygunluk, `0` çakışma | Kesin |
| `T5.3` | PASS | `200×200` (5 m) sentetik dünyada `B ∈ {4000, 5500, 8000}` m için tam şerit yolu `≤ remaining_m`, `0.95 × spacing` bütçeyi aştı, son şerit karşı kenara ulaştı | Tüm 3 bütçede en küçük sığan aralık + tam kaplama | `1e-6` (uzunluk), `tol_m = 1.0` |
| `T5.4` | PASS | `make_model("gp" / "ensemble")` tek sınıflı eğitimde `(10, 3)` ve `(4, 10, 3)` sonlu olasılık döndürdü (satır toplamı `1.0`) | `(N, 3)` ve `(S, N, 3)` geçerli olasılık | `atol = 1e-6` |
| `T5.5` | PASS | 4 uyarlanabilir stratejide `exact_refit=True` ile `B_max=300` koşusunun `dist_m=200` satırı, ayrı `B=200` koşusunun son satırıyla eşleşti; `dist_m = [50, 100, 200, 300]` | Metrikler ve `dist_m` birebir | `atol = 1e-9` |
| `T5.6` | PASS | Pencere ortalaması `0.5 / 0.9`; 10 negatif farkta exact Wilcoxon `p = 2/1024 = 0.001953125`; Holm `[0.06, 0.02, 0.06, 0.03]`; tohumlu bootstrap GA deterministik | Elle/analitik değerler | `atol = 1e-12` |
| `T5.7` (`@data`) | PASS | Gerçek HMB `60×60` pencerede gözlenmemiş etiketler karıştırıldığında `entropy_greedy`, `bald_greedy`, `thesis_hybrid` yolları ve `observed_mask` birebir aynı | `0` yol farkı | `atol = 1e-12` |
| `T5.8` (`@data`) | PASS | Gerçek `60×60` pencerede 2 strateji × 1 tohum, GP, `B = 1000`, `6.94 s` (`< 90 s`), `curve.csv` sütunları tam ve `dist_m = [100, 500, 1000]` monoton | `< 90 s`, geçerli `curve.csv` | `< 90 s`, `atol = 1e-9` |

---

## 4. Pencere Tablosu (`results/m5/windows.csv`)

Toplam **22** çakışmayan `200×200` (1 km × 1 km) pencere seçildi (`window_seed = 42`): HMB `2` pilot + `10` eval (`71` ham video noktası, `69` `world.valid` video noktası), Bodega Head `10` eval (`102` video noktası).

| Blok | Rol | ID | `(row0, col0)` | `valid_frac` | `p0` (Sed) | `p1` (Mix) | `p2` (Rock) | `n_video` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `offshore_half_moon_bay` | `pilot` | `hmb_p00` | `(2700, 1600)` | `0.9912` | `0.4648` | `0.4288` | `0.1064` | `7` |
| `offshore_half_moon_bay` | `pilot` | `hmb_p01` | `(900, 1100)` | `0.9991` | `0.0638` | `0.0962` | `0.8400` | `0` |
| `offshore_half_moon_bay` | `eval` | `hmb_e00` | `(3300, 2700)` | `0.9672` | `0.3970` | `0.1939` | `0.4091` | `0` |
| `offshore_half_moon_bay` | `eval` | `hmb_e01` | `(1300, 1600)` | `0.9584` | `0.0595` | `0.1862` | `0.7543` | `0` |
| `offshore_half_moon_bay` | `eval` | `hmb_e02` | `(1200, 1300)` | `0.9995` | `0.2652` | `0.1505` | `0.5843` | `1` |
| `offshore_half_moon_bay` | `eval` | `hmb_e03` | `(100, 800)` | `0.9984` | `0.1873` | `0.2228` | `0.5899` | `2` |
| `offshore_half_moon_bay` | `eval` | `hmb_e04` | `(1700, 2100)` | `1.0000` | `0.6898` | `0.1419` | `0.1683` | `0` |
| `offshore_half_moon_bay` | `eval` | `hmb_e05` | `(2200, 1400)` | `1.0000` | `0.6276` | `0.3130` | `0.0595` | `0` |
| `offshore_half_moon_bay` | `eval` | `hmb_e06` | `(2600, 1900)` | `0.9973` | `0.2191` | `0.3690` | `0.4120` | `0` |
| `offshore_half_moon_bay` | `eval` | `hmb_e07` | `(1400, 1800)` | `0.9703` | `0.3673` | `0.3483` | `0.2845` | `0` |
| `offshore_half_moon_bay` | `eval` | `hmb_e08` | `(700, 900)` | `0.9994` | `0.5304` | `0.0961` | `0.3735` | `0` |
| `offshore_half_moon_bay` | `eval` | `hmb_e09` | `(3000, 2300)` | `0.9995` | `0.3229` | `0.2107` | `0.4664` | `68` |
| `offshore_bodega_head` | `eval` | `bodega_e00` | `(1600, 1100)` | `1.0000` | `0.5792` | `0.2835` | `0.1373` | `0` |
| `offshore_bodega_head` | `eval` | `bodega_e01` | `(1500, 1400)` | `1.0000` | `0.2603` | `0.1670` | `0.5727` | `0` |
| `offshore_bodega_head` | `eval` | `bodega_e02` | `(3100, 1200)` | `0.9998` | `0.1421` | `0.6868` | `0.1711` | `0` |
| `offshore_bodega_head` | `eval` | `bodega_e03` | `(1100, 1100)` | `1.0000` | `0.5360` | `0.2018` | `0.2622` | `0` |
| `offshore_bodega_head` | `eval` | `bodega_e04` | `(1700, 1300)` | `0.9992` | `0.2395` | `0.2869` | `0.4737` | `52` |
| `offshore_bodega_head` | `eval` | `bodega_e05` | `(1700, 1500)` | `0.9595` | `0.6126` | `0.1188` | `0.2685` | `24` |
| `offshore_bodega_head` | `eval` | `bodega_e06` | `(3100, 2600)` | `0.9990` | `0.2579` | `0.1558` | `0.5863` | `26` |
| `offshore_bodega_head` | `eval` | `bodega_e07` | `(2100, 1300)` | `1.0000` | `0.0515` | `0.4918` | `0.4568` | `0` |
| `offshore_bodega_head` | `eval` | `bodega_e08` | `(2900, 2600)` | `1.0000` | `0.6999` | `0.2208` | `0.0794` | `0` |
| `offshore_bodega_head` | `eval` | `bodega_e09` | `(3000, 1000)` | `0.9201` | `0.4578` | `0.3935` | `0.1487` | `0` |

---

## 5. Pilot Sonuçları, Seçilen Hiperparametreler ve Süreler

### 5.1 Pilot Hiperparametre Seçimi (`lawnmower B = 8000 m`, 2 HMB pilot penceresi × 3 tohum; değerlendirmeye karışmaz)

| Model | Parametre | Ortalama NLL (a) | Std NLL | Ortalama ACC | Ortalama ECE | Ortalama Süre (s) |
|---|---:|---:|---:|---:|---:|---:|
| `gp` | `n_inducing = 64` | `0.3168` | `0.1422` | `0.8695` | `0.0112` | `83.5` |
| **`gp` (SEÇİLDİ)** | **`n_inducing = 128`** | **`0.3138`** | `0.1407` | **`0.8712`** | **`0.0107`** | `132.4` |
| **`ensemble` (SEÇİLDİ)** | **`weight_decay = 5.0`** | **`0.3406`** | `0.1358` | **`0.8599`** | **`0.0219`** | `56.2` |
| `ensemble` | `weight_decay = 20.0` | `0.3811` | `0.1079` | `0.8425` | `0.0234` | `54.8` |
| `ensemble` | `weight_decay = 50.0` | `0.4490` | `0.1253` | `0.8052` | `0.0487` | `54.4` |

Pilot `bald_greedy` süre kontrolü (`hmb_p00`, `B = 8000 m`, seed 0): `gp (M=64)` `73.8 s` (`nll = 0.4777`), `ensemble (wd=5.0)` `55.5 s` (`nll = 0.7240`).
**Pilot gözlemi:** `hmb_p00` GP `bald_greedy` koşusunda 500–3500 m arasında NLL `> ln 3` olmuş ve araç pencerenin doğu yarısında kalmıştır; bu bir hata değil, miyop açgözlü stratejinin yerel sıkışma davranışıdır (aşağıdaki 4000 m bounding-box tablosunda nicellenmiştir).

### 5.2 Tam Deney Süreleri (840 Koşu, CPU, GPU Kullanılmadı)

- **Çalışma zamanı ayarı:** İlk 61 koşu `n_workers = 4`, kalan 779 koşu hızlandırma amacıyla `n_workers = 9` (`torch_threads = 2` aynı) ile çalıştırıldı; bu çalışma zamanı ayarı sayısal sonuçları etkilemez. **Kesme yapılmadı (§9).**
- **Toplam CPU-işçi süresi ve koşu başı ortalama:**
  - `gp` (`420` koşu): toplam işçi süresi `65,353.1 s` (`18.15` işçi-saat), koşu başı ortalama `155.60 s` (medyan `174.17 s`). Strateji bazında ortalama: `lawnmower B=4000` `54.1 s`, `B=5500` `92.5 s`, `B=8000` `181.6 s`; `random` `143.1 s`; `thesis_hybrid` `193.5 s`; `bald_greedy` `207.6 s`; `entropy_greedy` `216.9 s`.
  - `ensemble` (`420` koşu): toplam işçi süresi `24,706.6 s` (`6.86` işçi-saat), koşu başı ortalama `58.83 s` (medyan `67.14 s`). Strateji bazında ortalama: `lawnmower B=4000` `20.2 s`, `B=5500` `34.9 s`, `B=8000` `70.1 s`; `random` `55.4 s`; `thesis_hybrid` `73.1 s`; `bald_greedy` `76.3 s`; `entropy_greedy` `81.9 s`.
  - Toplam duvar saati süresi (paralel): ~**3.3 saat** (12 saatlik hedefin çok altında).

---

## 6. Birincil İstatistik Tablosu (`results/m5/stats_primary.csv` — 24 Test, GP, NLL (a), Holm)

Analiz birimi **pencere** (`n = 10` pencere/bölge, her pencerede 3 tohumun ortalaması). `Δ = NLL(strateji) − NLL(lawnmower)` (`Δ < 0` uyarlanabilir lehine). Not: `n = 10`'da en küçük exact `p_raw = 0.00195`, 24 testlik Holm ailesinde en küçük düzeltilmiş `p_holm = 0.046875`.

| Strateji | Bütçe (m) | Bölge | Ortalama Δ | Medyan Δ | %95 Bootstrap GA | `Δ < 0` Pencere | `p_raw` | `p_holm` | Yorum (§7) |
|---|---:|---|---:|---:|---|---:|---:|---:|---|
| `entropy_greedy` | `4000` | `offshore_half_moon_bay` | `+0.1618` | `+0.1491` | `[+0.0949, +0.2356]` | `1/10` | `0.0039` | `0.0469` | `lawnmower` daha iyi |
| `entropy_greedy` | `4000` | `offshore_bodega_head` | `+0.2751` | `+0.2580` | `[+0.1352, +0.4213]` | `0/10` | `0.0020` | `0.0469` | `lawnmower` daha iyi |
| `entropy_greedy` | `5500` | `offshore_half_moon_bay` | `+0.1299` | `+0.1046` | `[+0.0833, +0.1846]` | `0/10` | `0.0020` | `0.0469` | `lawnmower` daha iyi |
| `entropy_greedy` | `5500` | `offshore_bodega_head` | `+0.2378` | `+0.1326` | `[+0.0733, +0.4174]` | `2/10` | `0.0371` | `0.1855` | Fark gösterilemedi |
| `entropy_greedy` | `8000` | `offshore_half_moon_bay` | `+0.1134` | `+0.1097` | `[+0.0813, +0.1472]` | `0/10` | `0.0020` | `0.0469` | `lawnmower` daha iyi |
| `entropy_greedy` | `8000` | `offshore_bodega_head` | `+0.2219` | `+0.0902` | `[+0.0811, +0.3717]` | `2/10` | `0.0098` | `0.0684` | Fark gösterilemedi |
| `bald_greedy` | `4000` | `offshore_half_moon_bay` | `+0.1343` | `+0.1094` | `[+0.0573, +0.2362]` | `1/10` | `0.0098` | `0.0684` | Fark gösterilemedi |
| `bald_greedy` | `4000` | `offshore_bodega_head` | `+0.4002` | `+0.2703` | `[+0.2026, +0.6171]` | `0/10` | `0.0020` | `0.0469` | `lawnmower` daha iyi |
| `bald_greedy` | `5500` | `offshore_half_moon_bay` | `+0.1596` | `+0.0921` | `[+0.0762, +0.2742]` | `0/10` | `0.0020` | `0.0469` | `lawnmower` daha iyi |
| `bald_greedy` | `5500` | `offshore_bodega_head` | `+0.3224` | `+0.2129` | `[+0.1409, +0.5579]` | `1/10` | `0.0039` | `0.0469` | `lawnmower` daha iyi |
| `bald_greedy` | `8000` | `offshore_half_moon_bay` | `+0.1176` | `+0.1000` | `[+0.0720, +0.1647]` | `0/10` | `0.0020` | `0.0469` | `lawnmower` daha iyi |
| `bald_greedy` | `8000` | `offshore_bodega_head` | `+0.2792` | `+0.1831` | `[+0.1399, +0.4368]` | `0/10` | `0.0020` | `0.0469` | `lawnmower` daha iyi |
| **`thesis_hybrid`** | **`4000`** | **`offshore_half_moon_bay`** | **`-0.0319`** | **`-0.0274`** | **`[-0.0474, -0.0175]`** | **`10/10`** | **`0.0020`** | **`0.0469`** | **`thesis_hybrid` daha iyi** |
| `thesis_hybrid` | `4000` | `offshore_bodega_head` | `-0.0233` | `-0.0067` | `[-0.0511, -0.0003]` | `7/10` | `0.2324` | `0.6973` | Fark gösterilemedi |
| **`thesis_hybrid`** | **`5500`** | **`offshore_half_moon_bay`** | **`-0.0285`** | **`-0.0281`** | **`[-0.0408, -0.0177]`** | **`10/10`** | **`0.0020`** | **`0.0469`** | **`thesis_hybrid` daha iyi** |
| `thesis_hybrid` | `5500` | `offshore_bodega_head` | `-0.0249` | `-0.0062` | `[-0.0541, -0.0006]` | `7/10` | `0.0840` | `0.3359` | Fark gösterilemedi |
| `thesis_hybrid` | `8000` | `offshore_half_moon_bay` | `+0.0031` | `+0.0067` | `[-0.0033, +0.0088]` | `3/10` | `0.4316` | `0.6973` | Fark gösterilemedi |
| `thesis_hybrid` | `8000` | `offshore_bodega_head` | `+0.0051` | `+0.0038` | `[-0.0066, +0.0165]` | `3/10` | `0.3223` | `0.6973` | Fark gösterilemedi |
| `random` | `4000` | `offshore_half_moon_bay` | `+0.6112` | `+0.4823` | `[+0.4111, +0.8455]` | `0/10` | `0.0020` | `0.0469` | `lawnmower` daha iyi |
| `random` | `4000` | `offshore_bodega_head` | `+0.7004` | `+0.6886` | `[+0.5412, +0.8657]` | `0/10` | `0.0020` | `0.0469` | `lawnmower` daha iyi |
| `random` | `5500` | `offshore_half_moon_bay` | `+0.5527` | `+0.4617` | `[+0.3666, +0.7757]` | `0/10` | `0.0020` | `0.0469` | `lawnmower` daha iyi |
| `random` | `5500` | `offshore_bodega_head` | `+0.6034` | `+0.6016` | `[+0.4390, +0.7817]` | `0/10` | `0.0020` | `0.0469` | `lawnmower` daha iyi |
| `random` | `8000` | `offshore_half_moon_bay` | `+0.5764` | `+0.5263` | `[+0.3669, +0.8530]` | `0/10` | `0.0020` | `0.0469` | `lawnmower` daha iyi |
| `random` | `8000` | `offshore_bodega_head` | `+0.6256` | `+0.6145` | `[+0.4629, +0.8040]` | `0/10` | `0.0020` | `0.0469` | `lawnmower` daha iyi |

---

## 7. İkincil Tablolar ve Betimsel Gözlemler

### 7.1 GP Uyarlanabilir-vs-Uyarlanabilir (`secondary_gp_adaptive_nll`, 12 Test, Holm)

| Karşılaştırma | Bütçe (m) | Bölge | Ortalama Δ | Medyan Δ | `Δ < 0` | `p_raw` | `p_holm` | Yorum |
|---|---:|---|---:|---:|---:|---:|---:|---|
| `thesis_hybrid − bald_greedy` | `4000` | HMB / Bodega | `-0.1662` / `-0.4235` | `-0.1353` / `-0.3288` | `10/10` / `10/10` | `0.0020` / `0.0020` | `0.0234` / `0.0234` | **`thesis_hybrid` daha iyi** |
| `thesis_hybrid − bald_greedy` | `5500` | HMB / Bodega | `-0.1881` / `-0.3472` | `-0.0992` / `-0.2289` | `10/10` / `10/10` | `0.0020` / `0.0020` | `0.0234` / `0.0234` | **`thesis_hybrid` daha iyi** |
| `thesis_hybrid − bald_greedy` | `8000` | HMB / Bodega | `-0.1145` / `-0.2741` | `-0.0974` / `-0.1782` | `10/10` / `10/10` | `0.0020` / `0.0020` | `0.0234` / `0.0234` | **`thesis_hybrid` daha iyi** |
| `bald_greedy − entropy_greedy` | `4000..8000` | HMB / Bodega | `-0.0275..+0.1252` | `-0.0233..+0.0762` | `2..5/10` | `0.0645..1.0000` | `0.3867..1.0000` | Fark gösterilemedi |

### 7.2 GP ECE (a), ACC (a) ve DeepEnsemble Özeti (`results/m5/stats_secondary.csv`)

- **GP ECE (a) vs `lawnmower`:** `thesis_hybrid`, HMB `B = 4000 m`'de anlamlı biçimde daha düşük ECE vermiştir (`Δ = −0.0098`, `10/10` pencere, `p_holm = 0.0469`); diğer 5 `thesis_hybrid` hücresinde fark gösterilemedi (`p_holm ≥ 0.0879`). `random` tüm 6 hücrede `lawnmower`'dan anlamlı biçimde kötüdür (`p_holm = 0.0469`).
- **GP ACC (a) vs `lawnmower`:** `thesis_hybrid` ile `lawnmower` arasında hiçbir hücrede fark gösterilemedi (`p_holm ≥ 0.1094`, HMB `B=4000/5500`'de yön `+0.0106 / +0.0102` ile `thesis_hybrid` lehine).
- **DeepEnsemble NLL (a) vs `lawnmower`:** `entropy_greedy`, `bald_greedy` ve `random` tüm 18 hücrede `lawnmower`'dan anlamlı biçimde kötüdür (`0/10` pencere, `p_holm = 0.0469`; NLL `0.86–1.93` vs `lawnmower 0.31–0.42`). `thesis_hybrid` ile `lawnmower` arasında hiçbir hücrede fark gösterilemedi (`p_holm ≥ 0.1641`; HMB `B = 4000`'de `9/10` pencere `thesis_hybrid` lehine, `Δ = −0.0451`).

### 7.3 Pencere Ortalaması Performans Tablosu (`results/m5/summary.csv`, `n = 10` Pencere Ortalaması)

| Model | Bölge | Bütçe | Strateji | NLL (a) | ACC (a) | Makro F1 | ECE (a) | NLL (b, unobs) | `n_obs` | AUC-NLL (`B=8000`) |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `gp` | HMB | `4000` | `lawnmower` | `0.3708` | `0.8489` | `0.7892` | `0.0266` | `0.3735` | `690.0` | — |
| `gp` | HMB | `4000` | `thesis_hybrid` | `0.3389` | `0.8595` | `0.8074` | `0.0168` | `0.3403` | `815.6` | — |
| `gp` | HMB | `4000` | `bald_greedy` | `0.5050` | `0.8034` | `0.7164` | `0.0534` | `0.5104` | `927.0` | — |
| `gp` | HMB | `4000` | `entropy_greedy` | `0.5325` | `0.7797` | `0.6810` | `0.0587` | `0.5385` | `960.8` | — |
| `gp` | HMB | `4000` | `random` | `0.9820` | `0.6762` | `0.4911` | `0.1468` | `0.9950` | `623.9` | — |
| `gp` | HMB | `8000` | `lawnmower` | `0.3031` | `0.8734` | `0.8251` | `0.0124` | `0.3057` | `1478.0` | `3835.1` |
| `gp` | HMB | `8000` | `thesis_hybrid` | `0.3063` | `0.8722` | `0.8257` | `0.0114` | `0.3083` | `1627.3` | `3475.1` |
| `gp` | HMB | `8000` | `bald_greedy` | `0.4207` | `0.8233` | `0.7534` | `0.0349` | `0.4248` | `1782.7` | `4681.6` |
| `gp` | HMB | `8000` | `entropy_greedy` | `0.4166` | `0.8325` | `0.7517` | `0.0422` | `0.4202` | `1833.3` | `4830.5` |
| `gp` | HMB | `8000` | `random` | `0.8796` | `0.7081` | `0.5478` | `0.1294` | `0.9005` | `1130.6` | `7716.1` |
| `gp` | Bodega | `4000` | `lawnmower` | `0.3627` | `0.8521` | `0.7943` | `0.0193` | `0.3658` | `699.3` | — |
| `gp` | Bodega | `4000` | `thesis_hybrid` | `0.3394` | `0.8611` | `0.8022` | `0.0163` | `0.3413` | `814.5` | — |
| `gp` | Bodega | `4000` | `bald_greedy` | `0.7629` | `0.7378` | `0.6131` | `0.0916` | `0.7748` | `932.3` | — |
| `gp` | Bodega | `4000` | `entropy_greedy` | `0.6378` | `0.7872` | `0.6649` | `0.0663` | `0.6466` | `984.6` | — |
| `gp` | Bodega | `4000` | `random` | `1.0631` | `0.6326` | `0.4614` | `0.1773` | `1.0775` | `630.1` | — |
| `gp` | Bodega | `8000` | `lawnmower` | `0.3021` | `0.8728` | `0.8280` | `0.0101` | `0.3055` | `1484.4` | `4250.4` |
| `gp` | Bodega | `8000` | `thesis_hybrid` | `0.3072` | `0.8726` | `0.8206` | `0.0126` | `0.3098` | `1617.5` | `3910.0` |
| `gp` | Bodega | `8000` | `bald_greedy` | `0.5813` | `0.8048` | `0.6989` | `0.0529` | `0.5928` | `1780.3` | `6626.7` |
| `gp` | Bodega | `8000` | `entropy_greedy` | `0.5240` | `0.8303` | `0.7374` | `0.0475` | `0.5328` | `1884.6` | `5872.1` |
| `gp` | Bodega | `8000` | `random` | `0.9277` | `0.6924` | `0.5266` | `0.1490` | `0.9502` | `1163.3` | `8691.3` |
| `ensemble` | HMB | `8000` | `lawnmower` / `thesis_hybrid` | `0.3265` / `0.3277` | `0.8653` / `0.8645` | `0.8132` / `0.8112` | `0.0194` / `0.0174` | `0.3310` / `0.3325` | `1478.0` / `1623.3` | `4523.4` / `4073.2` |
| `ensemble` | Bodega | `8000` | `lawnmower` / `thesis_hybrid` | `0.3146` / `0.3244` | `0.8696` / `0.8678` | `0.8254` / `0.8173` | `0.0203` / `0.0250` | `0.3199` / `0.3296` | `1484.4` / `1610.7` | `4877.2` / `5306.0` |

*(Tam `B = 5500` ve tüm `ensemble` satırları `results/m5/summary.csv` içindedir.)*

### 7.4 Betimsel Gözlem — 4000 m Bounding-Box Kapsama Oranı (`results/m5/bbox_coverage_4000.csv`, Test Yok)

| Model | Bölge | `lawnmower` | `thesis_hybrid` | `bald_greedy` | `entropy_greedy` | `random` |
|---|---|---:|---:|---:|---:|---:|
| `gp` | HMB | `1.0000 ± 0.0000` | `0.6238 ± 0.0404` | `0.3203 ± 0.0870` | `0.2994 ± 0.0605` | `0.1388 ± 0.0000` |
| `gp` | Bodega | `1.0000 ± 0.0000` | `0.6134 ± 0.0483` | `0.3129 ± 0.0420` | `0.2908 ± 0.0492` | `0.1388 ± 0.0000` |
| `ensemble` | HMB | `1.0000 ± 0.0000` | `0.6169 ± 0.0398` | `0.2315 ± 0.0329` | `0.2013 ± 0.0634` | `0.1388 ± 0.0000` |
| `ensemble` | Bodega | `1.0000 ± 0.0000` | `0.6006 ± 0.0534` | `0.2385 ± 0.0759` | `0.2504 ± 0.0283` | `0.1388 ± 0.0000` |

---

## 8. Bağımsız Video Kontrolü (`results/m5/video.csv`, `B = 8000 m`, Betimsel)

HMB eval pencerelerinde `n = 69` geçerli video noktası, Bodega Head eval pencerelerinde `n = 102` geçerli video noktası (3 tohum üzerinden ortalama ± std).

| Model | Bölge (`n`) | `lawnmower` (3-snf / kaya) | `thesis_hybrid` (3-snf / kaya) | `bald_greedy` (3-snf / kaya) | `entropy_greedy` (3-snf / kaya) | `random` (3-snf / kaya) |
|---|---|---:|---:|---:|---:|---:|
| `gp` | HMB (`69`) | `0.478±0.015 / 0.739±0.015` | `0.565±0.052 / 0.744±0.008` | `0.478±0.063 / 0.734±0.022` | `0.401±0.109 / 0.715±0.030` | `0.406±0.025 / 0.512±0.151` |
| `gp` | Bodega (`102`) | `0.660±0.006 / 0.768±0.015` | `0.660±0.015 / 0.775±0.020` | `0.552±0.091 / 0.673±0.094` | `0.618±0.078 / 0.722±0.071` | `0.631±0.030 / 0.709±0.057` |
| `ensemble` | HMB (`69`) | `0.469±0.022 / 0.652±0.038` | `0.585±0.030 / 0.725±0.025` | `0.425±0.051 / 0.710±0.052` | `0.430±0.051 / 0.705±0.059` | `0.382±0.030 / 0.488±0.130` |
| `ensemble` | Bodega (`102`) | `0.654±0.015 / 0.781±0.015` | `0.660±0.011 / 0.768±0.015` | `0.578±0.010 / 0.693±0.041` | `0.582±0.037 / 0.716±0.043` | `0.588±0.088 / 0.683±0.071` |

---

## 9. Şekiller (Tümü < 1 MB)

- `results/figures/m5_trajectories.png` (`905.4 KB`) — HMB ve Bodega'dan birer pencerede habitat haritası + 5 strateji yolu (`B = 8000`, seed 0) + son GP entropi haritası.
- `results/figures/m5_curves.png` (`339.0 KB`) — GP NLL (a) ve ECE (a) öğrenme eğrileri (pencere ortalaması ± %95 bootstrap GA; bütçe-eşli `lawnmower` elmas işaretleri).
- `results/figures/m5_paired.png` (`127.0 KB`) — Her bütçe ve bölgede pencere bazında `ΔNLL` noktaları + medyan.

---

## 10. SAPMA (Sonuç Öncesi) ve AÇIK SORULAR

- **SAPMA (sonuç öncesi, Claude Code + Emre onaylı):** Bütçeler `{3000, 5000, 8000}` m yerine **`{4000, 5500, 8000}` m** olarak güncellendi (`B_max = 8000` aynı). Gerekçe: `1 km × 1 km` pencerede 2 şeritli tam lawnmower taraması + başlangıç köşesine geçiş geometrik olarak en az `~3100–3700 m` gerektirdiğinden `3000 m` bütçede (`2800 m` kalan) tam şerit kaplaması olanaksızdı.
- **Çalışma zamanı notu:** `runtime.n_workers: 4 → 9` (`torch_threads: 2` sabit) hızlandırma için güncellendi; sonuçları etkilemez.
- **AÇIK SORU (M6 için):** M5 sonuçları miyop açgözlü IPP (`entropy_greedy`, `bald_greedy`) ile küresel+yerel hibrit IPP (`thesis_hybrid`) arasında çok keskin bir ayrım ortaya koydu; M6 teknik notunda bu "yerel sıkışma vs küresel kapsama" mekanizmasının (4000 m bbox tablosu + `m5_trajectories.png`) ana bulgu olarak vurgulanması önerilir.

---

## 11. Komut Çıktıları (Kopyala-Yapıştır)

```text
> uv run ruff check .
All checks passed!

> uv run pytest -q
110 passed, 10 deselected, 16 warnings in 52.90s

> uv run pytest -m data -q
10 passed, 110 deselected, 2 warnings in 40.14s
```

---

## 12. Bir Sonraki Adım Önerisi

Claude Code denetimi ve Emre onayı sonrası `antigravity/m5-experiments` dalı `main`'e birleştirilerek **M6 (README, vitrin şekilleri, 4–6 sayfalık İngilizce teknik not)** aşamasına geçilebilir.
