# M1c — Ek USGS Blokları İşleme ve Doğrulama Raporu (`antigravity/m1c-extra-blocks`)

**Worktree:** `C:\Users\reror\Desktop\benthic-ipp-m1c` (taban: `main @ 42f2938`, ana klasöre `C:\Users\reror\Desktop\benthic-ipp` hiçbir yazma yapılmadı)
**Tarih:** 2026-12-12
**Aşama A keşif ve indirme raporu:** `docs/reports/antigravity-m1c-survey.md`

---

## 1. Özet

- İki yeni UTM Zone 10N USGS CSMP bloğu (`offshore_pigeon_point`, OFR 2015–1232, `124.48 MiB`; `offshore_santa_cruz`, OFR 2016–1024, `263.82 MiB`) `configs/data_manifest.yaml` dosyasına `role: "extra"` ile eklendi, `scripts/download.py` ile indirilip bayt bayt `Content-Length` + `SHA256SUMS` doğrulandı ve mevcut `scripts/prepare_data.py` → `scripts/make_features.py` hattıyla 5 m `EPSG:32610` ızgarasına işlendi.
- **Seçim ölçütü 4 notu (Santa Cruz):** `offshore_santa_cruz` bloğunda kaya (sınıf 2) oranı **`%3.87`** (yayın Sheet 5: `%3.8`) olup seçim ölçütü 4'ün (`≥ %5`) altındadır — **ölçüt 4 sağlanmadı, gerekçe: bağımsız video seyri + tek dikişsiz backscatter + alternatifler daha zayıf** (Monterey 2 m + 5 m bölünmüş batimetri/etiket ve CMECS Habitat ile mevcut pipeline'a uyumsuz; Point Reyes'te kaya `%2.9` ile daha düşük ve video iki seyre bölünmüş; San Gregorio ve Pacifica HMB'ye örtüşük/bitişik).
- **Minimal kod/config değişiklikleri (Emre onayıyla):**
  1. `configs/label_map.yaml`: `block_overrides: {offshore_santa_cruz: {ignore_substrate: [5]}}` eklendi (`offshore_santa_cruz` ham 2 m `SeafloorCharacter` rasterindeki `11,580` kod-5 pikseli [`%0.031`] diskte `255`/ignore olarak dışlandı).
  2. `src/benthic/data/labels.py`: `decode_label_array()` ve `decode_label_raster()` içinde opsiyonel `block_overrides` okuma desteği eklendi (mevcut HMB ve Bodega Head davranışı piksel piksel aynı — T1c.3 ile doğrulandı).
  3. `src/benthic/data/tiles.py`: `role: "extra"` değeri `"test"` ile aynı davranacak şekilde (`split="test"`) kabul edildi.
- **Mevcut bloklara dokunulmadı:** `offshore_half_moon_bay` ve `offshore_bodega_head` manifest girdileri ve işlenmiş dosyaları değişmedi; M2a doğrusal sondası ve T1c.3 geriye dönük uyumluluk testi ana klasörden yalnızca salt-okunur (`read-only`) okuma ile yapıldı.

---

## 2. Değiştirilen ve Eklenen Dosyalar (`git diff --stat main...HEAD`)

Değiştirilen mevcut dosyalar (`5 files changed, 173 insertions(+), 5 deletions(-)`):
- `configs/data_manifest.yaml` (+107) — `offshore_pigeon_point` ve `offshore_santa_cruz` (`role: "extra"`) eklendi
- `configs/label_map.yaml` (+6) — `block_overrides.offshore_santa_cruz.ignore_substrate: [5]`
- `docs/specs/01-data.md` (+15 / -1) — Kaynaklar tablosu güncellendi ve sonuna "M1c" bölümü eklendi
- `src/benthic/data/labels.py` (+44 / -1) — `block_overrides` okuma desteği
- `src/benthic/data/tiles.py` (+3 / -3) — `role: "extra"` → `"test"` davranışı

Eklenen yeni dosyalar:
- `tests/test_m1c_extra_blocks.py` — T1c.1, T1c.2, T1c.3 (`@pytest.mark.data`), T1c.4 (`@pytest.mark.data`)
- `docs/reports/antigravity-m1c-survey.md` — Aşama A keşif, 7 aday tablosu ve indirme doğrulaması
- `docs/reports/antigravity-m1c-extra-blocks.md` — bu rapor
- `results/figures/data_offshore_pigeon_point.png` (242.6 KiB) — `prepare_data.py` önizleme şekli
- `results/figures/data_offshore_santa_cruz.png` (257.4 KiB) — `prepare_data.py` önizleme şekli

---

## 3. Yeni Blokların İşleme Sonuçları

### 3.1 Alan, Geçerli Hücre Oranı ve Sınıf Dağılımı (`EPSG:32610`, 5 m)

| Blok | Izgara (`H × W`) | Geçerli Alan (km²) | Geçerli Hücre (`valid=1` / BBox) | `feat_valid` / `valid` (M2a süre) | Sınıf 0 (`smooth_low_bs`) | Sınıf 1 (`smooth_high_bs`) | Sınıf 2 (`rugose`) | Karo Sayısı (`tiles_*.csv`, `split=test`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `offshore_pigeon_point` | `3525 × 3538` | **132.80** | `5,311,980` (`%42.59`) | `5,273,673` (`%99.28`, `59.39s`) | `%79.32` (`4,213,474`) | `%6.76` (`359,099`) | `%13.92` (`739,407`) | `19,843` |
| `offshore_santa_cruz` | `3547 × 3549` | **149.77** | `5,990,826` (`%47.59`) | `5,968,882` (`%99.63`, `62.04s`) | `%89.63` (`5,369,729`) | `%6.50` (`389,399`) | `%3.87` (`231,698`) | `22,656` |

*(Santa Cruz ham 2 m `SeafloorCharacter` alt-kod sayımları: `1: 33,480,671`, `2: 2,066,962`, `3: 1,428,754`, `4: 406,945`, `5: 11,580` [`%0.031`] → kod 5 `block_overrides` ile `255` yapıldı. VAT doğrulaması: Pigeon Point `14/14` satır, Santa Cruz `13/13` satır `VALUE % 10 == SUBSTRATE` geçti.)*

### 3.2 Backscatter Normalizasyonu ve `bs_source` Dağılımı

| Blok | Öncelik (`bs_source`) | Sensör | Mozaik Payı (`%`) | `valid=1` Payı (`%`) | Ham Medyan / IQR | Normalize Medyan / IQR (tüm `bs`) | Normalize Medyan / IQR (`valid=1`) | Ek Yeri (`seam`) Piksel |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `offshore_pigeon_point` | `0` | Reson 8101 | `62.64` | `62.56` | `121.990 / 31.418` | `0.0000 / 1.0000` | `0.0003 / 1.0034` | `28,805` |
| `offshore_pigeon_point` | `1` | Reson 7125 | `29.62` | `29.68` | `155.382 / 31.470` | `0.0015 / 1.0122` | `0.0015 / 1.0122` | *(yukarıda)* |
| `offshore_pigeon_point` | `2` | SWATHplus | `7.74` | `7.76` | `40371.008 / 23219.084` | `-0.1673 / 0.8871` | `-0.1674 / 0.8868` | *(yukarıda)* |
| `offshore_pigeon_point` | **Toplam** | *(3 sensör)* | `100.00` | `100.00` | — | — | **`-0.0118 / 0.9954`** | `28,805` (`0:80.84%, 1:6.86%, 2:12.31%`) |
| `offshore_santa_cruz` | `0` | SWATHplus | `100.00` | `100.00` | `29474.008 / 10485.548` | `0.0000 / 1.0000` | **`0.0014 / 0.9990`** | **`0`** |

*(Not: Pigeon Point'te SWATHplus, Reson 8101/7125'in kapsamadığı `%7.74` boşlukta kullanıldığı için kendi tam geçerli pikselleri üzerinde `0/1` normalize edildikten sonra yalnız boşluk alt-kümesinde `-0.167 / 0.887` değerini alır.)*

### 3.3 Video Gözlemleri ve Video–Harita Uyumu (Bağımsız Yerinde Doğrulama)

| Blok | Seyir | Blok İçi Nokta | `valid=1` Eşleşen (`n`) | Eşlenmeyen `MAJOR_GEO` | 3-Sınıf Uyum (`%`) | Kaya / Değil Uyum (`%`) |
|---|---|---:|---:|---|---:|---:|
| `offshore_pigeon_point` | `F307NC` | `318` | **`318`** | `{}` | **`65.72%`** (`209 / 318`) | **`85.53%`** (`272 / 318`) |
| `offshore_santa_cruz` | `S2210MB` | `171` | **`113`** | `{"": 58}` *(boş kayıt)* | **`75.22%`** (`85 / 113`) | **`88.50%`** (`100 / 113`) |

**`offshore_pigeon_point` Karışıklık Matrisleri (Satır = Video, Sütun = SeafloorCharacter, `n = 318`):**

| 3-Sınıf (Video \ SC) | SC 0 (`smooth_low_bs`) | SC 1 (`smooth_high_bs`) | SC 2 (`rugose`) | | Kaya/Değil (Video \ SC) | SC Değil (`{0,1}`) | SC Kaya (`2`) |
|---|---:|---:|---:|---|---|---:|---:|
| Video 0 (Mud/Sand) | 80 | 63 | 21 | | Video Değil | 145 | 22 |
| Video 1 (Gravel/Cobble) | 0 | 2 | 1 | | Video Kaya | 24 | 127 |
| Video 2 (Boulder/Rock) | 5 | 19 | 127 | | | | |

**`offshore_santa_cruz` Karışıklık Matrisleri (Satır = Video, Sütun = SeafloorCharacter, `n = 113`):**

| 3-Sınıf (Video \ SC) | SC 0 (`smooth_low_bs`) | SC 1 (`smooth_high_bs`) | SC 2 (`rugose`) | | Kaya/Değil (Video \ SC) | SC Değil (`{0,1}`) | SC Kaya (`2`) |
|---|---:|---:|---:|---|---|---:|---:|
| Video 0 (Mud/Sand) | 61 | 15 | 2 | | Video Değil | 76 | 2 |
| Video 1 (Gravel/Cobble) | 0 | 0 | 0 | | Video Kaya | 11 | 24 |
| Video 2 (Boulder/Rock) | 0 | 11 | 24 | | | | |

### 3.4 M5 Pencere Fizibilitesi (`1 km × 1 km` = `200 × 200` px, `valid ≥ 0.90`, Çakışmayan)

| Blok | Hizalı `200×200` Izgara (`valid ≥ 0.90` Toplam) | Hizalı Izgara (`her sınıf ≥ 0.05`) | Hizalı Izgara (`her sınıf ≥ 0.03`, bilgi amaçlı) | Stride-50 Açgözlü Çakışmayan (`her sınıf ≥ 0.05`) | Stride-50 Açgözlü Çakışmayan (`her sınıf ≥ 0.03`, bilgi amaçlı) |
|---|---:|---:|---:|---:|---:|
| `offshore_pigeon_point` | `106` | **`23`** | **`29`** | `26` | `28` |
| `offshore_santa_cruz` | `125` | **`14`** | **`19`** | `18` | `21` |

*(Not: `her sınıf ≥ 0.03` sayıları yalnızca bilgi amaçlıdır; M5 eşik kararı Claude Code'dadır.)*

### 3.5 M2a Doğrusal Sonda (`LogisticBaseline`, HMB Train, HMB Val ile `C` Seçimi)

Eğitim ve doğrulama: `offshore_half_moon_bay` (`C:\Users\reror\Desktop\benthic-ipp\data\processed\offshore_half_moon_bay`, salt-okunur); yapılandırma: `configs/features.yaml` (`c_grid=[0.001, 0.01, 0.1, 1.0, 10.0, 100.0]`, `selection_metric=nll`, `max_iter=500`, `ece_bins=15`, `seed=42`).

| Varyant (`D`, Seçilen `C`) | Değerlendirme Kümesi | `n` | `acc` | `macro_f1` | `nll` | `ece` |
|---|---|---:|---:|---:|---:|---:|
| `all_features` (`D=17`, `C=100.0`) | `hmb_val` *(referans)* | `3,009` | `0.8458` | `0.7962` | `0.3641` | `0.0198` |
| `all_features` (`D=17`, `C=100.0`) | `hmb_test` *(referans)* | `3,061` | `0.8406` | `0.7662` | `0.3408` | `0.0362` |
| `all_features` (`D=17`, `C=100.0`) | **`offshore_pigeon_point`** | `19,821` | `0.9013` | `0.7485` | `0.3206` | `0.0383` |
| `all_features` (`D=17`, `C=100.0`) | **`offshore_santa_cruz`** | `22,650` | `0.6493` | `0.4839` | `0.9252` | `0.1298` |
| `bathy_only` (`D=10`, `C=1.0`) | `hmb_val` *(referans)* | `3,009` | `0.8335` | `0.7649` | `0.4404` | `0.0258` |
| `bathy_only` (`D=10`, `C=1.0`) | `hmb_test` *(referans)* | `3,061` | `0.8314` | `0.7288` | `0.4401` | `0.0220` |
| `bathy_only` (`D=10`, `C=1.0`) | **`offshore_pigeon_point`** | `19,821` | `0.8862` | `0.6959` | `0.4218` | `0.1112` |
| `bathy_only` (`D=10`, `C=1.0`) | **`offshore_santa_cruz`** | `22,650` | `0.5278` | `0.4495` | `1.1659` | `0.1819` |

---

## 4. Test Tablosu

| ID | Durum | Ölçülen | Beklenen | Tolerans |
|---|---|---|---|---|
| T1c.1 (Manifest şeması, URL benzersizliği, mevcut bloklar değişmemiş) | PASS | 4 blok, `extra` rolü, blok içi tüm URL'ler ve bloklar arası tüm raster/habitat URL'leri benzersiz, HMB/BH bayt/URL birebir aynı | Şema geçerli, mevcut 2 blok değişmemiş, `< 2 GiB`/blok | 0 |
| T1c.2 (Sentetik `block_overrides` + `role="extra"` karo üretimi) | PASS | `VALUE % 10 == 5` → `255`, diğerleri analitik `{0,1,2,255}`; özel override yalnız hedeflenen bloğu etkiler; `role="extra"` ≡ `role="test"` | Elle hesaplanan sentetik diziye birebir eşit | 0 |
| T1c.3 (`@pytest.mark.data`, HMB & Bodega Head geriye dönük uyumluluk) | PASS | `offshore_half_moon_bay` ve `offshore_bodega_head` yeniden çözülen 5 m `label.tif` mevcut dosyayla piksel piksel eşit (`np.array_equal`) | 0 farklı piksel | 0 |
| T1c.4 (`@pytest.mark.data`, yeni blok raster & öznitelik bütünlüğü) | PASS | `offshore_pigeon_point` ve `offshore_santa_cruz`: 7 rasterın tamamı `EPSG:32610`, `5.0 m`, tek şekil/transform, `label ⊆ {0,1,2,255}`, `features.tif` 17 bant `features_meta.json` ile aynı | Tüm bütünlük koşulları sağlanır | `1e-9` m çözünürlük |
| Regresyon (M0–M4 birim testleri + ruff) | PASS | `101 passed` (61.33s), `ruff check .`: `All checks passed!` | Tüm birim testleri yeşil, 0 lint hatası | — |

---

## 5. `pytest` ve `ruff` Çıktıları (Kopyala-Yapıştır)

```text
=== RUFF ===
All checks passed!
=== PYTEST (unit) ===
........................................................................ [ 71%]
.............................                                            [100%]
============================== warnings summary ===============================
.venv\Lib\site-packages\torch\jit\_script.py:1488
.venv\Lib\site-packages\torch\jit\_script.py:1488
  C:\Users\reror\Desktop\benthic-ipp-m1c\.venv\Lib\site-packages\torch\jit\_script.py:1488: DeprecationWarning: `torch.jit.script` is deprecated. Please switch to `torch.compile` or `torch.export`.
    warnings.warn(

tests/test_data_align.py: 8 warnings
tests/test_data_labels.py: 2 warnings
tests/test_features_handcrafted.py: 1 warning
tests/test_ssl_encoder.py: 3 warnings
  C:\Users\reror\Desktop\benthic-ipp-m1c\.venv\Lib\site-packages\rasterio\transform.py:178: PendingDeprecationWarning: Use `@` matmul instead of `*` mul operator for matrix multiplication
    return Affine.translation(west, north) * Affine.scale(xsize, -ysize)

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
101 passed, 9 deselected, 16 warnings in 61.33s (0:01:01)
=== PYTEST (m1c data) ===
....                                                                     [100%]
4 passed, 2 deselected in 4.93s
```

---

## 6. AÇIK SORULAR

1. **Worktree veri yerleşimi ve tam `pytest -m data`:** Bu worktree'de (`benthic-ipp-m1c\data\`) yalnızca yeni 2 blok (`offshore_pigeon_point`, `offshore_santa_cruz`) indirilip işlenmiştir; mevcut HMB ve Bodega Head dosyaları ana klasörde (`benthic-ipp\data\`) tutulmuştur. Bu nedenle M1c gerçek veri testleri `uv run pytest tests/test_m1c_extra_blocks.py -m data -q` ile (`4 passed`, T1c.3 ana klasörü salt-okunur okur) doğrulanmıştır. `main`'e birleştirildikten ve `data/raw/` + `data/processed/` altındaki yeni iki blok ana klasöre taşındıktan/kopyalandıktan sonra tüm 4 blok üzerinde `uv run pytest -m data -q` tek seferde yeşil geçecektir.
2. **M5 pencere eşiği (`≥ 0.05` vs `≥ 0.03`):** İki yeni blok hizalı `200×200` ızgarada katı `≥ 0.05` ölçütüyle toplam `23 + 14 = 37` (gevşetilmiş `≥ 0.03` ile `29 + 19 = 48`) çakışmayan 1 km × 1 km pencere üretmektedir; nihai eşik seçimi Claude Code'a bırakılmıştır.
3. **`f307nc_video_observations.zip` paylaşılan URL:** `F307NC` eyalet çapında çok-bloklu bir seyir dosyası olduğundan hem `offshore_half_moon_bay` hem `offshore_pigeon_point` altında referanslanmaktadır (T1c.1 testinde blok içi URL benzersizliği ve bloklar arası tüm raster/habitat URL benzersizliği doğrulanmıştır).

---

## 7. Sonraki Adım Önerisi

1. Claude Code'un `antigravity/m1c-extra-blocks` dalını denetlemesi ve Emre onayıyla `main`'e birleştirilmesi.
2. Birleştirme sonrası Emre onayıyla `benthic-ipp-m1c\data\{raw,processed}\{offshore_pigeon_point,offshore_santa_cruz}` klasörlerinin ana deponun `data\` altına kopyalanması/taşınması ve ana depoda `uv run pytest -m data -q` ile 4 bloğun toplu doğrulanması.
3. Yeni iki bloğun M3/M5 bölgeler arası genelleme ve çok-pencereli IPP değerlendirmelerine eklenmesi.
