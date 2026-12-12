# M1c — Ek USGS CSMP Blokları Keşif ve İndirme Raporu (Aşama A)

**Dal:** `antigravity/m1c-extra-blocks` (worktree: `C:\Users\reror\Desktop\benthic-ipp-m1c`, taban: `main @ 42f2938`)
**Tarih:** 2026-12-12
**Kapsam:** Yalnızca Aşama A — 7 UTM Zone 10N USGS CSMP aday bloğunun HTML/XML ve HTTP `HEAD` doğrulaması, 2 blok önerisi, `configs/data_manifest.yaml` güncellemesi (`role: "extra"`) ve `scripts/download.py` ile ham arşiv indirmesi. **İşleme (`prepare_data.py`, `make_features.py`) Aşama B onayı beklenerek ÇALIŞTIRILMAMIŞTIR.**

---

## 1. Özet ve Karar

- **Taranan adaylar (7 adet, tamamı UTM Zone 10N, USGS Data Series 781):** `Offshore of Santa Cruz`, `Offshore of Monterey`, `Offshore of Pigeon Point`, `Offshore of San Gregorio`, `Offshore of Scott Creek`, `Offshore of Pacifica`, `Offshore of Point Reyes`. (UTM Zone 11N blokları kapsam dışıdır.)
- **Doğrulama kapsamı:** 7 katalog HTML sayfası, 53 FGDC XML metadata dosyası (tümü HTTP 200) ve 44 arşiv dosyası için canlı HTTP `HEAD Content-Length` (tümü HTTP 200) doğrulandı; ayrıca DS 781 `video_observations` altındaki 3 seyir shapefile'ı (`F307NC`, `L908NC`, `S2210MB`) XML ve HTTP `HEAD` ile doğrulandı.
- **Önerilen 2 blok (ölçüt 1–3 tümü `DOĞRULANDI`):**
  1. **`offshore_pigeon_point` (Offshore of Pigeon Point — OFR 2015–1232, `124.48 MiB`)**: `SUBSTRATE 1–4` birebir aynı (ek kod yok), kaya `%13.7` ve karışık `%5.7` (`2+4 = %7.2`, her ikisi `≥ %5`), HMB'nin `35.8 km` güneyinde (San Gregorio ile ayrık), Bodega Head'in `144.2 km` güneyinde, `F307NC` video kapsıyor, mevcut pipeline ile tam uyumlu.
  2. **`offshore_santa_cruz` (Offshore of Santa Cruz — OFR 2016–1024, `263.82 MiB`)**: `SUBSTRATE 1–4` birebir aynı (+ `<%0.1` kod 5 insan yapımı → `ignore_substrate: [5]`), **tek birleşik 2 m SWATHplus backscatter** (blok içi sonar dikişi yok — ölçüt 6 birincisi), mevcut iki bloktan tamamen bağımsız **3. video seyri (`S2210MB`)**, HMB'nin `69.7 km`, Bodega Head'in `178.5 km`, Pigeon Point'in `36.3 km` güneyinde (arada Scott Creek bloğu var) ve mevcut pipeline ile tam uyumlu. *(Ölçüt 4 notu: Sheet 5 kaya oranı `%3.8` olup `%5` eşiğinin hemen altındadır; ancak Sheet 7 Habitat sert kaya `%8.2` [12.3 km²] olup kayalık resiflerde yerel yoğunlaşma mevcuttur. Alternatif olan Point Reyes'te kaya daha düşüktür [`%2.9`] ve video 2 seyre bölünmüştür; Monterey ise 2 m + 5 m iki ayrı batimetri ve iki ayrı `SeafloorCharacter` ızgarası + CMECS Habitat ile mevcut `prepare_data.py` pipeline'ı tarafından desteklenmemektedir.)*
- **Toplam ek indirme boyutu:** **388.30 MiB** (`124.48 + 263.82 MiB`; 12 dosya, blok başına 2 GB sınırının `< %13`'ü).

---

## 2. Mevcut Bloklar ve Video Seyirleri Referansı

| Mevcut Blok (`role`) | BBox (Lon W..E, Lat S..N) | Video Seyri (DS 781) | Yayın |
|---|---|---|---|
| `offshore_half_moon_bay` (`dev`) | `-122.59..-122.41`, `37.38..37.54` | `F307NC` (`2,790` eyalet noktası) | OFR 2014–1214 |
| `offshore_bodega_head` (`test`) | `-123.17..-122.97`, `38.25..38.41` | `L908NC` (`1,917` eyalet noktası) | OFR 2015–1140 |

| Video Seyri (DS 781) | URL | HEAD Boyut (MiB / B) | Toplam Nokta (XML) | BBox (WGS84 Lon / Lat) | `MAJOR_GEO` / `MINOR_GEO` | Durum |
|---|---|---:|---:|---|---|---|
| `F307NC` | https://pubs.usgs.gov/ds/781/video_observations/data/f307nc_video_observations.zip | `0.25 MiB` (`259,539 B`) | `2,790` | `-123.065..-122.341`, `37.079..38.046` | Var (`MAJOR_GEO`, `MINOR_GEO`) | `DOĞRULANDI` |
| `L908NC` | https://pubs.usgs.gov/ds/781/video_observations/data/l908nc_video_observations.zip | `0.17 MiB` (`182,145 B`) | `1,917` | `-123.385..-122.969`, `38.037..38.599` | Var (`MAJOR_GEO`, `MINOR_GEO`) | `DOĞRULANDI` |
| `S2210MB` | https://pubs.usgs.gov/ds/781/video_observations/data/s2210mb_video_observations.zip | `0.17 MiB` (`175,868 B`) | `1,848` | `-122.325..-121.812`, `36.228..37.098` | Var (`MAJOR_GEO`, `MINOR_GEO`) | `DOĞRULANDI` |

*(Not: Kesin blok içi video nokta sayıları `.shp` indirildikten sonra blok sınırına kırpılarak kesinleşir; tablodaki tahmini nokta sayıları seyir toplamının kapsanan blok sayısına göre alt/üst kestirimidir.)*

---

## 3. Aday Bloklar Karşılaştırma Tablosu (7 Blok, UTM Zone 10N)

*(Boyutlar `1 MiB = 1,048,576 B` olarak HTTP `HEAD Content-Length` üzerinden hesaplanmıştır. Tüm 7 blok için `SeafloorCharacter` XML'inde `VALUE = SUBSTRATE + depth_offset(0/10/20/30) + slope_offset(0/50/100/150)` formülü ve `SUBSTRATE = VALUE % 10` kuralı **DOĞRULANDI**.)*

| Blok & Katalog / Yayın | Katmanlar, Backscatter Sensörleri & HEAD Boyutları | `SUBSTRATE` Kodları (XML'den Aynen) & `VALUE % 10` | CRS (Katman Bazlı) & UTM Zonu | Sınıf Alan Oranları (Yayın Tablosu) | Video Gözlemleri (DS 781) & Tahmini Nokta | HMB / BH Uzaklık & Örtüşme |
|---|---|---|---|---|---|---|
| **1. Offshore of Pigeon Point** *(ÖNERİLEN #1)*<br>[Katalog](https://cmgds.marine.usgs.gov/data/csmp/OffshorePigeonPoint/data_catalog_OffshorePigeonPoint.html)<br>OFR 2015–1232 ([DOI](https://doi.org/10.3133/ofr20151232)) | `DOĞRULANDI`<br>• Bathy 2m: **76.54 MiB** (`[-74.65..-2.20 m]`)<br>• BS (**3 sensör**): `A_8101` **21.38 MiB** `[39..254]`, `B_7125` **11.95 MiB** `[0..254]`, `C_Swath` **11.74 MiB** `[9.88..65535]`<br>• SeafloorChar 2m: **2.04 MiB**<br>• Habitat (Greene): **0.58 MiB**<br>• Video (`F307NC`): **0.25 MiB**<br>**Toplam: 124.48 MiB** | `DOĞRULANDI`<br>`VALUE 1..63`, `SUBSTRATE 1..4` (**ek kod yok**):<br>`1`: Fine- to medium-grained smooth sediment<br>`2`: Mixed smooth sediment and rock<br>`3`: Rock and boulder, rugose<br>`4`: Medium- to coarse- grained sediment<br>**HMB ile birebir aynı; `VALUE % 10` geçerli.** | `DOĞRULANDI`<br>**UTM Zone 10N**<br>• Bathy & SC: NAD83<br>• BS & Habitat: WGS84<br>• Video: WGS84 coğ. | `DOĞRULANDI` *(OFR 2015–1232 Sheet 5)*<br>• C1: **%79.1** (104.8 km²)<br>• C2: **%5.7** (7.5 km²)<br>• C3: **%13.7** (18.1 km²)<br>• C4: **%1.5** (2.0 km²)<br>*(3-sınıf: 0=%79.1, 1=%7.2, 2=%13.7)* | `DOĞRULANDI`<br>**`F307NC`** (`0.25 MiB`, eyalet 2,790 nokta; bbox bloğun batı/kuzey büyük kısmını kapsar; tahmini ~200–500 nokta). *(Katalogda yalnız `F307NC` listeli; `S2210MB` bbox'ı yalnız güney kenara dokunur.)* | `DOĞRULANDI`<br>BBox `(-122.49..-122.29, 37.07..37.23)`<br>• HMB: **35.8 km** G (örtüşme **YOK**, arada San Gregorio, kenar boşluğu 16.7 km)<br>• BH: **144.2 km** G |
| **2. Offshore of Santa Cruz** *(ÖNERİLEN #2)*<br>[Katalog](https://cmgds.marine.usgs.gov/data/csmp/OffshoreSantaCruz/data_catalog_OffshoreSantaCruz.html)<br>OFR 2016–1024 ([DOI](https://doi.org/10.3133/ofr20161024)) | `DOĞRULANDI`<br>• Bathy 2m: **127.19 MiB** (`[-97.66..-0.05 m]`)<br>• BS (**1 tek sensör**): `Swath` **134.63 MiB** `[1..65535]`<br>• SeafloorChar 2m: **1.46 MiB**<br>• Habitat (Greene): **0.37 MiB**<br>• Video (`S2210MB`): **0.17 MiB**<br>**Toplam: 263.82 MiB** | `DOĞRULANDI`<br>`VALUE 1..53`, `SUBSTRATE 1..5`:<br>`1–4` HMB ile **birebir aynı**<br>`5`: Hard anthropogenic material (`<%0.1`, `ignore_substrate: [5]` ile dışlanır)<br>**`VALUE % 10` geçerli.** | `DOĞRULANDI`<br>**UTM Zone 10N**<br>• Bathy & SC: NAD83<br>• BS & Habitat: WGS84<br>• Video: WGS84 coğ. | `DOĞRULANDI` *(OFR 2016–1024 Sheet 5 & Sheet 7)*<br>• C1: **~%89.5** (127.9–134 km²)<br>• C2: **%5.5** (8.3 km²)<br>• C3: **%3.8** (5.7 km²; *Sheet 7 sert kaya %8.2 / 12.3 km²*)<br>• C4: **%1.1** (1.6 km²)<br>• C5: **<%0.1** *(ignore)* | `DOĞRULANDI`<br>**`S2210MB`** (`0.17 MiB`, eyalet 1,848 nokta; **bağımsız 3. seyir**, bloğun tamamını kapsar; tahmini ~300–600 nokta). | `DOĞRULANDI`<br>BBox `(-122.20..-122.00, 36.84..37.00)`<br>• HMB: **69.7 km** G (örtüşme **YOK**)<br>• BH: **178.5 km** G<br>• Pigeon Point: **36.3 km** G (arada Scott Creek, kenar boşluğu 7.8 km) |
| **3. Offshore of Point Reyes**<br>[Katalog](https://pubs.usgs.gov/ds/781/OffshorePointReyes/data_catalog_OffshorePointReyes.html)<br>OFR 2015–1114 ([DOI](https://doi.org/10.3133/ofr20151114)) | `DOĞRULANDI`<br>• Bathy 2m: **74.93 MiB** (`[-73.97..-0.51 m]`)<br>• BS (**3 sensör**): `A_8101` **46.49 MiB** `[1..254]`, `B_Swath` **6.71 MiB** `[1..254]`, `C_7125` **2.22 MiB** `[1..254]`<br>• SeafloorChar 2m: **2.19 MiB**<br>• Habitat (Greene): **1.30 MiB**<br>• Video: `L908NC` (**0.17**) + `F307NC` (**0.25**)<br>**Toplam: 134.26 MiB** | `DOĞRULANDI`<br>`VALUE 1..63`, `SUBSTRATE 1..4` (**ek kod yok**):<br>`1–4` HMB ile **birebir aynı**.<br>**`VALUE % 10` geçerli.** | `DOĞRULANDI`<br>**UTM Zone 10N**<br>• Bathy & SC: NAD83<br>• BS & Habitat: WGS84<br>• Video: WGS84 coğ. | `DOĞRULANDI` *(OFR 2015–1114 Sheet 5)*<br>• C1: **%76.0** (138.3 km²)<br>• C2: **%14.9** (27.2 km²)<br>• **C3: %2.9** (5.3 km²) *(eşik `< %5`!)*<br>• C4: **%6.2** (11.3 km²)<br>*(Sheet 7 sert kaya %5.5)* | `DOĞRULANDI`<br>İki seyre bölünmüş: **`L908NC`** kuzey (`lat ≥ 38.037`) ve **`F307NC`** güney (`lat ≤ 38.046`). `prepare_data.py` tek `video_obs` okur. | `DOĞRULANDI`<br>BBox `(-123.09..-122.89, 37.94..38.10)`<br>• HMB: **75.7 km** K (örtüşme **YOK**)<br>• BH: **35.2 km** G (arada Tomales Point) |
| **4. Offshore of Monterey**<br>[Katalog](https://cmgds.marine.usgs.gov/data/csmp/OffshoreMonterey/data_catalog_OffshoreMonterey.html)<br>OFR 2016–1110 ([DOI](https://doi.org/10.3133/ofr20161110)) | `DOĞRULANDI`<br>• Bathy (**2 ayrı ızgara**): 2m **213.06 MiB** + 5m **29.92 MiB**<br>• BS (**4 sensör/ızgara**): 2m `Swath` **2.56**, `7125` **16.86**, `8101` **7.06** `[1..255]` + 5m **5.67 MiB** `[-60..-9 dB]`<br>• SeafloorChar (**2 ayrı ızgara**): 2m **1.66** + 5m **0.86 MiB**<br>• Habitat (**CMECS**, Greene değil!): **0.92 MiB**<br>• Video (`S2210MB`): **0.17 MiB**<br>**Toplam: 278.74 MiB** | `DOĞRULANDI`<br>2m `VALUE 1..123` (`SUBSTRATE 1..4`), 5m `VALUE 1..133` (`SUBSTRATE 1..5`; kod 5 Hard anthropogenic).<br>`1–4` HMB ile **birebir aynı**; `VALUE % 10` geçerli.<br>**Uyarı:** İki ayrı SC rasteri mevcut pipeline ile uyumsuz. | `DOĞRULANDI`<br>**UTM Zone 10N**<br>• Bathy & SC (2m, 5m): NAD83<br>• BS & Habitat: WGS84<br>• Video: WGS84 coğ. | `DOĞRULANDI` *(OFR 2016–1110 Sheet 5)*<br>• C1: **%62.1** (160.8 km²)<br>• C2: **%17.2**<br>• C3: **%15.9**<br>• C4: **%4.8**<br>*(En dengeli dağılım; ancak 2m+5m bölünmüş ızgara)* | `DOĞRULANDI`<br>**`S2210MB`** (`0.17 MiB`, eyalet 1,848 nokta; bloğu kapsar; tahmini ~300–600 nokta). | `DOĞRULANDI`<br>BBox `(-122.06..-121.81, 36.53..36.69)`<br>• HMB: **106.6 km** G (örtüşme **YOK**)<br>• BH: **215.5 km** G |
| **5. Offshore of Scott Creek**<br>[Katalog](https://cmgds.marine.usgs.gov/data/csmp/OffshoreScottCreek/data_catalog_OffshoreScottCreek.html)<br>OFR 2015–1191 ([DOI](https://doi.org/10.3133/ofr20151191)) | `DOĞRULANDI`<br>• Bathy 2m: **104.27 MiB** (`[-79.88..-2.57 m]`)<br>• BS (**3 sensör**): `A_8101` **3.52**, `B_7125` **3.45**, `C_Swath` **87.43 MiB** `[5.73..65535]`<br>• SeafloorChar 2m: **1.99 MiB**<br>• Habitat (Greene): **0.68 MiB**<br>• Video: `F307NC` (**0.25**) + `S2210MB` (**0.17**)<br>**Toplam: 201.75 MiB** | `DOĞRULANDI`<br>`VALUE 1..63`, `SUBSTRATE 1..4` (**ek kod yok**):<br>`1–4` HMB ile **birebir aynı**; `VALUE % 10` geçerli. | `DOĞRULANDI`<br>**UTM Zone 10N**<br>• Bathy & SC: NAD83<br>• BS & Habitat: WGS84 | Sheet 5: `DOĞRULANAMADI`<br>*(Sheet 7 Habitat `DOĞRULANDI`: Soft %84.8 [109.0 km²], Hard rock %14.5 [18.6 km²], **Mixed %0.7** [0.9 km²])* | `DOĞRULANDI`<br>İki seyre bölünmüş: `F307NC` kuzey kenar (`lat ≥ 37.079`), `S2210MB` güney/ana kısım (`lat ≤ 37.098`). | `DOĞRULANDI`<br>BBox `(-122.39..-122.19, 36.94..37.10)`<br>• HMB: **52.3 km** G, BH: **161.0 km** G<br>• Pigeon Point ve Santa Cruz'a **bitişik/örtüşük** |
| **6. Offshore of Pacifica**<br>[Katalog](https://pubs.usgs.gov/ds/781/OffshorePacifica/data_catalog_OffshorePacifica.html)<br>OFR 2014–1260 ([DOI](https://doi.org/10.3133/ofr20141260)) | `DOĞRULANDI`<br>• Bathy 2m: **93.51 MiB** (`[-45.19..-1.54 m]`) *(HTML'de hatalı 13.9 MB yazıyor!)*<br>• BS (**2 sensör**): `A_8101` **7.10**, `B_7125` **26.70 MiB** `[0..254]`<br>• SeafloorChar 2m: **0.58 MiB**<br>• Habitat (Greene): **0.99 MiB**<br>• Video (`F307NC`): **0.25 MiB**<br>**Toplam: 129.12 MiB** | `DOĞRULANDI`<br>`VALUE 1..14`, `SUBSTRATE 1..4` (**ek kod yok**):<br>`1–4` HMB ile **birebir aynı**; `VALUE % 10` geçerli. | `DOĞRULANDI`<br>**UTM Zone 10N**<br>• Bathy: NAD83<br>• BS, SC, Habitat: WGS84 | Sheet 5: `DOĞRULANAMADI` | `DOĞRULANDI`<br>**`F307NC`** (`0.25 MiB`, eyalet 2,790 nokta; bloğu kapsar). | `DOĞRULANDI`<br>BBox `(-122.65..-122.40, 37.54..37.70)`<br>• **HMB kuzey sınırına hemen bitişik** (`lat = 37.54`, merkez uzaklığı yalnız **17.9 km**)<br>• BH: **92.3 km** G |
| **7. Offshore of San Gregorio**<br>[Katalog](https://pubs.usgs.gov/ds/781/OffshoreSanGregorio/data_catalog_OffshoreSanGregorio.html)<br>SIM 3306 ([DOI](https://doi.org/10.3133/sim3306)) | `DOĞRULANDI`<br>• Bathy 2m: **13.61 MiB** (`[-66.30..-1.69 m]`)<br>• BS (**2 sensör**): `A_8101` **13.76**, `B_7125` **15.07 MiB** `[0..254]`<br>• SeafloorChar 2m: **1.40 MiB**<br>• Habitat (Greene): **0.82 MiB**<br>• Video (`F307NC`): **0.25 MiB**<br>**Toplam: 44.92 MiB** | `DOĞRULANDI`<br>`VALUE 1..12`, `SUBSTRATE 1..4` (**ek kod yok**):<br>`1–4` HMB ile **birebir aynı**; `VALUE % 10` geçerli. | `DOĞRULANDI`<br>**UTM Zone 10N**<br>• Tüm katmanlar: WGS84 | Sheet 5: `DOĞRULANAMADI` | `DOĞRULANDI`<br>**`F307NC`** (`0.25 MiB`, eyalet 2,790 nokta; bloğu kapsar). | `DOĞRULANDI`<br>BBox `(-122.54..-122.34, 37.23..37.39)`<br>• **HMB ile ÖRTÜŞÜR** (`lat 37.38–37.39`, merkez uzaklığı **17.5 km**) → **Ölçüt 5 ELENİR** |

---

## 4. Seçim Gerekçesi (Ölçüt 1–6 Sırasıyla)

### Önerilen Çift: `offshore_pigeon_point` + `offshore_santa_cruz`

1. **Ölçüt 1 (`SUBSTRATE 1–4` anlamları HMB ile aynı):** Her iki blokta da FGDC XML'den birebir `DOĞRULANDI`. Pigeon Point'te hiç ek kod yoktur (`1..4`); Santa Cruz'da yalnızca `<%0.1` oranında kod `5` (*Hard anthropogenic material*) bulunur ve Aşama B'de `configs/label_map.yaml` içine eklenecek minimal `block_overrides: {offshore_santa_cruz: {ignore_substrate: [5]}}` ile `255` (`ignore`) olarak dışlanır.
2. **Ölçüt 2 (UTM Zone 10N, `< 2 GB`/blok):** Her ikisi de UTM Zone 10N (`DOĞRULANDI`); toplam boyutlar **124.48 MiB** (Pigeon Point) ve **263.82 MiB** (Santa Cruz) — sınırın çok altında.
3. **Ölçüt 3 (Video gözlemi var):**
   - Pigeon Point: **`F307NC`** (`DOĞRULANDI`, `MAJOR_GEO` mevcut).
   - Santa Cruz: **`S2210MB`** (`DOĞRULANDI`, `MAJOR_GEO` mevcut) — mevcut HMB (`F307NC`) ve Bodega Head (`L908NC`) bloklarından **tamamen bağımsız 3. kamera seyri**.
4. **Ölçüt 4 (Kaya ≥ %5 ve karışık ≥ %5):**
   - **Pigeon Point** her iki eşiği de fazlasıyla geçer: karışık `%5.7` (`2+4 = %7.2`), kaya **`%13.7`** (`DOĞRULANDI`).
   - **Santa Cruz:** Karışık eşiği sağlanır (`%5.5`, `2+4 = %6.6`), ancak kaya oranı (`%3.8`) `%5` eşiğinin altındadır — **ölçüt 4 sağlanmadı, gerekçe: bağımsız video seyri + tek dikişsiz backscatter + alternatifler daha zayıf** (Sheet 7 Habitat sert kaya `%8.2` / `12.3 km²` olup kayalık alanlar yerel resiflerde yoğunlaşmıştır).
   - *Diğer bloklar neden elendi?*
     - **Offshore of Monterey:** Sınıf dengesi en yüksek adaydır (`C2=%17.2`, `C3=%15.9`), **ancak** batimetri ve `SeafloorCharacter` katmanları **2 m (sığ) + 5 m (derin kanyon)** olarak ikişer ayrı dosyaya bölünmüştür, 4 backscatter dosyası içerir (biri dB ölçeğinde `[-60..-9]`) ve `Habitat` shapefile'ı Greene yerine **CMECS** şemasındadır. Mevcut `scripts/prepare_data.py` tek `bathy` ve tek `label` rasteri bekler (yeni pipeline yazmak kapsam dışıdır).
     - **Offshore of Point Reyes:** Coğrafi olarak iyi ayrılmıştır (`35.2 km` BH güneyi, `75.7 km` HMB kuzeyi), ancak Sheet 5 kaya oranı yalnızca **`%2.9`** (`5.3 km²`, Santa Cruz'dan da düşük), 3 backscatter sensörü vardır ve video gözlemleri `L908NC` (kuzey) + `F307NC` (güney) olmak üzere iki seyre bölünmüştür.
     - **Offshore of Scott Creek:** Sheet 5 oranları `DOĞRULANAMADI` (Sheet 7 Habitat karışık yalnızca `%0.7`), ayrıca Pigeon Point ve Santa Cruz'un ikisine de doğrudan bitişiktir.
     - **Offshore of San Gregorio & Pacifica:** San Gregorio HMB ile örtüşür (`lat 37.38–37.39`); Pacifica HMB'nin hemen kuzey sınırına bitişiktir (`lat 37.54`, `17.9 km`).
5. **Ölçüt 5 (Coğrafi ayrıklık):** 4 blok kuzeyden güneye tam ayrık bir enlem profili oluşturur:
   - Bodega Head (`38.25..38.41°N`) — *75+ km boşluk* — Half Moon Bay (`37.38..37.54°N`) — *16.7 km (San Gregorio) boşluk* — **Pigeon Point (`37.07..37.23°N`)** — *7.8 km (Scott Creek) boşluk* — **Santa Cruz (`36.84..37.00°N`)**.
6. **Ölçüt 6 (Daha az backscatter sensörü):** Santa Cruz **tek birleşik 2 m SWATHplus** dosyası ile tüm 7 aday arasında **en temiz** (dikişsiz) backscatter katmanına sahiptir; Pigeon Point 3 sensörlüdür (mevcut `offshore_bodega_head` ile birebir aynı sensör üçlüsü: `8101`, `7125`, `Swath`).

---

## 5. Tam İndirme Listesi (`configs/data_manifest.yaml` Eklenen Girdiler)

Mevcut iki bloğun (`offshore_half_moon_bay`, `offshore_bodega_head`) girdilerine dokunulmadan aşağıdaki 12 dosya (`role: "extra"`) `configs/data_manifest.yaml` sonuna eklenmiştir:

| Blok (`role`) | Katman | Dosya Adı | Tam URL | HEAD Boyut (MiB) | `Content-Length` (B) |
|---|---|---|---|---:|---:|
| `offshore_pigeon_point` (`extra`) | `bathy` | `Bathymetry_OffshorePigeonPoint.zip` | https://cmgds.marine.usgs.gov/data/csmp/OffshorePigeonPoint/data/Bathymetry_OffshorePigeonPoint.zip | 76.54 | 80,260,051 |
| `offshore_pigeon_point` (`extra`) | `backscatter` | `BackscatterA_8101_OffshorePigeonPoint.zip` | https://cmgds.marine.usgs.gov/data/csmp/OffshorePigeonPoint/data/BackscatterA_8101_OffshorePigeonPoint.zip | 21.38 | 22,416,002 |
| `offshore_pigeon_point` (`extra`) | `backscatter` | `BackscatterB_7125_OffshorePigeonPoint.zip` | https://cmgds.marine.usgs.gov/data/csmp/OffshorePigeonPoint/data/BackscatterB_7125_OffshorePigeonPoint.zip | 11.95 | 12,529,962 |
| `offshore_pigeon_point` (`extra`) | `backscatter` | `BackscatterC_Swath_OffshorePigeonPoint.zip` | https://cmgds.marine.usgs.gov/data/csmp/OffshorePigeonPoint/data/BackscatterC_Swath_OffshorePigeonPoint.zip | 11.74 | 12,313,168 |
| `offshore_pigeon_point` (`extra`) | `label` | `SeafloorCharacter_OffshorePigeonPoint.zip` | https://cmgds.marine.usgs.gov/data/csmp/OffshorePigeonPoint/data/SeafloorCharacter_OffshorePigeonPoint.zip | 2.04 | 2,139,449 |
| `offshore_pigeon_point` (`extra`) | `habitat_polygons` | `Habitat_OffshorePigeonPoint.zip` | https://cmgds.marine.usgs.gov/data/csmp/OffshorePigeonPoint/data/Habitat_OffshorePigeonPoint.zip | 0.58 | 605,368 |
| `offshore_pigeon_point` (`extra`) | `video_obs` | `f307nc_video_observations.zip` | https://pubs.usgs.gov/ds/781/video_observations/data/f307nc_video_observations.zip | 0.25 | 259,539 |
| `offshore_santa_cruz` (`extra`) | `bathy` | `Bathymetry_OffshoreSantaCruz.zip` | https://cmgds.marine.usgs.gov/data/csmp/OffshoreSantaCruz/data/Bathymetry_OffshoreSantaCruz.zip | 127.19 | 133,369,514 |
| `offshore_santa_cruz` (`extra`) | `backscatter` | `Backscatter_Swath_OffshoreSantaCruz.zip` | https://cmgds.marine.usgs.gov/data/csmp/OffshoreSantaCruz/data/Backscatter_Swath_OffshoreSantaCruz.zip | 134.63 | 141,168,901 |
| `offshore_santa_cruz` (`extra`) | `label` | `SeafloorCharacter_OffshoreSantaCruz.zip` | https://cmgds.marine.usgs.gov/data/csmp/OffshoreSantaCruz/data/SeafloorCharacter_OffshoreSantaCruz.zip | 1.46 | 1,535,487 |
| `offshore_santa_cruz` (`extra`) | `habitat_polygons` | `Habitat_OffshoreSantaCruz.zip` | https://cmgds.marine.usgs.gov/data/csmp/OffshoreSantaCruz/data/Habitat_OffshoreSantaCruz.zip | 0.37 | 383,877 |
| `offshore_santa_cruz` (`extra`) | `video_obs` | `s2210mb_video_observations.zip` | https://pubs.usgs.gov/ds/781/video_observations/data/s2210mb_video_observations.zip | 0.17 | 175,868 |

- **Blok toplamları:** `offshore_pigeon_point` = **124.48 MiB** (`130,523,539 B`); `offshore_santa_cruz` = **263.82 MiB** (`276,633,647 B`).
- **Genel ek toplam:** **388.30 MiB** (`407,157,186 B`).

---

## 6. İndirme Doğrulama Çıktısı (Aşama A)

İndirme `C:\Users\reror\Desktop\benthic-ipp-m1c` altında `scripts/download.py` ile sırayla çalıştırılmış, **12/12 dosya** HTTP `HEAD Content-Length` ile **bayt bayt birebir eşleşerek** `data/raw/<blok>/` altına indirilmiş, `SHA256SUMS` dosyaları yazılmış ve `.zip` arşivleri güvenli biçimde açılmıştır. **İşleme (`prepare_data.py`, `make_features.py`) ÇALIŞTIRILMAMIŞTIR.**

```text
Processed 7 files (124.48 MiB):
  [downloaded] offshore_pigeon_point/Bathymetry_OffshorePigeonPoint.zip | 80260051 B (76.54 MiB) | sha256=388559cdf14f66a5e1ab9dd0244dd8ca6d641f0fd529b3d6e34f8a0172bbac8c
  [downloaded] offshore_pigeon_point/BackscatterA_8101_OffshorePigeonPoint.zip | 22416002 B (21.38 MiB) | sha256=20fec35336c9fae209d9ff9c9d69c74dfd120cf5d3bcdd1180427dd238063b17
  [downloaded] offshore_pigeon_point/BackscatterB_7125_OffshorePigeonPoint.zip | 12529962 B (11.95 MiB) | sha256=95d7d3faf471e0cb1a90d4f260c3e7ae8f13b172a5950a781d29a656cd685582
  [downloaded] offshore_pigeon_point/BackscatterC_Swath_OffshorePigeonPoint.zip | 12313168 B (11.74 MiB) | sha256=0abf8fcb65a729e6a6a8db4f9a12825ed9273acb677b8830594815d7a9b3654c
  [downloaded] offshore_pigeon_point/SeafloorCharacter_OffshorePigeonPoint.zip | 2139449 B (2.04 MiB) | sha256=5902db088f639e336edfdcb567c196193c926b1efcac00649b9786f544389796
  [downloaded] offshore_pigeon_point/Habitat_OffshorePigeonPoint.zip | 605368 B (0.58 MiB) | sha256=6b0a61f0c223e2206bc0669b67a4f482a5ee3fea4724e11d8021782285e00cab
  [downloaded] offshore_pigeon_point/f307nc_video_observations.zip | 259539 B (0.25 MiB) | sha256=5a524a75155d953ac7b0808213741c9f0681d63a2c4f682fc39238413dec1d07
Processed 5 files (263.82 MiB):
  [downloaded] offshore_santa_cruz/Bathymetry_OffshoreSantaCruz.zip | 133369514 B (127.19 MiB) | sha256=521bc7a04040fed427d4173101d74e3f676363cee51dd3606101c3647bbbea1d
  [downloaded] offshore_santa_cruz/Backscatter_Swath_OffshoreSantaCruz.zip | 141168901 B (134.63 MiB) | sha256=739764a4b7289d7332d212f314fb8585c073abff8bc1959e2f0e2bef72ef7496
  [downloaded] offshore_santa_cruz/SeafloorCharacter_OffshoreSantaCruz.zip | 1535487 B (1.46 MiB) | sha256=b6e86d2d518619cb7760f8f2331b2eb768e054a89ab74498e42634c414471cd3
  [downloaded] offshore_santa_cruz/Habitat_OffshoreSantaCruz.zip | 383877 B (0.37 MiB) | sha256=0cc8a43d710100bd93ffb6ea4ae73fc6011f5c025b80e0094a0e80e7c17c5138
  [downloaded] offshore_santa_cruz/s2210mb_video_observations.zip | 175868 B (0.17 MiB) | sha256=48283dc9362a1f3654ec24452f72cb84c25092157f2867d9cb6c060393bb44a6
```

---

## 7. Aşama B Öncesi AÇIK SORULAR / Uyumluluk Notları

1. **AÇIK SORU #1 — `src/benthic/data/tiles.py` içinde `role: "extra"` desteği:**
   Mevcut `generate_tiles()` (satır 62) yalnızca `role in ("dev", "test")` kabul etmektedir (`ValueError` fırlatır). `extra` blokları değerlendirme/ek test amaçlı olduğundan Aşama B'de `role in ("test", "extra")` durumunda tüm karoların `split="test"` olarak üretilmesi (minimal 1 satırlık güncelleme) uygun mudur?
2. **AÇIK SORU #2 — Santa Cruz `SUBSTRATE 5` (`Hard anthropogenic material`, `<%0.1`) geçersiz kılması:**
   Aşama B'de `configs/label_map.yaml` içine `block_overrides: {offshore_santa_cruz: {ignore_substrate: [5]}}` eklenip `src/benthic/data/labels.py` ve `scripts/prepare_data.py` içinde yalnızca bu alanı okuyacak minimal destek (mevcut HMB/Bodega davranışını hiç değiştirmeden) eklenecektir.
3. **AÇIK SORU #3 — M2a doğrusal sonda için HMB verisinin konumu:**
   Aşama B'de yeni bloklar üzerinde M2a doğrusal sondası (HMB train ile eğitilmiş `LogisticBaseline`) istenecektir. Worktree `benthic-ipp-m1c\data\processed\` altında yalnızca yeni iki blok üretileceğinden, HMB `features.tif` / `tiles_offshore_half_moon_bay.csv` dosyalarının salt-okunur (`read-only`) olarak `C:\Users\reror\Desktop\benthic-ipp\data\processed\offshore_half_moon_bay\` üzerinden okunması mı, yoksa Aşama B onayıyla kopyalanması mı tercih edilir? *(Aşama A'da ana klasöre kesinlikle dokunulmamıştır.)*
