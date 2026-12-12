# M1a — Veri Keşfi ve İndirme Listesi Raporu (`antigravity/m1a-data-survey`)

## Emre Onayı İçin 5 Satırlık Karar Özeti
1. **Önerilen 2 blok (coğrafi olarak ayrık, ~60 km aralıklı, ikisi de UTM Zone 10N):** Geliştirme (`dev`) için **Offshore of Half Moon Bay** (OFR 2014–1214; dengeli 4 sınıf: %56.5 / %16.2 / %22.6 / %4.8) ve test (`test`) için **Offshore of Santa Cruz** (OFR 2016–1024; tek birleşik 2 m backscatter mozaiği, CC0 1.0 kamu malı, 3 ana sınıf ≥ %3.8).
2. **Toplam indirme boyutu (HTTP HEAD ile doğrulandı, HİÇBİR VERİ İNDİRİLMEDİ):** Çekirdek katmanlar (bathy + backscatter + `SeafloorCharacter`) **413.10 MiB** (Half Moon Bay: 149.82 MiB, Santa Cruz: 263.28 MiB); opsiyonel `Habitat` shapefile eklenirse **416.16 MiB** — blok başına 2 GB sınırının çok altında.
3. **Ortak sınıf şeması (`configs/label_map.yaml`):** 3 doğal substrat sınıfı (`0: soft_sediment`, `1: mixed_substrate`, `2: hard_rock`; `ignore_index: -1` anthropogenic/nodata). `SeafloorCharacter` ham piksel kodu XML'den doğrulanmıştır: `SUBSTRATE = VALUE % 10`.
4. **Başlıca riskler:** (i) `SeafloorCharacter` katmanı batimetri (pürüzlülük) + backscatter üzerinde video-gözetimli ML sınıflandırmasıyla üretilmiştir (Cochrane, 2008) — **döngüsellik riski** taşır; bu yüzden opsiyonel `Habitat` poligon katmanını (+3.06 MiB) birlikte indirmek önerilir. (ii) Half Moon Bay'de 2 sonar backscatter dosyası (Reson 8101 + 7125) M1b'de birleştirilecek; Santa Cruz batimetri/SC katmanları NAD83, diğerleri WGS84 datumundadır (M1b'de tek `EPSG:32610` ızgarasına projekte edilir). (iii) USGS DS 781 dosyalarında SHA256/MD5 yayımlanmamıştır (`sha256: null`, HTTP `Content-Length` doğrulaması kullanılır).
5. **Onay bekleyen kararlar:** Blok çiftinin onayı (veya test için daha dengeli ama 3-sonarlı **Offshore of Bodega Head** alternatifi), `SUBSTRATE 4` (kaba sediment) sınıfının `soft_sediment` ile birleştirilmesi ve `configs/data_manifest.yaml` üzerinden M1b indirme izni.

---

## 1. Özet (AG-00)
- `docs/specs/01-data.md` §1–2 kapsamında **USGS Data Series 781** (*California State Waters Map Series Data Catalog*, https://pubs.usgs.gov/ds/781/) üzerinden **6 aday CSMP bloğu** katalog HTML'leri, FGDC XML metadata dosyaları ve canlı HTTP `HEAD` istekleriyle doğrulandı.
- Hiçbir veri arşivi indirilmedi (`data/` klasörü oluşturulmadı); tüm URL'ler HTTP 200 olarak doğrulandı ve USGS HTML tablolarındaki boyut tutarsızlıkları (ör. Half Moon Bay'de Santa Barbara'dan kopyala-yapıştır boyut hatası) HTTP `Content-Length` ile yakalanıp düzeltildi.
- Spec §2.2 ölçütlerini karşılayan **Offshore of Half Moon Bay (`dev`)** + **Offshore of Santa Cruz (`test`)** çifti için `configs/data_manifest.yaml` ve `configs/label_map.yaml` taslakları oluşturuldu; yedek kaynaklar (NOAA NCEI/BOEM ve IMOS AUV Sirius Tasmania 2008 + Geoscience Australia) değerlendirildi.

---

## 2. USGS CSMP Aday Blokları Envanteri (Spec §2.1)

Tüm değerlendirmeler **12 Aralık 2026** tarihinde doğrudan USGS katalog HTML sayfaları, FGDC XML metadata dosyaları ve arşiv URL'lerine atılan HTTP `HEAD` (veri indirmeden) istekleriyle yapılmıştır. Boyutlar `1 MiB = 1,048,576 bayt` cinsindendir.

> **Önemli ortak teknik bulgu (`DOĞRULANDI`):**
> - **Katman biçimleri:** Tüm 6 blokta batimetri (32-bit float) ve backscatter (8-bit/16-bit/float) **GeoTIFF (.tif + .tfw + XML)** olarak `.zip` içinde yayımlanır (`https://pubs.usgs.gov/ds/781/`).
> - **İki ayrı etiket katmanı mevcuttur:**
>   1. **`SeafloorCharacter`** (2 m GeoTIFF raster + `.tif.vat.dbf` öznitelik tablosu): Tüm 6 blokta piksel `VALUE` değeri `VALUE = SUBSTRATE + depth_offset + slope_offset` formülüyle kodlanmıştır (`Depth Zone 2:+0, 3:+10, 4:+20, 5:+30`; `Slope Class 1:+0, 2:+50, 3:+100, 4:+150`). Dolayısıyla **`SUBSTRATE = VALUE % 10`** (`DOĞRULANDI`, ilgili tüm `SeafloorCharacter_*_metadata.xml` dosyalarındaki `<attrlabl>VALUE</attrlabl>` tanımından).
>   2. **`Habitat`** (*Potential Marine Benthic Habitats*, ESRI poligon shapefile): İlk 5 blokta Greene et al. (2007) şeması (`Hab_Code`, `Hab_Type`, `Ind`, `Ind_ID`, `Sed`, `Mega`, `Mes_Mac`), Monterey'de ise CMECS şeması (`CMECSCODE`, `CMECSDESC`, `PTYPE`) kullanılır. Ancak FGDC XML'lerinde bu alanlar `<udom>` (serbest metin) olarak geçtiğinden kesin benzersiz metin değerleri XML'den okunamamıştır (`DOĞRULANAMADI, M1b'de .dbf okunarak doğrulanacak`).

### 2.1 Aday Blok Karşılaştırma Tablosu (6 Blok)

| Blok Adı | Katalog & Yayın URL | Katmanlar (Bathy / Backscatter / Etiket) | Etiket Türü ve Sınıf Listesi (Metadata'dan Aynen) | Çözünürlük (m) | CRS (XML'den `DOĞRULANDI`) | HTTP HEAD Dosya Boyutları (MiB) | Lisans & Önerilen Atıf Metni |
|---|---|---|---|---|---|---|---|
| **Offshore of Half Moon Bay** *(Önerilen `dev`)* | [Katalog](https://pubs.usgs.gov/ds/781/OffshoreHalfMoonBay/data_catalog_OffshoreHalfMoonBay.html)<br>[OFR 2014–1214](https://pubs.usgs.gov/of/2014/1214/) | Bathy (1 TIFF)<br>Backscatter (2 TIFF: `A_8101`, `B_7125`, ikisi de 0–254)<br>Etiket: `SeafloorCharacter` (TIFF) + `Habitat` (SHP) | **`SeafloorCharacter`** ([XML](https://pubs.usgs.gov/ds/781/OffshoreHalfMoonBay/metadata/SeafloorCharacter_OffshoreHalfMoonBay_metadata.xml), `VALUE` 1–14, `SUBSTRATE` 1–4):<br>`1`: Fine- to medium-grained smooth sediment<br>`2`: Mixed smooth sediment and rock<br>`3`: Rock and boulder, rugose<br>`4`: Medium- to coarse- grained sediment (Mobile Sed Features)<br>**`Habitat`** ([XML](https://pubs.usgs.gov/ds/781/OffshoreHalfMoonBay/metadata/Habitat_OffshoreHalfMoonBay_metadata.xml)): Greene et al. (2007) poligon (`Ind`, `Hab_Type` — `<udom>`, `DOĞRULANAMADI`) | Bathy: 2.0 m<br>BS: 2.0 m<br>SC: 2.0 m<br>Hab: vektör | UTM Zone 10N, **WGS84** (tüm katmanlar; EPSG:32610)<br>BBox: -122.59..-122.41, 37.38..37.54 | Bathy: **111.98**<br>BS-A (8101): **10.73**<br>BS-B (7125): **23.87**<br>SC: **3.24**<br>Hab: **2.69**<br>**Toplam: 152.51 MiB** *(USGS HTML'de hatalı 67.3/15.2/19.1 MB yazıyor; HEAD ile düzeltildi)* | **Lisans (`DOĞRULANDI`):** *"USGS-authored or produced data and information are in the public domain. Please recognize the U.S. Geological Survey (USGS) and California State University, Monterey Bay, Seafloor Mapping Lab (CSUMB). This information is not intended for navigational purposes."*<br>**Atıf:** Cochrane, G.R., Dartnell, P., Greene, H.G., Johnson, S.Y., Golden, N.E., Hartwell, S.R., Dieter, B.E., Manson, M.W., Sliter, R.W., Ross, S.L., Watt, J.T., Endris, C.A., Kvitek, R.G., Phillips, E.L., Erdey, M.D., Chin, J.L., and Bretz, C.K. (G.R. Cochrane and S.A. Cochran, eds.), 2014, California State Waters Map Series—Offshore of Half Moon Bay, California: U.S. Geological Survey Open-File Report 2014–1214, pamphlet 37 p., 10 sheets, scale 1:24,000, https://dx.doi.org/10.3133/ofr20141214. |
| **Offshore of Santa Cruz** *(Önerilen `test`)* | [Katalog](https://cmgds.marine.usgs.gov/data/csmp/OffshoreSantaCruz/data_catalog_OffshoreSantaCruz.html)<br>[DOI](https://doi.org/10.5066/F7TM785G)<br>[OFR 2016–1024](https://doi.org/10.3133/ofr20161024) | Bathy (1 TIFF)<br>Backscatter (**1 tek birleşik TIFF**: `SWATH`, 1–65535)<br>Etiket: `SeafloorCharacter` (TIFF) + `Habitat` (SHP) | **`SeafloorCharacter`** ([XML](https://cmgds.marine.usgs.gov/data/csmp/OffshoreSantaCruz/metadata/SeafloorCharacter_OffshoreSantaCruz_metadata.xml), `VALUE` 1–53, `SUBSTRATE` 1–5):<br>`1`: Fine- to medium-grained smooth sediment<br>`2`: Mixed smooth sediment and rock<br>`3`: Rock and boulder, rugose<br>`4`: Medium- to coarse- grained sediment (Mobile Sed Features)<br>`5`: Hard anthropogenic material<br>**`Habitat`** ([XML](https://cmgds.marine.usgs.gov/data/csmp/OffshoreSantaCruz/metadata/Habitat_OffshoreSantaCruz_metadata.xml)): Greene et al. (2007) poligon (`Ind`, `Hab_Type` — `<udom>`, `DOĞRULANAMADI`) | Bathy: 2.0 m<br>BS: 2.0 m<br>SC: 2.0 m<br>Hab: vektör | UTM Zone 10N:<br>Bathy & SC: **NAD83** (EPSG:26910)<br>BS & Hab: **WGS84** (EPSG:32610)<br>BBox: -122.20..-122.00, 36.84..37.00 | Bathy: **127.19**<br>BS (Swath): **134.63**<br>SC: **1.46**<br>Hab: **0.37**<br>**Toplam: 263.65 MiB** | **Lisans (`DOĞRULANDI`):** *"USGS-authored or produced data and information are in the public domain from the U.S. Government and are freely redistributable with proper metadata and source attribution. These data are marked with a Creative Commons CC0 1.0 Universal License."*<br>**Atıf:** Cochrane, G.R., Dartnell, P., Johnson, S.Y., Erdey, M.D., Golden, N.E., Greene, H.G., Dieter, B.E., Hartwell, S.R., Ritchie, A.C., Finlayson, D.P., Endris, C.A., Watt, J.T., Davenport, C.W., Sliter, R.W., Maier, K.L., and Krigsman, L.M. (G.R. Cochrane and S.A. Cochran, eds.), 2016, California State Waters Map Series—Offshore of Santa Cruz, California: U.S. Geological Survey Open-File Report 2016–1024, pamphlet 40 p., 10 sheets, scale 1:24,000, https://doi.org/10.3133/ofr20161024. |
| **Offshore of Bodega Head** *(Güçlü `test` alternatifi)* | [Katalog](https://pubs.usgs.gov/ds/781/OffshoreBodegaHead/data_catalog_OffshoreBodegaHead.html)<br>[OFR 2015–1140](https://doi.org/10.3133/ofr20151140) | Bathy (1 TIFF)<br>Backscatter (3 TIFF: `A_8101`, `B_7125`, `C_Swath`)<br>Etiket: `SeafloorCharacter` (TIFF) + `Habitat` (SHP) | **`SeafloorCharacter`** ([XML](https://pubs.usgs.gov/ds/781/OffshoreBodegaHead/metadata/SeafloorCharacter_OffshoreBodegaHead_metadata.xml), `VALUE` 1–63, `SUBSTRATE` 1–4):<br>`1`: Fine- to medium-grained smooth sediment<br>`2`: Mixed smooth sediment and rock<br>`3`: Rock and boulder, rugose<br>`4`: Medium- to coarse- grained sediment (Mobile Sed Features)<br>**`Habitat`** ([XML](https://pubs.usgs.gov/ds/781/OffshoreBodegaHead/metadata/Habitat_OffshoreBodegaHead_metadata.xml)): Greene et al. (2007) poligon (`Ind`, `Hab_Type`) | Bathy: 2.0 m<br>BS: 2.0 m<br>SC: 2.0 m<br>Hab: vektör | UTM Zone 10N:<br>Bathy: **NAD83**<br>BS, SC, Hab: **WGS84**<br>BBox: -123.17..-122.97, 38.25..38.41 | Bathy: **48.21**<br>BS-A (8101): **41.73**<br>BS-B (7125): **1.61**<br>BS-C (Swath): **10.81**<br>SC: **2.08**<br>Hab: **0.60**<br>**Toplam: 105.04 MiB** | **Lisans (`DOĞRULANDI`):** *"USGS-authored or produced data and information are in the public domain from the U.S. Government and are freely redistributable with proper metadata and source attribution."*<br>**Atıf:** Johnson, S.Y., Dartnell, P., Golden, N.E., Hartwell, S.R., Erdey, M.D., Greene, H.G., Cochrane, G.R., Kvitek, R.G., Manson, M.W., Endris, C.A., Dieter, B.E., Watt, J.T., Krigsman, L.M., Sliter, R.W., Lowe, E.N., and Chin, J.L. (S.Y. Johnson and S.A. Cochran, eds.), 2015, California State Waters Map Series—Offshore of Bodega Head, California: U.S. Geological Survey Open-File Report 2015–1140, https://doi.org/10.3133/ofr20151140. |
| **Offshore of Refugio Beach** | [Katalog](https://pubs.usgs.gov/ds/781/OffshoreRefugioBeach/data_catalog_OffshoreRefugioBeach.html)<br>[SIM 3319](https://pubs.usgs.gov/sim/3319/) | Bathy (1 TIFF)<br>Backscatter (**1 tek birleşik TIFF**, 0–65535)<br>Etiket: `SeafloorCharacter` (TIFF) + `Habitat` (SHP) | **`SeafloorCharacter`** ([XML](https://pubs.usgs.gov/ds/781/OffshoreRefugioBeach/metadata/SeafloorCharacter_OffshoreRefugioBeach_metadata.xml), `VALUE` 1–74, `RDOM SUBSTRATE` 1–4; özet "5 sınıf", `VALUE` tanımı "6 sınıf" çelişkisi var):<br>`1`: Fine- to medium-grained smooth sediment<br>`2`: Mixed smooth sediment and rock<br>`3`: Rock and boulder, rugose<br>`4`: **Rugged anthropogenic features** *(DİKKAT: kod 4 anlamı farklı!)*<br>(`5`: Smooth anthropogenic; `6`: Medium- to coarse-grained sediment)<br>**`Habitat`** ([XML](https://pubs.usgs.gov/ds/781/OffshoreRefugioBeach/metadata/Habitat_OffshoreRefugioBeach_metadata.xml)): Greene et al. (2007) poligon | Bathy: 2.0 m<br>BS: 2.0 m<br>SC: 2.0 m<br>Hab: vektör | UTM Zone 10N, **WGS84** (tüm katmanlar; EPSG:32610)<br>BBox: -120.19..-119.99, 34.38..34.55 | Bathy: **123.26**<br>BS: **142.53**<br>SC: **0.48**<br>Hab: **0.16**<br>**Toplam: 266.43 MiB** | **Lisans (`DOĞRULANDI`):** USGS DS 781 / SIM 3319 kamu malı; XML `accconst`: `None`, `useconst`: *"This information is not intended for navigational purposes. Read and fully comprehend the metadata prior to data use."*<br>**Atıf:** Johnson, S.Y., Dartnell, P., Cochrane, G.R., Golden, N.E., Phillips, E.L., Ritchie, A.C., Krigsman, L.M., Dieter, B.E., Conrad, J.E., Greene, H.G., Seitz, G.G., Endris, C.A., Sliter, R.W., Wong, F.L., Erdey, M.D., Gutierrez, C.I., Yoklavich, M.M., East, A.E., and Hart, P.E. (S.Y. Johnson and S.A. Cochran, eds.), 2015, California State Waters Map Series—Offshore of Refugio Beach, California: U.S. Geological Survey Scientific Investigations Map 3319, pamphlet 42 p., 11 sheets, scale 1:24,000, https://dx.doi.org/10.3133/sim3319. |
| **Offshore of Santa Barbara** | [Katalog](https://pubs.usgs.gov/ds/781/OffshoreSantaBarbara/data_catalog_OffshoreSantaBarbara.html)<br>[SIM 3281](https://pubs.usgs.gov/sim/3281/) | Bathy (1 TIFF)<br>Backscatter (2 TIFF: `A_CSUMB` [0–254] & `B_USGS` **[0–1.69]**, farklı ölçek!)<br>Etiket: `SeafloorCharacter` (TIFF) + `Habitat` (SHP) | **`SeafloorCharacter`** ([XML](https://pubs.usgs.gov/ds/781/OffshoreSantaBarbara/metadata/SeafloorCharacter_OffshoreSantaBarbara_metadata.xml), `VALUE` 1–15, `SUBSTRATE` 1–6):<br>`1`: Fine- to medium-grained smooth sediment<br>`2`: Mixed smooth sediment and rock<br>`3`: Rock and boulder, rugose<br>`4`: Rugged anthropogenic feature<br>`5`: Smooth, hard anthropogenic feature<br>`6`: Medium- to coarse-grained sediment (Scour Depression)<br>**`Habitat`** ([XML](https://pubs.usgs.gov/ds/781/OffshoreSantaBarbara/metadata/Habitat_OffshoreSantaBarbara_metadata.xml)): Greene et al. (2007) poligon | Bathy: 2.0 m<br>BS: 2.0 m<br>SC: 2.0 m<br>Hab: vektör | UTM Zone 11N:<br>Bathy: **NAD83** (EPSG:26911)<br>BS, SC, Hab: **WGS84** (EPSG:32611)<br>BBox: -119.81..-119.62, 34.32..34.49 | Bathy: **67.34**<br>BS-A (CSUMB): **15.16**<br>BS-B (USGS): **19.14**<br>SC: **0.59**<br>Hab: **0.29**<br>**Toplam: 102.52 MiB** | **Lisans (`DOĞRULANDI`):** *"USGS-authored or produced data and information are in the public domain. Please recognize the U.S. Geological Survey (USGS); California State University, Monterey Bay, Seafloor Mapping Lab (CSUMB); and the U.S. Army Corps of Engineers (USACE) / BOEM."*<br>**Atıf:** Johnson, S.Y., Dartnell, P., Cochrane, G.R., Golden, N.E., Phillips, E.L., Ritchie, A.C., Greene, H.G., Krigsman, L.M., Kvitek, R.G., Dieter, B.E., Endris, C.A., Seitz, G.G., Sliter, R.W., Erdey, M.E., Gutierrez, C.I., Wong, F.L., Yoklavich, M.M., Draut, A.E., Hart, P.E., and Conrad, J.E. (S.Y. Johnson and S.A. Cochran, eds.), 2013, California State Waters Map Series—Offshore of Santa Barbara, California: U.S. Geological Survey Scientific Investigations Map 3281, 45 p., 11 sheets, scale 1:24,000, https://dx.doi.org/10.3133/sim3281. |
| **Offshore of Monterey** | [Katalog](https://cmgds.marine.usgs.gov/data/csmp/OffshoreMonterey/data_catalog_OffshoreMonterey.html)<br>[DOI](https://doi.org/10.5066/F70Z71C8)<br>[OFR 2016–1110](https://doi.org/10.3133/ofr20161110) | Bathy (2 TIFF: 2 m sığ & 5 m derin)<br>Backscatter (**4 TIFF**: `Swath`, `7125`, `8101` [2 m] + `5m` [-60..-9 dB])<br>Etiket: `SeafloorCharacter` (2 m & 5 m TIFF) + `Habitat` (SHP, **CMECS**) | **`SeafloorCharacter`** ([XML 2m](https://cmgds.marine.usgs.gov/data/csmp/OffshoreMonterey/metadata/SeafloorCharacter_2m_OffshoreMonterey_metadata.xml), `VALUE` 1–123, `SUBSTRATE` 1–4):<br>`1`: Fine- to medium-grained smooth sediment<br>`2`: Mixed smooth sediment and rock<br>`3`: Rock and boulder, rugose<br>`4`: Medium- to coarse- grained sediment (in scour depressions)<br>**`Habitat`** ([XML](https://cmgds.marine.usgs.gov/data/csmp/OffshoreMonterey/metadata/Habitat_OffshoreMonterey_metadata.xml)): **CMECS** poligon (`CMECSCODE`, `CMECSDESC`, `PTYPE`) — diğer 5 bloktaki Greene şemasından **farklı**! | 2.0 m (sığ, ≤90 m)<br>5.0 m (derin kanyon) | UTM Zone 10N:<br>Bathy & SC: **NAD83**<br>BS & Hab: **WGS84**<br>BBox: -122.06..-121.81, 36.53..36.69 | Bathy 2m: **213.06**, 5m: **29.92**<br>BS 2m (3 dosya): **26.48**, 5m: **5.67**<br>SC 2m+5m: **2.52**<br>Hab: **0.92**<br>**Toplam: 278.57 MiB** | **Lisans (`DOĞRULANDI`):** *"USGS-authored or produced data and information are in the public domain. These data are marked with a Creative Commons CC0 1.0 Universal License. Acknowledge the U.S. Geological Survey, CSUMB, and MBARI."*<br>**Atıf:** Johnson, S.Y., Dartnell, P., Hartwell, S.R., Cochrane, G.R., Golden, N.E., Watt, J.T., Davenport, C.W., Kvitek, R.G., Erdey, M.D., Krigsman, L.M., Sliter, R.W., and Maier, K.L. (S.Y. Johnson and S.A. Cochran, eds.), 2016, California State Waters Map Series—Offshore of Monterey, California: U.S. Geological Survey Open-File Report 2016–1110, pamphlet 44 p., 10 sheets, scale 1:24,000, https://doi.org/10.3133/ofr20161110. |

*(Not: Ek olarak `Offshore of Carpinteria`, `Offshore of San Gregorio`, `Offshore of Coal Oil Point`, `Offshore of Point Reyes`, `Offshore of Scott Creek` ve `Offshore of Pacifica` katalog HTML'leri de taranmıştır; tamamı 2–3 parçalı backscatter içerdiği veya Santa Barbara / Half Moon Bay'e komşu olduğu için yukarıdaki 6 blok ana değerlendirmeye alınmıştır.)*

---

## 3. Önerilen 2 Blok ve Gerekçe (Spec §2.2)

### 3.1 Önerilen Çift: `Offshore of Half Moon Bay` (`dev`) + `Offshore of Santa Cruz` (`test`)

| Ölçüt (Spec §2.2) | `Offshore of Half Moon Bay` (`dev`) | `Offshore of Santa Cruz` (`test`) | Durum |
|---|---|---|---|
| **Üç katmanın üçü de var** | Bathy (2 m), Backscatter (`A_8101` + `B_7125`, 2 m), `SeafloorCharacter` (2 m) + `Habitat` (SHP) | Bathy (2 m), Backscatter (tek `SWATH`, 2 m), `SeafloorCharacter` (2 m) + `Habitat` (SHP) | `DOĞRULANDI` |
| **Coğrafi olarak ayrık** | Lat 37.38°–37.54°N, Lon -122.59°..-122.41°W (San Mateo kıyısı) | Lat 36.84°–37.00°N, Lon -122.20°..-122.00°W (Kuzey Monterey Körfezi) — **~55–65 km güneyde**, arada 3 tam blok (*San Gregorio, Pigeon Point, Scott Creek*) | `DOĞRULANDI` |
| **Etiket sınıfları ortak** | `SeafloorCharacter SUBSTRATE` 1–4 (birebir aynı kod anlamları) + Greene et al. (2007) `Habitat` | `SeafloorCharacter SUBSTRATE` 1–4 (+ `<%0.1` kod 5 anthropogenic, hariç tutulur) + Greene et al. (2007) `Habitat` | `DOĞRULANDI` |
| **Blok başına indirme < 2 GB** | **149.82 MiB** (çekirdek) / **152.51 MiB** (`Habitat` dahil) | **263.28 MiB** (çekirdek) / **263.65 MiB** (`Habitat` dahil) | `DOĞRULANDI` |
| **≥ 3 sınıf ve her sınıf ≥ %3 alan** | **OFR 2014–1214 Sheet 5 (`DOĞRULANDI`):**<br>• Class 1 (Smooth sed): **%56.5** (71.6 km²)<br>• Class 2 (Mixed sed & rock): **%16.2** (20.5 km²)<br>• Class 3 (Rock & boulder): **%22.6** (28.6 km²)<br>• Class 4 (Coarse sed): **%4.8** (6.0 km²) | **OFR 2016–1024 Sheet 5 (`DOĞRULANDI`, kesin kesişim oranı M1b'de ölçülecek):**<br>• Class 1 (Smooth sed): **~%89.5** (127.9–134 km²)<br>• Class 2 (Mixed sed & rock): **%5.5** (8.3 km²; bir özette %3.9)<br>• Class 3 (Rock & boulder): **%3.8** (5.7 km²; Sheet 7 Habitat sert kaya %8.2 / 12.3 km²)<br>• Class 4 (Coarse sed): **%1.1** (1.6 km²) → 3-sınıf şemasında Class 1'e birleştirilir<br>• Class 5 (Anthropogenic): **<%0.1** → `ignore` | `DOĞRULANDI` *(kesin `valid` piksel oranları M1b'de ölçülecek)* |

**Neden bu ikili?**
1. **Geliştirme (`dev`) bloğunda sınıf dengesi kritik:** Half Moon Bay'de 4 sınıfın tamamı %4.8–%56.5 aralığındadır; 1000 m × 1000 m mekânsal blok bölmesinde (Spec §4) her kümenin (train/val/test) kaya, karışık ve yumuşak sınıfları sağlıklı biçimde içermesi güvenceye alınır.
2. **Test (`test`) bloğunda temiz ve zorlu genelleme:** Santa Cruz tek birleşik 2 m SWATHplus backscatter dosyasına sahiptir (blok içi sonar dikişi yoktur), CC0 1.0 kamu malıdır ve hem coğrafi kaymayı (~60 km) hem de sonar sensör kaymasını (Reson 8101/7125 → SWATHplus; blok içi robust medyan/IQR normalizasyonuyla) gerçekçi biçimde sınar.
3. **Diğer adaylar neden seçilmedi?**
   - **Offshore of Refugio Beach & Santa Barbara:** Sınıf alan oranları metadata/yayın özetlerinden **doğrulanamadı** (`DOĞRULANAMADI, M1b'de ölçülecek`) ve Santa Barbara Kanalı şelfi ağırlıklı yumuşak sedimenttir; ayrıca `SUBSTRATE 4` kodu bu iki blokta *Rugged anthropogenic* anlamına gelirken Santa Barbara'da `BackscatterB_USGS` [0–1.69] ile `BackscatterA_CSUMB` [0–254] farklı ölçektedir.
   - **Offshore of Monterey:** 4 ayrı backscatter dosyası (2 m + 5 m karma) vardır ve `Habitat` shapefile'ı diğer bloklardaki Greene şeması yerine CMECS kullanır.
   - **Güçlü alternatif — `Offshore of Bodega Head` (`test` yedeği):** OFR 2015–1140 Tablo 1'den `DOĞRULANDI`: Class 1 **%69.3** (96.2 km²), Class 2 **%13.5** (18.7 km²), Class 3 **%15.2** (21.2 km²), toplam boyut **105.04 MiB**, Half Moon Bay'den ~90 km kuzeyde. Tek dezavantajı 3 ayrı sonar backscatter dosyası (8101, 7125, Swath) gerektirmesidir. Emre test bloğunda daha yüksek kaya/karışık oranı isterse Santa Cruz yerine Bodega Head kolayca seçilebilir.

---

## 4. İndirme Listesi (Spec §2.3)

Tam manifest taslağı [`configs/data_manifest.yaml`](../../configs/data_manifest.yaml) dosyasına yazılmıştır. Tüm URL'ler HTTP `HEAD` ile `200 OK` olarak doğrulanmıştır; **hiçbir dosya indirilmemiştir**.

| Blok (`role`) | Katman | Dosya Adı | Tam URL | Boyut (MiB, `HEAD`) | Bayt (`Content-Length`) | SHA256 / MD5 |
|---|---|---|---|---:|---:|---|
| `offshore_half_moon_bay` (`dev`) | `bathy` | `Bathymetry_OffshoreHalfMoonBay.zip` | https://pubs.usgs.gov/ds/781/OffshoreHalfMoonBay/data/Bathymetry_OffshoreHalfMoonBay.zip | 111.98 | 117,417,285 | `null` *(yayımlanmamış)* |
| `offshore_half_moon_bay` (`dev`) | `backscatter` | `BackscatterA_8101_OffshoreHalfMoonBay.zip` | https://pubs.usgs.gov/ds/781/OffshoreHalfMoonBay/data/BackscatterA_8101_OffshoreHalfMoonBay.zip | 10.73 | 11,249,794 | `null` |
| `offshore_half_moon_bay` (`dev`) | `backscatter` | `BackscatterB_7125_OffshoreHalfMoonBay.zip` | https://pubs.usgs.gov/ds/781/OffshoreHalfMoonBay/data/BackscatterB_7125_OffshoreHalfMoonBay.zip | 23.87 | 25,032,372 | `null` |
| `offshore_half_moon_bay` (`dev`) | `label` | `SeafloorCharacter_OffshoreHalfMoonBay.zip` | https://pubs.usgs.gov/ds/781/OffshoreHalfMoonBay/data/SeafloorCharacter_OffshoreHalfMoonBay.zip | 3.24 | 3,393,850 | `null` |
| `offshore_half_moon_bay` (`dev`) *(opsiyonel)* | `label` | `Habitat_OffshoreHalfMoonBay.zip` | https://pubs.usgs.gov/ds/781/OffshoreHalfMoonBay/data/Habitat_OffshoreHalfMoonBay.zip | 2.69 | 2,815,790 | `null` |
| `offshore_santa_cruz` (`test`) | `bathy` | `Bathymetry_OffshoreSantaCruz.zip` | https://cmgds.marine.usgs.gov/data/csmp/OffshoreSantaCruz/data/Bathymetry_OffshoreSantaCruz.zip | 127.19 | 133,369,514 | `null` |
| `offshore_santa_cruz` (`test`) | `backscatter` | `Backscatter_Swath_OffshoreSantaCruz.zip` | https://cmgds.marine.usgs.gov/data/csmp/OffshoreSantaCruz/data/Backscatter_Swath_OffshoreSantaCruz.zip | 134.63 | 141,168,901 | `null` |
| `offshore_santa_cruz` (`test`) | `label` | `SeafloorCharacter_OffshoreSantaCruz.zip` | https://cmgds.marine.usgs.gov/data/csmp/OffshoreSantaCruz/data/SeafloorCharacter_OffshoreSantaCruz.zip | 1.46 | 1,535,487 | `null` |
| `offshore_santa_cruz` (`test`) *(opsiyonel)* | `label` | `Habitat_OffshoreSantaCruz.zip` | https://cmgds.marine.usgs.gov/data/csmp/OffshoreSantaCruz/data/Habitat_OffshoreSantaCruz.zip | 0.37 | 383,877 | `null` |

- **Blok toplamları:** Half Moon Bay = **149.82 MiB** (çekirdek) / **152.51 MiB** (`Habitat` dahil); Santa Cruz = **263.28 MiB** (çekirdek) / **263.65 MiB** (`Habitat` dahil).
- **Genel toplam:** **413.10 MiB** (çekirdek) / **416.16 MiB** (`Habitat` dahil) — her blok 2,048 MiB sınırının <%13'ündedir.

---

## 5. Ortak Sınıf Şeması ve Belirsiz Eşlemeler (Spec §2.4)

Taslak eşleme [`configs/label_map.yaml`](../../configs/label_map.yaml) dosyasına yazılmıştır.

| Ortak ID | Sınıf Adı | Half Moon Bay (`SUBSTRATE = VALUE % 10`) | Santa Cruz (`SUBSTRATE = VALUE % 10`) | Tahmini Alan Oranı (HMB / SCZ) |
|---:|---|---|---|---|
| `0` | `soft_sediment` | `1` (Fine–med smooth sed) + `4` (Med–coarse sed) | `1` (Fine–med smooth sed) + `4` (Med–coarse sed) | %61.3 / ~%90.6 |
| `1` | `mixed_substrate` | `2` (Mixed smooth sediment and rock) | `2` (Mixed smooth sediment and rock) | %16.2 / %5.5 |
| `2` | `hard_rock` | `3` (Rock and boulder, rugose) | `3` (Rock and boulder, rugose) | %22.6 / %3.8 |
| `-1` | `ignore` | `0` / nodata | `0` / nodata, `5` (Hard anthropogenic, <%0.1) | — / <%0.1 |

### Belirsiz Eşlemeler
1. **`SUBSTRATE 4` (`Medium- to coarse-grained sediment`, kaba sediment / kum dalgaları / aşınma çukurları):**
   - Fiziksel/jeolojik olarak gevşek sedimenttir (`soft_sediment` ile birleştirildi), **ancak** akustik olarak *çok yüksek backscatter, düşük pürüzlülük* özelliği taşır — bu açıdan `SUBSTRATE 2` (*Mixed smooth sediment and rock*) ile akustik imzası çakışır.
   - Ayrı bir 4. sınıf olarak tutulursa Half Moon Bay'de %4.8 ile şartı sağlar, ancak Santa Cruz'da **%1.1** olduğu için Spec §2.2'deki `≥ %3` şartını ihlal eder.
2. **`SUBSTRATE 5` (`Hard anthropogenic material`, Santa Cruz'da <%0.1):** Half Moon Bay'de hiç bulunmadığı ve Santa Cruz'da ihmal edilebilir alan kapladığı için `-1` (`ignore`) olarak dışlanmıştır.
3. **`Habitat` shapefile (`Ind` alanı) yedek eşlemesi (`DOĞRULANAMADI`):** FGDC XML `Ind` alanını `<udom>` olarak verdiğinden kesin metin dizeleri (`Soft`, `Mixed`, `Hard` vb.) M1b'de `.dbf` dosyası okununca kesinleştirilecektir.

---

## 6. Yedek Kaynak Değerlendirmesi (Spec §2, Adım 5)

USGS CSMP tüm kabul ölçütlerini fazlasıyla karşıladığı için aşağıdakiler yalnızca yedek/ileri aşama değerlendirmesidir:

1. **NOAA NCEI Multibeam Bathymetry/Backscatter + NOAA/BOEM Substrat Haritaları**
   - **URL'ler (`HEAD 200 OK` doğrulandı):** [NCEI Seafloor Mapping](https://www.ncei.noaa.gov/products/seafloor-mapping), [NCEI Bathymetric Data Viewer](https://www.ncei.noaa.gov/maps/bathymetry/), [MarineCadastre (NOAA/BOEM)](https://hub.marinecadastre.gov/), [usSEABED Data.gov](https://catalog.data.gov/dataset/usseabed-offshore-surficial-sediment-database-for-samples-collected-within-the-united-states-exc).
   - **Erişim & Lisans:** Açık erişim, ABD federal kamu malı (`DOĞRULANDI`).
   - **Etiket & Boyut:** NCEI multibeam arşivi seyir (cruise) bazlı ham/ızgaralanmış batimetri ve kısmi backscatter sunar (seçili alanlarda yüzlerce MB – onlarca GB); ancak tek bir blokta önceden hizalanmış yoğun habitat/substrat rasterı yoktur — usSEABED noktasal dip örnekleridir, BOEM/MarineCadastre substrat poligonları ise bölgeye göre dağınık ve farklı şemalardadır. Bu nedenle CSMP kadar hazır ve tutarlı değildir.

2. **IMOS AUV *Sirius* Tasmania 2008 + Geoscience Australia Multibeam (Shields et al., 2020)**
   - **URL'ler (`HEAD 200 OK` doğrulandı):** [IMOS](https://imos.org.au/), [AODN Portal](https://portal.aodn.org.au/), [SQUIDLE+](https://squidle.org/), [Shields et al. 2020 (arXiv:2006.11453)](https://arxiv.org/abs/2006.11453). *(Not: `https://www.ausseabed.gov.au/` HTTP 403 döndü; tarayıcı/API doğrulaması gerekir, `DOĞRULANAMADI`.)*
   - **Erişim & Lisans:** Açık erişim; IMOS/AODN ve Geoscience Australia verileri Creative Commons Attribution (**CC BY 4.0**) ile yayımlanır (`DOĞRULANDI`).
   - **Etiket & Boyut:** AUV *Sirius* Ekim 2008 Tasman Yarımadası dalışları georeferanslı stereo görüntüler ve SQUIDLE+ üzerinde uzman-etiketli foto-kuadratlar içerir (gerçek yerinde gözlem — USGS'nin aksine vekil etiket değil). Ancak etiketler yalnızca dar AUV izleri boyunca seyrektir (tam alan habitat haritası yoktur), ham görüntü arşivi çok büyüktür ve Geoscience Australia multibeam (EM3002) ile manuel eşleme gerektirir; ROADMAP'te belirtildiği gibi yalnızca ileri aşama için uygundur.

---

## 7. `docs/specs/01-data.md` "Kaynaklar" Tablosu İçin Önerilen Satırlar (Adım 6)

*(Kural gereği `docs/specs/01-data.md` değiştirilmemiştir; onay sonrası "Kaynaklar" tablosuna aşağıdaki satırlar eklenebilir.)*

```markdown
| Kaynak | Lisans | Atıf |
|---|---|---|
| USGS Data Series 781 (CSMP Data Catalog) — https://pubs.usgs.gov/ds/781/ | Public Domain (U.S. Government / USGS) | Golden, N.E., and Cochrane, G.R., compilers, 2013, California State Waters Map Series Data Catalog: U.S. Geological Survey Data Series 781, https://doi.org/10.3133/ds781. |
| USGS CSMP — Offshore of Half Moon Bay (`dev`) — https://pubs.usgs.gov/ds/781/OffshoreHalfMoonBay/data_catalog_OffshoreHalfMoonBay.html | Public Domain (USGS; acknowledge USGS & CSUMB Seafloor Mapping Lab) | Cochrane, G.R., Dartnell, P., Greene, H.G., Johnson, S.Y., Golden, N.E., Hartwell, S.R., Dieter, B.E., Manson, M.W., Sliter, R.W., Ross, S.L., Watt, J.T., Endris, C.A., Kvitek, R.G., Phillips, E.L., Erdey, M.D., Chin, J.L., and Bretz, C.K. (G.R. Cochrane and S.A. Cochran, eds.), 2014, California State Waters Map Series—Offshore of Half Moon Bay, California: U.S. Geological Survey Open-File Report 2014–1214, pamphlet 37 p., 10 sheets, scale 1:24,000, https://dx.doi.org/10.3133/ofr20141214. |
| USGS CSMP — Offshore of Santa Cruz (`test`) — https://doi.org/10.5066/F7TM785G | Public Domain / CC0 1.0 Universal (acknowledge USGS & MLML Center for Habitat Studies) | Cochrane, G.R., Dartnell, P., Johnson, S.Y., Erdey, M.D., Golden, N.E., Greene, H.G., Dieter, B.E., Hartwell, S.R., Ritchie, A.C., Finlayson, D.P., Endris, C.A., Watt, J.T., Davenport, C.W., Sliter, R.W., Maier, K.L., and Krigsman, L.M. (G.R. Cochrane and S.A. Cochran, eds.), 2016, California State Waters Map Series—Offshore of Santa Cruz, California: U.S. Geological Survey Open-File Report 2016–1024, pamphlet 40 p., 10 sheets, scale 1:24,000, https://doi.org/10.3133/ofr20161024. |
```

---

## 8. Değiştirilen / Eklenen Dosyalar (AG-00 #2)

*(Commit öncesi durum; commit sonrası `git diff --stat main...HEAD` ile güncellenecektir.)*
- `configs/data_manifest.yaml` (yeni — taslak indirme manifesti)
- `configs/label_map.yaml` (yeni — taslak ortak sınıf eşleme tablosu)
- `docs/reports/antigravity-m1a-data-survey.md` (yeni — bu rapor)

---

## 9. Test ve Doğrulama Tablosu (AG-00 #3)

| ID | Durum | Ölçülen | Beklenen | Tolerans |
|---|---|---|---|---|
| M1a-1 (≥4 USGS bloğu doğrulandı) | PASS | 6 blok (HTML + FGDC XML + HTTP HEAD) | ≥ 4 blok | — |
| M1a-2 (Manifest URL canlılık & boyut) | PASS | 9/9 dosya HTTP `200 OK`; HMB 152.51 MiB, SCZ 263.65 MiB | HTTP `200 OK`, blok başına < 2048 MiB | 0 |
| M1a-3 (YAML geçerliliği, M0 `load_config`) | PASS | `data_manifest.yaml` ve `label_map.yaml` hatasız yüklendi; iki blok da `{0,1,2}` eşliyor | Geçerli YAML + eksiksiz şema | — |
| M1a-4 (İndirme yapılmadı) | PASS | `data/` klasörü yok (`Path('data').exists() == False`) | `False` | — |
| M0 regresyon (`pytest` + `ruff`) | PASS | 19 passed in 4.32s; `All checks passed!` | Tüm testler yeşil, 0 lint hatası | — |

---

## 10. Komut Çıktıları (AG-00 #4)

```text
> uv run ruff check .
All checks passed!

> uv run pytest -q
...................                                                      [100%]
19 passed in 4.32s

> uv run python verify_yaml.py
BLOCK offshore_half_moon_bay (dev): core=149.82 MiB, opt=2.69 MiB, sum=152.51 MiB
BLOCK offshore_santa_cruz (test): core=263.28 MiB, opt=0.37 MiB, sum=263.65 MiB
TOTAL: core=413.10 MiB, with_opt=416.16 MiB
ALL MANIFEST & LABEL_MAP CHECKS PASSED, data/ DOES NOT EXIST
```

---

## 11. AÇIK SORULAR / Varsayımlar (AG-00 #5)

1. **AÇIK SORU #1 — Etiket kaynağı ve döngüsellik (`SeafloorCharacter` vs `Habitat`):**
   - `SeafloorCharacter` (2 m TIFF), Cochrane (2008) yöntemiyle *batimetri pürüzlülüğü + backscatter üzerinde video-gözetimli maksimum olabilirlik sınıflandırmasıyla* üretilmiştir. Bu yüzden M3 sınıflandırıcısının akustik girdilerden `SeafloorCharacter` tahmin etmesi kısmen önceki bir akustik sınıflandırıcıyı yeniden öğrenme (**döngüsellik**) riski taşır.
   - `Habitat` poligon shapefile'ı (Greene et al., 2007) ise jeologların video, jeoloji ve akustik veriyi birlikte yorumlayarak sayısallaştırdığı poligonlardır (`Ind`: Soft / Mixed / Hard), ancak daha kaba poligon sınırlarına sahiptir ve kesin `.dbf` değerleri henüz doğrulanmamıştır.
   - **Öneri:** Toplam yalnızca +3.06 MiB eklediği için M1b'de her iki katmanı da indirip ana deneyde hangisinin kullanılacağına (veya `Habitat` ile çapraz doğrulama yapılıp yapılmayacağına) Emre karar versin.
2. **AÇIK SORU #2 — `SUBSTRATE 4` (`Medium- to coarse-grained sediment`) eşlemesi:**
   - Taslak `configs/label_map.yaml` içinde `4 → 0 (soft_sediment)` eşlendi (fiziksel olarak gevşek sediment, iki blokta tüm sınıflar ≥ %3.8).
   - Alternatifler: (a) akustik benzerlik nedeniyle `4 → 1 (mixed_substrate)`, veya (b) 4. ayrı sınıf (`coarse_sediment`) olarak tutmak (ancak Santa Cruz'da %1.1 olup Spec §2.2 `%3` sınırının altında kalır).
3. **AÇIK SORU #3 — Test bloğu seçimi (`Offshore of Santa Cruz` vs `Offshore of Bodega Head`):**
   - **Santa Cruz** tek birleşik backscatter dosyasına sahiptir (blok içi sonar ek yeri yok) ancak ~%89.5 yumuşak sediment ağırlıklıdır (Class 2 %5.5, Class 3 %3.8).
   - **Bodega Head** daha dengeli sınıflara sahiptir (%69.3 / %13.5 / %15.2) ve daha küçüktür (105 MiB), ancak 3 ayrı sonar backscatter dosyası (8101, 7125, Swath) birleştirmesi gerektirir. Hangisi tercih edilmeli?
4. **AÇIK SORU #4 — Half Moon Bay 2 backscatter dosyasının M1b'de birleştirilmesi:**
   - `BackscatterA_8101` ve `BackscatterB_7125` farklı sonar sistemleridir (ikisi de 0–254). M1b'de her sonar dosyasının ayrı robust (medyan/IQR) normalize edilip sonra birleştirilmesi mi, yoksa tek blok normalizasyonu mu tercih edilsin? (Önerimiz: çakışma bölgesini M1b'de kontrol edip sensör bazlı robust normalizasyon + valid-maske birleştirme.)
5. **AÇIK SORU #5 — Sınıf ID tabanı (`0, 1, 2` vs `1, 2, 3`) ve `ignore_index`:**
   - Spec §2.4 örneği `1, 2, 3` yazmaktadır; `configs/label_map.yaml` PyTorch `CrossEntropyLoss` uyumu için `0, 1, 2` ve `ignore_index: -1` kullandı. M1b GeoTIFF etiket dosyasında nodata olarak `255` (`uint8`) mi yoksa `-1` (`int16`) mi kaydedilsin?

---

## 12. Bir Sonraki Adım Önerisi (AG-00 #6)
1. Emre'nin 5 satırlık karar özetini ve Açık Sorular #1–#5'i onaylaması (ve `docs/specs/01-data.md` "Kaynaklar" tablosunun güncellenmesi).
2. Onay ardından `antigravity/m1a-data-survey` branch'inin `main`'e merge edilmesi ve **M1b** (`scripts/download.py`, `src/benthic/data/align.py`, `tiles.py`, `split.py`) modülüne geçilmesi: indirilen arşivlerin `Content-Length` + yerel SHA256 doğrulaması, `EPSG:32610` 5 m ızgarasına hizalanması (NAD83→WGS84 dahil), `.tif.vat.dbf` ile `SUBSTRATE = VALUE % 10` doğrulaması ve gerçek piksel bazlı sınıf oranlarının ölçülmesi.

---

## Claude Code denetimi ve Emre kararları (2026-12-12)

- Dal kapsamı temiz; boyutlar HTTP HEAD ile, `SUBSTRATE = VALUE % 10` kuralı Half Moon Bay ve Bodega Head metadata'sından ayrıca doğrulandı.
- **Döngüsellik:** `SeafloorCharacter`, pürüzlülük + backscatter üzerinde video-güdümlü sınıflandırmanın çıktısıdır; etiket girdilerden türetilmiştir. README'de açıkça yazılacak, M3'te "yalnızca batimetri" varyantı raporlanacak.
- **Kararlar (Emre onayı):**
  1. Test bloğu **Offshore of Bodega Head** (Santa Cruz yerine; kaya oranı %3.8'e karşı ~%15).
  2. SUBSTRATE 4 → sınıf 1; sınıflar akustik imzaya göre adlandırıldı (`smooth_low_bs`, `smooth_high_bs`, `rugose`).
  3. `Habitat` poligonları indirilecek (çapraz kontrol).
  4. Diskte etiket `uint8`, nodata 255; yükleyici 255 → -1.
- **Ek bulgu:** İki blok için de DS 781 **video gözlem noktaları** var (`f307nc`, `l908nc`; `MAJOR_GEO` Wentworth sınıfları). Bağımsız yerinde doğrulama için manifeste eklendi.
- Güncel toplam indirme: **257.96 MiB**.
