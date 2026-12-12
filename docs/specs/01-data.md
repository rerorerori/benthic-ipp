# M1 — Veri

## 1. Amaç
Aynı ızgarada hizalanmış üç katman:
1. **Batimetri** (m, multibeam),
2. **Backscatter** (dB ya da göreli şiddet, multibeam veya side-scan mozaiği),
3. **Habitat / substrat etiketi** (sınıf rasterı; vektörse rasterleştirilir).

En az **iki coğrafi olarak ayrık bölge**: biri geliştirme (eğitim/doğrulama), biri yalnızca son test (genelleme).

## 2. M1a — Veri keşfi (İNDİRME YOK)
Aday kaynak: **USGS California State Waters Map Series** (California Seafloor Mapping Program, CSMP).
Her blok için USGS genellikle şunları yayımlar: batimetri ve backscatter GeoTIFF'leri, "seafloor character" rasterı ve
"habitat" / "potential marine benthic habitats" haritaları. Bu bilgi **doğrulanmalıdır** (ajan tahmin etmez, sayfayı okur).

Başlangıç noktaları (ajan doğrular):
- USGS Data Series 781: https://pubs.usgs.gov/ds/781/
- USGS "California State Waters Map Series" (SIM serisi blok sayfaları, ör. "Offshore of ...")

Çıktı: `docs/reports/antigravity-m1a-data-survey.md` içinde:
1. En az 4 aday blok için tablo: blok adı | URL | katmanlar (bathy / backscatter / etiket) | etiket türü ve sınıf listesi |
   çözünürlük (m) | CRS | dosya boyutları (MB) | lisans/atıf metni.
2. Önerilen **2 blok** (geliştirme + test) ve gerekçe: üç katmanın üçü de var, etiket sınıfları iki blokta ortak,
   her blok için toplam indirme < 2 GB, alanda en az 3 sınıf ve her sınıf ≥ %3 alan.
3. **İndirme listesi**: tam URL | dosya adı | boyut | MD5/SHA256 (yayımlanmışsa) — Emre onayına sunulur.
4. Etiket sınıflarının ortak bir şemaya eşlenmesi önerisi (ör. 1: yumuşak sediment, 2: karışık, 3: sert/kaya, 4: ...).
   Eşleme tablosu `configs/label_map.yaml` taslağı olarak rapora eklenir.

Yedek kaynaklar (yalnızca USGS uygun değilse, raporda kısa değerlendirme): NOAA NCEI multibeam + NOAA/BOEM substrat haritaları;
IMOS AUV Sirius Tasmania 2008 + Geoscience Australia multibeam.

## 3. M1b — İndirme ve hizalama (Emre onayı: 2026-12-12)

M1a kararları (bkz. `docs/reports/antigravity-m1a-data-survey.md` son bölüm):
- **dev:** Offshore of Half Moon Bay; **test:** Offshore of Bodega Head (yalnızca son genelleme testi).
- İndirme listesi `configs/data_manifest.yaml` (schema v2, toplam 257.96 MiB). Listede olmayan dosya indirilmez.
- Sınıf şeması `configs/label_map.yaml` (schema v2): 3 sınıf, `SUBSTRATE = VALUE % 10`, kod 4 → sınıf 1.
- **Etiket kaynağı uyarısı:** `SeafloorCharacter`, pürüzlülük + backscatter üzerinde video-güdümlü sınıflandırmadır;
  etiket girdilerden türetilmiştir. Video gözlem noktaları bu yüzden ayrı ve bağımsız bir yerinde doğrulama olarak işlenir.

### 3.1 İndirme — `scripts/download.py --manifest configs/data_manifest.yaml [--block NAME]`
- Manifestteki her `files` girdisini sırayla indirir (paralel değil), `data/raw/<blok>/<filename>` olarak yazar.
- İndirme sonrası boyut `content_length_bytes` ile **birebir** eşleşmezse dosyayı siler ve hata verir.
- Hedef dosya varsa ve boyutu doğruysa yeniden indirmez (`skip`). Geçici dosyaya (`.part`) yazıp sonra yeniden adlandırır.
- Her dosyanın SHA256'sı `data/raw/<blok>/SHA256SUMS` dosyasına yazılır.
- Zip'ler `data/raw/<blok>/<layer>/<zip adı>/` altına açılır. Zip içinde `..` veya mutlak yol varsa açmayı reddeder.
- User-Agent: `benthic-ipp/0.1 (research)`. Kişisel bilgi (ad, e-posta) **eklenmez**.
- Ağ gerektirmeyen testler için indirme fonksiyonu bir `fetch` fonksiyonu parametresi alır (test sahte fetch verir).

### 3.2 Etiket çözme — `src/benthic/data/labels.py`
- Ham `VALUE` rasteri → `SUBSTRATE = VALUE % 10` → `label_map.substrate_to_class` → sınıf (0, 1, 2).
  Haritada olmayan kod ve nodata → 255 (diskte), yükleyicide −1.
- Çözme **2 m'de, yeniden örneklemeden önce** yapılır.
- `.tif.vat.dbf` okunur ve her `VALUE` için `VALUE % 10 == SUBSTRATE` olduğu doğrulanır; uyuşmazlık varsa hata.

### 3.3 Hizalama — `src/benthic/data/align.py`
- Hedef ızgara: `EPSG:32610`, `res_m` = 5 m; köşeler `res_m`'nin katına yaslanır. Kapsam: etiket rasteri ile batimetrinin kesişimi.
- Her dosyanın CRS'i rasterio ile okunur (manifestteki `native_crs` yalnızca bilgi). NAD83 → WGS84 dönüşümü rasterio/PROJ'a bırakılır;
  kullanılan dönüşüm (PROJ pipeline veya "ballpark") rapora yazılır. Kalifornia'da fark ~1–2 m, 5 m ızgarada kabul edilebilir.
- Yeniden örnekleme: batimetri **average** (2 → 5 m), backscatter **average**, etiket **mode** (çözülmüş sınıf rasteri üzerinde; asla bilinear).
- Backscatter mozaiği (HMB 2 dosya, Bodega 3 dosya):
  1. Her dosya kendi geçerli pikselleri üzerinde robust normalize edilir: `(x − medyan) / IQR`; parametreler `norm_params.json`'a yazılır.
  2. Öncelik sırası: hedef alanda en çok geçerli piksel kapsayan dosya önce; diğerleri yalnızca boşlukları doldurur.
  3. Hangi pikselin hangi sensörden geldiği `bs_source.tif`'e (uint8, sensör indeksi) yazılır. Ek yerlerinde etiket dağılımı raporlanır.
- Çıktı: `data/processed/<blok>/{bathy,bs,bs_source,label,valid}.tif` + `meta.json` (CRS, çözünürlük, kapsam, dönüşüm, normalizasyon).
  `valid` = batimetri, backscatter ve etiketin üçü de geçerli.

### 3.4 Bağımsız kontrol katmanları
- **Video gözlem noktaları** (`video_obs`): shapefile okunur (gerekirse `uv add pyogrio`), WGS84 enlem/boylam → `EPSG:32610`,
  blok kapsamına kırpılır. `MAJOR_GEO` → `label_map.video_major_geo_to_class`. Çıktı `data/processed/<blok>/video_obs.csv`
  (x, y, major_geo, video_class, sc_class = noktadaki 5 m etiket, valid). Raporda nokta sayısı ve **video sınıfı × SeafloorCharacter sınıfı
  karışıklık matrisi**.
- **Habitat poligonları:** `.dbf` okunur; tüm alan adları ve `Ind`, `Hab_Type`, `Sed` alanlarının benzersiz değerleri ve sayıları raporlanır.
  Rasterleştirme ve eşleme yapılmaz (karar M1b raporundan sonra).

## 4. Karo ve bölme (`src/benthic/data/tiles.py`, `split.py`)
- Karo: `patch_px` (varsayılan 32 → 5 m'de 160 m) pencere, merkez pikselin etiketi hedeftir; ≥ %90 geçerli piksel şartı.
- **dev bloğu (HMB):** alan `block_m` (varsayılan 1000 m) karelere bölünür; kareler train/val/test'e tohumlu rastgele atanır (0.6/0.2/0.2).
  Karonun **tamamı** tek kareye düşmüyorsa karo atılır (sızıntı önleme). Bu test kümesi "bölge içi test"tir.
- **test bloğu (Bodega Head):** tamamı "bölge dışı test"; bölme yok, yalnızca karo üretilir.
- Karolar diske yazılmaz; `tiles.py` karo merkezlerinin listesini (`tiles_<blok>.csv`: row, col, split, label) üretir, model tarafı rasterlerden okur.
- Her küme için sınıf dağılımı raporlanır.

## 5. Kabul ölçütleri
- T1.1 Sentetik GeoTIFF'lerle (testte üretilir) hizalama: bilinen kaydırma ve 2 → 5 m average sonrası değerler analitik beklentiyle eşleşir (tol 1e-6).
- T1.2 Etiket mode yeniden örneklemede yeni sınıf değeri **oluşmaz** ve bilinen 5×5 desende çoğunluk sınıfı seçilir.
- T1.3 Bölme: train/val/test karoları arasında hiçbir piksel ortak değildir.
- T1.4 Aynı tohum → aynı bölme; farklı tohum → farklı bölme.
- T1.5 Etiket çözme: sentetik `VALUE` rasteri ve VAT tablosu ile `VALUE % 10` + eşleme doğru; VAT uyuşmazlığı hata verir; haritada olmayan kod → 255.
- T1.6 İndirme (ağsız, sahte fetch): boyut uyuşmazlığı → dosya silinir ve hata; doğru boyutta var olan dosya yeniden indirilmez; zip yol kaçışı reddedilir.
- T1.7 Backscatter mozaiği: iki sentetik örtüşen dosyada öncelik kuralı ve `bs_source` doğru; normalizasyon sonrası her dosyanın medyanı 0, IQR'ı 1.
- T1.8 (`@pytest.mark.data`) Gerçek veri: her blokta geçerli alan (km²), sınıf dağılımı, video karışıklık matrisi ve önizleme PNG'si
  `results/figures/data_<blok>.png` (bathy hillshade | backscatter | etiket | bs_source).

## Kaynaklar (lisans ve atıf)
| Kaynak | Lisans | Atıf |
|---|---|---|
| USGS DS 781 — Offshore of Half Moon Bay (bathy, backscatter, seafloor character, habitat) | Kamu malı (USGS) | Cochrane, G.R., et al., 2014, USGS Open-File Report 2014-1214, https://doi.org/10.3133/ofr20141214 |
| USGS DS 781 — Offshore of Bodega Head (bathy, backscatter, seafloor character, habitat) | Kamu malı (USGS) | Johnson, S.Y., et al., 2015, USGS Open-File Report 2015-1140, https://doi.org/10.3133/ofr20151140 |
| USGS DS 781 — Offshore of Pigeon Point (bathy, backscatter, seafloor character, habitat) | Kamu malı (USGS) | Cochrane, G.R., et al., 2015, USGS Open-File Report 2015-1232, https://doi.org/10.3133/ofr20151232 |
| USGS DS 781 — Offshore of Santa Cruz (bathy, backscatter, seafloor character, habitat) | Kamu malı / CC0 1.0 (USGS) | Cochrane, G.R., et al., 2016, USGS Open-File Report 2016-1024, https://doi.org/10.3133/ofr20161024 |
| USGS DS 781 — video gözlemleri (F307NC, L908NC, S2210MB) | Kamu malı (USGS) | California State Waters Map Series Data Catalog, USGS Data Series 781, https://pubs.usgs.gov/ds/781/ |
| Seafloor character yöntemi | — | Cochrane, G.R., 2008, Video-supervised classification of sonar data for mapping seafloor habitat, in Reynolds & Greene (eds.), Marine habitat mapping technology for Alaska, Alaska Sea Grant, p. 185–194 |

## M1c — Ek USGS blokları (Emre onayı: 2026-12-12)

Bölgeler arası genelleme çeşitliliği, M5 için ek görev pencereleri ve bağımsız video gözlem doğrulaması amacıyla iki ek UTM Zone 10N USGS CSMP bloğu (`role: "extra"`) `configs/data_manifest.yaml` dosyasına eklenmiş ve mevcut `prepare_data.py` → `make_features.py` hattıyla işlenmiştir (mevcut `offshore_half_moon_bay` ve `offshore_bodega_head` girdileri ve işlenmiş dosyaları değişmez):

- **`offshore_pigeon_point` (`role: "extra"`, OFR 2015–1232):** 124.48 MiB, 3 backscatter sensörü (Reson 8101, Reson 7125, SWATHplus), `SUBSTRATE 1–4` HMB ile birebir (ek kod yok), `F307NC` video seyri (318 eşleşen nokta).
- **`offshore_santa_cruz` (`role: "extra"`, OFR 2016–1024):** 263.82 MiB, tek birleşik 2 m SWATHplus backscatter (dikişsiz), `SUBSTRATE 1–4` HMB ile birebir + `<%0.1` kod `5` (*Hard anthropogenic material*), bağımsız 3. video seyri `S2210MB` (113 eşleşen nokta). *Not:* Kaya oranı (`%3.87`) seçim ölçütü 4'ün (`≥ %5`) altındadır; ölçüt 4 sağlanmadı, gerekçe: bağımsız video seyri + tek dikişsiz backscatter + alternatifler daha zayıf.
- **Minimal hat uyarlamaları:**
  - `configs/label_map.yaml` içine `block_overrides: {offshore_santa_cruz: {ignore_substrate: [5]}}` eklendi ve `src/benthic/data/labels.py` bu geçersiz kılmayı okuyacak şekilde güncellendi (kod 5 diskte `255` / ignore).
  - `src/benthic/data/tiles.py` içinde `role: "extra"` değeri `"test"` ile aynı davranacak şekilde (`split="test"`) kabul edildi.
- **Kabul ölçütleri:** T1c.1 (manifest şeması, URL benzersizliği, mevcut bloklar değişmemiş), T1c.2 (sentetik `block_overrides` ve `extra` karo testi), T1c.3 (`@pytest.mark.data`, HMB ve Bodega Head `label.tif` piksel piksel geriye dönük uyumluluk), T1c.4 (`@pytest.mark.data`, yeni bloklarda `EPSG:32610`, 5 m, `label ⊆ {0,1,2,255}`, `features.tif` bantları `features_meta.json` ile aynı).
