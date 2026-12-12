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

## 3. M1b — İndirme ve hizalama (Emre onayından SONRA)
- `scripts/download.py --manifest configs/data_manifest.yaml`: indirir, boyut/hash doğrular, `data/raw/<blok>/` altına yazar. Var olanı yeniden indirmez.
- `src/benthic/data/align.py`: her bloğu hedef ızgaraya (UTM bölgesi, çözünürlük `grid.res_m`, varsayılan 5 m) yeniden örnekler.
  Batimetri ve backscatter: bilinear (ya da ortalama, kaba ızgaraya inerken). **Etiket: en yakın komşu / çoğunluk** (asla bilinear).
  Çıktı: `data/processed/<blok>/{bathy,bs,label,valid}.tif`. `valid` = üç katmanın da geçerli olduğu pikseller.
- Backscatter normalizasyonu blok içinde robust (medyan/IQR); parametreler kaydedilir.

## 4. Karo ve bölme (`src/benthic/data/tiles.py`, `split.py`)
- Karo: `patch_px` (varsayılan 32 → 5 m'de 160 m) pencere, merkez pikselin etiketi hedeftir; ≥ %90 geçerli piksel şartı.
- **Mekânsal blok bölme:** alan `block_m` (varsayılan 1000 m) karelere bölünür; bloklar train/val/test'e rastgele (tohumlu) atanır
  (oran 0.6/0.2/0.2). Karonun **tamamı** tek bloğa düşmeyen karolar atılır (sızıntı önleme).
- Sınıf dağılımı her küme için raporlanır.

## 5. Kabul ölçütleri
- T1.1 Sentetik GeoTIFF'lerle (testte üretilir) hizalama: bilinen kaydırma/ölçek sonrası değerler analitik beklentiyle eşleşir (tol 1e-6).
- T1.2 Etiket yeniden örneklemede yeni sınıf değeri **oluşmaz** (çıktı değer kümesi ⊆ girdi değer kümesi).
- T1.3 Bölme: train/val/test karoları arasında hiçbir piksel ortak değildir (test edilir).
- T1.4 Aynı tohum → aynı bölme.
- T1.5 (`@pytest.mark.data`) Gerçek veri: her blokta geçerli alan, sınıf dağılımı ve üç katmanın küçük önizleme PNG'si
  `results/figures/data_<blok>.png` (bathy hillshade | backscatter | etiket).

## Kaynaklar (lisans ve atıf) — M1a'da doldurulur
| Kaynak | Lisans | Atıf |
|---|---|---|
| | | |
