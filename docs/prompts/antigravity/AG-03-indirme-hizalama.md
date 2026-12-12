# AG-03 — İndirme, hizalama, karo ve mekânsal bölme (M1b)

> Önce `AG-00-ortak.md` bloğunu yapıştır.

```text
GÖREV: docs/specs/01-data.md §3–5. Branch: antigravity/m1b-data-align
Taban: main (M0 ve M1a birleştirilmiş olmalı: `git log --oneline -3` içinde "Merge M1a" görünmeli).

AMAÇ
Half Moon Bay (dev) ve Bodega Head (test) bloklarını aynı 5 m ızgarada hizalanmış batimetri + backscatter + etiket
rasterlerine dönüştürmek; bağımsız video gözlemlerini işlemek; sızıntısız karo ve bölme üretmek.

İNDİRME İZNİ
Emre, configs/data_manifest.yaml içindeki dosyaların (toplam 257.96 MiB) indirilmesini ONAYLADI (2026-12-12).
Yalnızca bu dosyalar indirilir. Listede olmayan hiçbir dosyayı (BathymetryHS, Contours, Geology, Santa Cruz vb.)
indirme. Manifesti değiştirme; bir URL çalışmazsa dur ve raporda AÇIK SORU olarak yaz.

DOKUNABİLECEĞİN DOSYALAR
- scripts/download.py, scripts/prepare_data.py (hizalama + video + habitat + karo/bölme akışını sırayla çalıştırır)
- src/benthic/data/__init__.py, download.py, labels.py, align.py, mosaic.py, video.py, habitat.py, tiles.py, split.py
- configs/data.yaml (res_m, patch_px, block_m, split oranları, seed)
- tests/test_data_*.py, tests/conftest.py (yalnızca yeni fixture ekleme)
- pyproject.toml / uv.lock: yalnızca shapefile okumak için gerekirse `uv add pyogrio` (geopandas EKLEME; pyogrio + shapely + pyproj yeter)
- docs/reports/antigravity-m1b-data-align.md
DOKUNMA: configs/data_manifest.yaml, configs/label_map.yaml, docs/specs/*, src/benthic/models/*, src/benthic/common/*

ADIMLAR
1) Önce ağsız testleri yaz (spec §5 T1.1–T1.7). Sentetik GeoTIFF'leri testte rasterio ile üret (tmp_path).
   Beklenen değerleri elle/analitik hesapla; kodun çıktısını beklenen değer olarak KOPYALAMA.
2) download.py: spec §3.1 kuralları. fetch fonksiyonu enjekte edilebilir olsun (T1.6 sahte fetch ile çalışır).
   Sonra gerçek indirme: `uv run python scripts/download.py --manifest configs/data_manifest.yaml`.
   Çıktıdaki her dosya için boyut ve SHA256'yı rapora koy.
3) labels.py: spec §3.2. VAT (.tif.vat.dbf) kontrolü zorunlu. label_map.yaml'ı M0 load_config ile oku.
4) align.py + mosaic.py: spec §3.3. Her girdi dosyasının gerçek CRS'ini, nodata değerini, dtype'ını, değer aralığını
   ve kapsamını rapora tablo olarak yaz (manifestteki native_crs'e güvenme, oku).
   NAD83 → WGS84 için hangi dönüşümün kullanıldığını rasterio/PROJ'dan öğren ve yaz.
5) video.py: spec §3.4. MAJOR_GEO değerlerinin tam listesini ve sayılarını yaz; label_map'te olmayan değer varsa
   video_class = -1 yap ve raporda listele. Karışıklık matrisini (satır: video sınıfı, sütun: SeafloorCharacter sınıfı) ver.
6) habitat.py: spec §3.4, yalnızca envanter (alan adları + Ind/Hab_Type/Sed benzersiz değer sayıları).
7) tiles.py + split.py: spec §4. tiles_<blok>.csv üret; küme başına karo sayısı ve sınıf dağılımı tablosu.
8) T1.8 (@pytest.mark.data): `uv run pytest -m data -q` ile ayrıca çalıştır; önizleme PNG'lerini results/figures/ altına yaz.

KISITLAR
- GPU gerekmez; kullanma. Bellek: rasterleri pencere (window) ile ya da blok başına bir kerede işle; 8 GB'ı aşma.
- data/ ve results/ git'e girmez (results/figures/ hariç). PNG'ler küçük olsun (< 1 MB).
- Sayıları rapora komut çıktısından aynen aktar; yuvarlama yaparsan belirt.

KABUL
- `uv run ruff check .` temiz, `uv run pytest -q` (ağsız) yeşil, `uv run pytest -m data -q` yeşil.
- Rapor şunları içerir: indirilen dosyalar (boyut, SHA256), girdi raster envanteri (CRS, nodata, dtype, aralık),
  her blok için geçerli alan (km²) ve sınıf yüzdeleri, backscatter mozaiği (sensör başına piksel payı, normalizasyon parametreleri),
  video nokta sayısı + karışıklık matrisi, habitat alan envanteri, karo/bölme tablosu, önizleme PNG yolları.
- Raporun başında Emre için 5 satırlık özet: sınıf oranları spec §2.2 ölçütünü (her sınıf ≥ %3) iki blokta karşılıyor mu,
  video ile SeafloorCharacter uyumu (genel uyum %), göze çarpan sorunlar (ek yeri, datum, boşluk).
```
