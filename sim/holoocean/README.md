# USGS batimetrisi → HoloOcean: keşif notu (2026-12-14)

## Bulgular
- HoloOcean 2.4.1 belgelerinde (en son sürüm) batimetri, yükseklik haritası ya da GeoTIFF yükleme özelliği yok. Arama indeksinde
  "bathymetry", "heightmap" ve "terrain" geçmiyor.
- HoloOcean 2.0 önizleme makalesi (arXiv 2510.06160) böyle bir özelliğin test edildiğini söylüyor (Monterey Bay), ama yayımlanmamış.
- Motor kaynağı GitHub'da herkese açık değil; `byu-holoocean` altında yalnızca belgeler ve ROS depoları görünüyor.
- Sonuç: tek yol, belgelerdeki "Creating a Custom Level" akışı. Bunun için UE 5.3 ve HoloOcean'ın geliştirme projesi gerekiyor.
- Kısayol ihtimali: geliştiricilere (BYU FRoSt Lab) batimetri yükleyicinin dağıtılıp dağıtılmayacağını sormak. E-postayı ancak
  kullanıcı isterse kullanıcı gönderir.

## Bu klasörde hazır olan
`terrain_from_geotiff.py`: bir değerlendirme penceresini Unreal'a aktarılabilir modele çevirir.
- `terrain.obj` ve `.mtl`: 200 × 200 köşe, 79 202 üçgen, metre birimi.
- `substrate.png`: referans sınıflarıyla renklendirilmiş doku.
- `backscatter.png`: backscatter'dan gri doku.
- `preview.png`: arazinin gölgelendirilmiş görünümü ve sınıf katmanı.
- `meta.json`: koordinat sistemi, köken, derinlik aralığı.

Örnek çıktı: `out/hmb_p00/` (derinlik −40 ile −34 m arası, %0.05 boşluk doldurulmuş).

Notlar:
- Unreal santimetre ve sol el koordinat sistemi kullanır. İçe aktarırken ölçek 100 ve eksen dönüşümü gerekir; bu, içe aktarma betiğinde yapılacak.
- 5 m'lik ızgara kamera görüntüsü için kaba kalır. Sonar ve araç dinamiği için yeterli.

## Kurulum listesi (kullanıcı yapar; indirmeler büyük)
| Bileşen | Not |
|---|---|
| Epic Games Launcher → Unreal Engine **5.3** | ~60–100 GB. HoloOcean 2.x bu sürümü istiyor |
| Visual Studio 2022 | "Game development with C++" iş yükü, Windows 10/11 SDK |
| HoloOcean geliştirme projesi | Belgelerdeki "Developing HoloOcean" sayfasına göre edinilir; erişim koşulu kontrol edilecek |
| Disk | C: sürücüsünde 354 GB boş var, yeterli |
| GPU | RTX 5060 Laptop, 8 GB: UE 5.3 editörü için alt sınırda ama çalışır |

## Sonraki adımlar (kurulumdan sonra)
1. `import_terrain_ue.py`: UE Python betiği. OBJ ve dokuyu içe aktarır, yeni seviyeye yerleştirir, su düzlemi ile sis ve
   post-process ayarlarını ekler.
2. Seviyeyi komut satırından (`RunUAT BuildCookRun`) paketlemek. Pakete eklenecek senaryo `.json`: REMUS-100, DVL, IMU, derinlik
   sensörü, yan taramalı sonar.
3. Döngü köprüsü: bizim planlayıcının noktaları → HoloOcean'daki REMUS-100. Gerçek ve tahmini konum (tez EKF'si) kaydedilir;
   etiket gerçek konumdan, model girdisi tahmini konumdan alınır.
4. Kısa demo videosu (başvuru için) ve birkaç görevlik seyir hatası izi (M9 için).
