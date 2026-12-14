# M8 — Görev içi öğrenmede öğrenilmiş temsiller (ön kayıt, KESİN 2026-12-14)

Durum: KESİN (2026-12-14). Taslak `e8c8524`. Kesinleştirme M6 sonuçlarından sonra, M7 sonuçlarından önce yapıldı. M6, bu
deneyin hiçbir tanımını etkilemedi; taslağa yalnızca §8 eklendi. M7 ile aynı anda kodlanabilir, koşular M7'den sonra yapılır
(CPU paylaşılmaz).

## 1. Soru ve gerekçe
Bugüne kadarki bütün IPP deneyleri el yapımı 17 öznitelikle (set H) yapıldı. Bu, kalibrasyonun etkisini temsil öğrenmenin etkisinden
ayırmak için bilinçli bir seçimdi. Literatürdeki yön ise öğrenilmiş temsillere doğru: BenthicNet, SeafloorAI, Liang vd. 2025 ve
DC7'nin konusu.

M2b'de, yalnızca HMB'nin etiketsiz train ve val karolarından eğitilmiş evrişimli otokodlayıcıdan (CAE) 32 boyutlu temsiller elde
edildi. Çevrim dışı karşılaştırmada sonuç şöyleydi:
- **Az etiketle (n = 50–1000):** Z, bölge içinde H'den anlamlı biçimde kötü; bölge dışında ya farksız ya da kötü.
- **Tüm etiketlerle:** bölge dışında (Bodega) Z daha iyi. Bunun nedeni, mutlak derinliğe aşırı uyumun Z'de daha az olması.

Görev içinde etiket sayısı az başlar, birkaç bine kadar çıkar.

**Soru:** Görev içinde sıfırdan öğrenen model, H yerine öğrenilmiş temsiller ya da H ile birlikte bunları kullansa, harita kalitesi
ve planlayıcıların lawnmower'a göre durumu değişir mi?

## 2. Öznitelik setleri
- `H`: M5 ile aynı, 17 bant. Karşılaştırma koşuları M5'ten yeniden kullanılır.
- `Z`: `ssl_depth_bs.tif`, 32 bant, M2b CAE (derinlik + backscatter). Kodlayıcı **yeniden eğitilmez**.
- `HZ`: H ve Z birleşik, 49 bant. Model içinde standartlaştırılır, M5 ile aynı yöntemle.

**Sızıntı notu:** Kodlayıcı HMB'nin train ve val karolarını etiketsiz gördü. HMB değerlendirme pencereleri bu alanlarla kesişebilir.
Bu durum görev öncesi akustik verinin her yerde mevcut olmasıyla tutarlıdır, etiket sızıntısı değildir. Yine de raporda
pencere–karo kesişim oranı verilir. Bodega'yı kodlayıcı hiç görmedi; Bodega sonuçları temiz bölge dışı testtir ve ayrıca raporlanır.

## 3. Model
- GP, M5 ayarlarıyla aynı: ARD SE çekirdek, 128 indükleyici nokta, softmax, `exact_refit: true`, T = 1.
- Hiperparametre yeniden seçilmez.
- Pilotta Z ve HZ için yakınsama kontrol edilir: son NLL sonlu olmalı ve hiçbir refit başarısız olmamalı. Aksi halde DUR ve rapor et.

## 4. Stratejiler ve koşu sayısı
- Stratejiler: lawnmower (B ∈ {4000, 5500, 8000} ayrı koşulur), thesis_hybrid ve entropy_greedy (B = 8000'de birer koşu).
- Öznitelik setleri: Z ve HZ. Bunlar hem modele hem planlayıcının gördüğü inanca girer.
- Koşu sayısı: 2 set × 20 pencere × 3 tohum × (3 lawnmower + 2) = 600 koşu + pilot.
- Süre tahmini: 49 bantla refit maliyeti ~1.5–2 kat; M5 hızına göre ~5–6 saat (9 işçi). Pilotta ölçülür.
- Pilot: hmb_p00 ve hmb_p01, tohum 0, Z ve HZ, lawnmower B = 8000 + thesis_hybrid (8 koşu).
  - Tahmin > 10 saat ise önce entropy_greedy çıkarılır, sonra tohum 3 → 2 yapılır. Her adım SAPMA olarak yazılır.

## 5. Testler
- **T8.1:** `Z` ve `HZ` rasterleri `features.tif` ile aynı ızgarada. Geçerli maskenin kesişimi kullanılır; atılan hücre oranı raporlanır.
- **T8.2:** `HZ`'nin ilk 17 bandı H ile bit-özdeş.
- **T8.3:** Öznitelik seti H seçildiğinde M5'teki bir lawnmower ve bir thesis_hybrid koşusu bit-özdeş yeniden üretilir.
- **T8.4:** Hücre kümesi kesişimi: Z'de NaN olan hücreler hem modelden hem metrik payından çıkarılır.
  - Karşılaştırma bu kesişim kümesinde yapılır. Kesişim H'nin tüm geçerli hücrelerinden farklıysa, H koşularının NLL'i de aynı
    kesişim üzerinde yeniden hesaplanır. Bunun için M5 koşularının yeniden oynatılması gerekebilir; gerekiyorsa AÇIK SORU yaz.

## 6. Analiz (ön kayıt adayı)
Birincil ölçüt `nll` (aynı hücre kümesinde); pencere başına tohum ortalaması; n = 20. Kesin Wilcoxon (zsplit), Holm, medyanın
bootstrap GA'sı, eşdeğerlik bandı ±0.01.

- **Aile L (birincil, 6 test):** lawnmower'da {Z − H, HZ − H} × 3 bütçe. Temsilin harita kalitesine doğrudan etkisi.
- **Aile L' (keşifsel, 12 test, Holm ayrı):**
  - Planlayıcının lawnmower'a göre farkının temsille değişimi: [thesis_hybrid − lawnmower]_Z − [thesis_hybrid − lawnmower]_H
  - Aynı fark HZ için
  - Aynı iki fark entropy_greedy için

  Her biri 3 bütçe için.
- **Betimleyici:**
  - Bölge bazında sonuçlar. Bodega'da bekleneni ayrıca not et: M2b'ye göre Z, tüm etiketlerle Bodega'da daha iyiydi.
  - acc, ece
  - refit süresi
- **Önceden kayıtlı yönlü beklenti (M2b'den, keşifsel):** Z − H > 0 (Z kötü), en azından HMB'de ve 4000 m'de.
  HZ − H ≈ 0 (fark ±0.02 içinde). Doğrulanıp doğrulanmadığı olduğu gibi raporlanır.
- **Yorum kuralı:** Aile L'de Z ya da HZ, H'den Holm sonrası anlamlı ve bant dışında iyiyse: "öğrenilmiş temsiller görev içi
  haritalamayı iyileştirir". L' anlamlıysa: "planlayıcı karşılaştırmasının sonucu temsile bağlıdır".

## 7. Bilinen sınırlar
- CAE küçük ve yalnızca bir bölgeden eğitildi. Bu, DC7'nin hedeflediği büyük ölçekli, çok modlu öz-denetimli öğrenmenin yerine geçmez;
  burada yalnızca "elimizdeki öğrenilmiş temsil görev içinde ne yapar?" sorusu ölçülür.
- BenthicNet ya da SeafloorAI ile önceden eğitilmiş kodlayıcılar kullanılmadı. Bunlar görüntü ya da farklı çözünürlükte akustik
  veri için eğitildiğinden doğrudan uygulanamaz; ileriki iş olarak bırakıldı.
- 49 boyutlu ARD GP aşırı uyum yapabilir. İndükleyici nokta sayısı sabit tutulduğu için bu bir karışıklık kaynağıdır ve raporda
  belirtilir.

## 8. Taslaktan sonra yapılan değişiklikler
1. Yalnızca durum ve koşu sırası güncellendi. Öznitelik setleri, stratejiler, aileler ve yönlü beklentiler aynen korundu.
2. **SAPMA-1 (2026-12-14, koşudan önce):** Z rasterinin kenar NaN'leri yüzünden 20 değerlendirme penceresinin 5'inde
   (hmb_e00, hmb_e01, hmb_e07, bodega_e05, bodega_e09) H ∩ Z kesişimi, H geçerli kümesinden %3.0–4.8 küçük. M5 hücre bazında tahmin
   kaydetmediği için H NLL'i kesişim üzerinde yeniden hesaplanamıyor.
   Karar: bu 5 pencerede H koşuları kesişim maskesiyle, M8 runner'ında yeniden koşulur (75 koşu). Diğer 15 pencerede fark sıfır;
   oralarda M5 H koşuları kullanılır.
   Gerekçe: bu yolla H ve Z/HZ aynı dünyada (aynı geçerli hücreler, aynı planlayıcı girdisi) karşılaştırılır. Yalnızca metriği
   yeniden hesaplamak yetmezdi, çünkü H yörüngesi kenar hücrelerini görmeye devam ederdi.
   Betimleyici duyarlılık: bu 5 pencerede M5 H ile yeniden koşulan H arasındaki fark ayrıca raporlanır.
