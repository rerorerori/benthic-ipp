# M9 — Seyir hatası altında görev içi öğrenme (sentetik kayma) (ön kayıt, KESİN 2026-12-14)

Durum: KESİN (2026-12-14). M7 ve M8 sonuçları görülmeden yazıldı. HoloOcean kullanılmaz; kayma mevcut Python benzetimine
matematiksel olarak eklenir. HoloOcean/EKF izleriyle gerçekçi sürüm ayrı bir çalışmadır (dijital ikiz çalışması).

## 1. Soru ve gerekçe
Bugüne kadarki bütün deneylerde araç konumunu tam biliyor. Gerçek bir AUV'de ise, DVL destekli ataletsel seyirde konum hatası
katedilen yolla büyür; tipik büyüme hızı yolun ‰1–5'i mertebesindedir. 8 km'lik görevde bu 8–40 m eder, hücreler ise 5 m'dir.
Sonuç olarak araç, gerçekte bulunduğu hücrenin etiketini tahmin ettiği hücrenin öznitelikleriyle eşleştirir.

**Soru:** Gerçekçi seyir kayması altında görev içi öğrenilen haritanın kalitesi ne kadar düşer, ve yol maliyetli planlayıcının
lawnmower'a göre durumu değişir mi?

## 2. Kayma modeli
- Konum hatası, katedilen yol s'nin fonksiyonu: e(s) = ∫₀ˢ κ · [cos θ(s'), sin θ(s')] ds'.
  - κ: kayma oranı (birim yol başına hata). Seviyeler κ ∈ {0.001, 0.005}. Kaymasız durum (κ = 0) M5'ten.
  - θ: hatanın yönü. θ(0) ~ U[0, 2π). θ, yol boyunca rastgele yürüyüş yapar: Δθ ~ N(0, σ_θ² · Δs), σ_θ = 10°/√km.
  - Böylece |e(s)| ≈ κ·s olur (yön yavaşça döndüğü için biraz daha küçük). Görev boyunca konum düzeltmesi (yüzeye çıkış, USBL) yoktur.
- e(0) = 0: görev bilinen bir noktada başlar. Başlangıç transekti de kaymaya tabidir.
- Kayma için ayrı RNG: tohum + 20 000. Planlayıcı ve model RNG akışları değişmez.
- Ayrıklaştırma: e, her hareket adımının sonunda güncellenir (adım 25 m); adım içinde doğrusal ara değerleme.

## 3. Döngüdeki değişiklik: iki çerçeve
- **Tahmin çerçevesi (aracın inandığı):** planlayıcı, gözlem maskesi, ziyaret edilen bloklar, yol bütçesi ve modelin eğitim
  girdileri bu çerçevededir. Araç, planlayıcının verdiği noktalara tahmini konumuyla gider.
- **Gerçek çerçeve:** aracın gerçek konumu p = p̂ − e(s). Etiket, gerçek yol parçasının altındaki hücrelerden gelir.
- Gözlem eşleştirmesi: gerçek parça boyunca gözlenen her hücre (r, c) için, etiket `labels[r, c]`, tahmini hücre
  (r̂, ĉ) = (r, c) + e'nin hücre karşılığı (en yakın hücre) ile eşleştirilir. Model, `features[r̂, ĉ]` ile `labels[r, c]` çiftini görür.
  - Aynı tahmini hücreye birden fazla gerçek hücre düşerse, son gözlem geçerlidir (mevcut kodda tekrar gözlemle aynı davranış).
  - Gerçek hücre pencere dışında ya da geçersizse etiket yoktur (gözlem kaybı).
  - Tahmini hücre pencere dışında ya da geçersizse gözlem kaydedilmez.
  - Her iki kayıp da sayılır ve raporlanır.
- **Değerlendirme değişmez:** harita, gerçek çerçevede, bütün geçerli hücrelerde referansa göre ölçülür (`nll`, `acc`, `ece`).
  Model her hücrede öznitelikten tahmin yaptığı için değerlendirme çerçeveden bağımsızdır.

## 4. Stratejiler ve koşu sayısı
- Stratejiler: lawnmower (B ∈ {4000, 5500, 8000} ayrı koşulur) ve thesis_hybrid (B = 8000; 4000 ve 5500 eğriden okunur).
- Model: GP, M5 ayarları, T = 1, öznitelik seti H.
- 2 κ × 20 değerlendirme penceresi × 3 tohum × 4 = 480 koşu + pilot. Tahmini süre 4–5 saat (9 işçi; M7'de ~280 s/koşu).
- Pilot: hmb_p00 ve hmb_p01, tohum 0, κ = 0.005, lawnmower B = 8000 ve thesis_hybrid (4 koşu).
  - Tam koşu tahmini > 8 saat ise DUR.
  - Gözlem kaybı oranı > %20 ise DUR ve rapor et.

## 5. Testler
- **T9.1:** κ = 0 iken bir M5 lawnmower ve bir M5 thesis_hybrid koşusu (hmb_e00, tohum 0, B = 8000) bit-özdeş yeniden üretilir.
- **T9.2:** Kayma büyüklüğü: 1000 bağımsız tohumda, düz bir 8 km yol için |e(8000)| medyanı κ·8000'in %80–100'ü arasında
  (yön dönmesi yüzünden biraz küçük). σ_θ = 0 iken |e(s)| = κ·s tam olarak.
- **T9.3:** Oyuncak dünya: sabit e = (10 m, 0) ile, model girdisindeki öznitelik hücresi etiketin geldiği hücrenin 2 hücre doğusudur.
- **T9.4:** Planlayıcı tahmin çerçevesinde çalışır: oyuncak dünyada κ > 0 iken planlayıcının gözlem maskesi, komut verilen (tahmini)
  yol boyunca obs_radius içindeki hücrelerdir (kayıplar hariç); gerçek yolun hücreleri değildir.
- **T9.5:** Kayma RNG'si planlayıcı ve model RNG'sinden bağımsızdır: kayma tohumu değişince planlayıcı RNG akışı değişmez.

## 6. Analiz (ön kayıt)
Birincil ölçüt `nll`; pencere başına tohum ortalaması; iki bölge birlikte, n = 20. Kesin iki yönlü Wilcoxon (zsplit), Holm.
Etki büyüklüğü farkların medyanı; medyanın bootstrap %95 GA'sı (10 000, tohum 42). Eşdeğerlik bandı ±0.01 nat.

- **Aile N (birincil, 12 test):** [strateji]_κ − [strateji]_0, strateji ∈ {lawnmower, thesis_hybrid}, κ ∈ {0.001, 0.005},
  B ∈ {4000, 5500, 8000}. Kaymanın harita kalitesine etkisi.
- **Aile N' (6 test, Holm ayrı):** [thesis_hybrid − lawnmower]_κ − [thesis_hybrid − lawnmower]_0, κ × B.
  Planlayıcı karşılaştırmasının kaymayla değişimi.
- **Betimleyici:** bölge bazında medyanlar; acc, ece; |e| dağılımı (görev sonunda); gözlem kaybı oranı; gözlenen etiketlerin
  "yanlış hücreye düşme" oranı (gerçek ve tahmini hücrenin sınıfı farklı olan gözlemlerin payı).
- **Önceden kayıtlı beklenti (keşifsel):** κ = 0.001'de etki eşdeğerlik bandı içinde; κ = 0.005'te pozitif (harita kötüleşir).
  Planlayıcı karşılaştırması için yönlü beklenti yok.
- **Yorum kuralları:**
  - Aile N'de κ = 0.005 etkisi bant içindeyse: "tipik seyir kayması bu ölçekte sonuçları değiştirmez".
  - Bant dışında ve anlamlıysa etki büyüklüğü raporlanır ve ana sonuçların hangi κ'ya kadar geçerli olduğu belirtilir.
  - Aile N' anlamlıysa: "planlayıcı karşılaştırması seyir hatasına duyarlıdır"; yönü raporlanır.

## 7. Bilinen sınırlar
- Kayma modeli basittir: ölçek faktörü hatası, yönelim yanlılığı ve DVL kilit kaybı ayrı ayrı modellenmez; tek bir oran ve yavaşça
  dönen bir yönle temsil edilir. Gerçekçi EKF izleri dijital ikiz çalışmasının konusudur.
- Konum düzeltmesi yoktur; bu, sabit κ için en kötü durumdur.
- Araç, yolu tahmin çerçevesinde izler; gerçek yolun pencere dışına taşması gözlem kaybı olarak sayılır, yeniden planlanmaz.
- Değerlendirme referans haritaya göredir; referans–video yanlılığı (Bölüm "Reference-map bias") burada da geçerlidir.

## 8. Kesinleştirmeden sonra yapılan değişiklikler
1. **SAPMA-1 (2026-12-14, pilottan sonra, tam koşudan önce):** Pilotta (κ = 0.005, B = 8000, tohum 0) lawnmower koşularında
   gözlem kaybı %24–25 çıktı ve §4 kapısını aştı. Kaybın neredeyse tamamı `n_lost_true` idi. Nedeni, lawnmower'ın en dış şeridini
   pencere kenarından 2.5 m içeride çekmesi: |e| ≈ 40 m dışa yöneldiğinde bu şeridin gerçek konumu 1 km pencerenin dışına düşüyor.
   thesis_hybrid'de kayıp %0.3–0.7 idi. Bu kayıp fiziksel değil: pencere yalnızca analiz sınırıdır, gerçekte kameranın altında
   deniz tabanı vardır. Olduğu gibi bırakılsa N′ (planlayıcı farkının değişimi) karşılaştırmasına yapay bir kenar etkisi girerdi.
   - **Karar (§3'ün "gerçek hücre pencere dışında → etiket yok" kuralı değişir):** gerçek hücrenin etiketi, pencere dışında olsa
     bile tam bloğun referans etiket rasterinden okunur. Gözlem kaybı yalnızca gerçek hücre blok dışında ya da etiketsiz/geçersizse
     sayılır.
   - Tahmini çerçeve, planlayıcı, maske, model girdisi (`features[r̂, ĉ]`, pencere içi) ve değerlendirme hücreleri değişmez.
     Tahmini hücre pencere dışındaysa gözlem yine yazılmaz.
   - |e| ≤ κ·s ≤ 40 m olduğundan pencere çevresinde en fazla 8 hücrelik bir şerit gerekir.
   - "Yanlış hücreye düşme" oranı da gerçek hücre sınıfını aynı blok rasterinden alır.
   - κ = 0'da davranış değişmez; T9.1 yeniden koşulur ve bit-özdeş kalmalıdır. Pencere dışındaki gerçek hücre için blok rasterinden
     okumayı doğrulayan bir birim testi eklenir.
   - Pilot aynı 4 koşuyla yeniden yapılır; §4 kapıları (koşu başına kayıp ≤ %20, süre ≤ 8 sa) yeniden kontrol edilir.
   - §7'deki "gerçek yolun pencere dışına taşması gözlem kaybı olarak sayılır" maddesi bu nedenle geçersizdir; yerine "blok dışına
     taşma" geçer.
   - Benim hatam: §3 bu kenar durumunu öngörmeden yazılmıştı.
