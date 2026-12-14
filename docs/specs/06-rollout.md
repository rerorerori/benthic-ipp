# M6 — Miyopik olmayan planlayıcı: rollout (ön kayıt, kesinleşti 2026-12-14)

Durum: KESİN (2026-12-14). Taslak 2026-12-13 20:12'de commit edildi (`7fc6acf`), M5c sonuçlarından (2026-12-14 04:44) **önce**.
Kesinleştirme M5c sonuçları görüldükten **sonra** yapıldı. Değişiklikler §9'da tek tek listelendi: algoritma parametreleri (G, D, γ, u)
ve Aile R değişmedi. Makalede bu sıra açıkça yazılacak.

## 1. Soru
Yol maliyetli planlayıcı (thesis_hybrid) tek bir hedef blok seçer: skor = blok ortalama gözlenmemiş entropi · exp(−d/400 m).
Bu, bir sonraki hedefin ardından ne yapılacağını hesaba katmaz. Garnett (2023, §5 ve §11.11) ve Kochenderfer vd. (2022, §9.2–9.9)
rollout yaklaşımını önerir: her aday ilk eylemi, ardından bir taban politikanın birkaç adım devam ettiği bir benzetimle puanla.
Soru: **İleriye bakmak, aynı belirsizlik ölçütüyle, thesis_hybrid'i iyileştirir mi?** Ölçüt ile ileri bakış birbirinden ayrılır.

## 2. Algoritma (`rollout_hybrid`)
`ThesisHybridStrategy`'nin alt sınıfı. Yalnızca **küresel hedef seçimi** değişir. Aşağıdakiler thesis_hybrid ile aynıdır:
- tetikleyici: replan_m = 300 m ya da hedefe varış
- yerel adım: progress 0.85 + yerel entropi 0.15, 16 aday, 25 m adım
- ziyaret edilen blok kümesi
- RNG

M5 parametreleri: goal_block_m = 200 m (1 km pencerede 5 × 5 = 25 blok), goal_len_m = 400 m, obs_radius_m = 2.5 m.

1. **Adaylar.** Ziyaret edilmemiş bloklar thesis_hybrid skoruna göre sıralanır ve ilk G = 12 alınır. Hiç ziyaret edilmemiş blok kalmamışsa
   küme thesis_hybrid'deki gibi sıfırlanır. Aday sayısı G'den azsa hepsi alınır.
2. **Her aday g için benzetim.** Ufuk uzunluğu L_h = D · 300 m, D = 3. Ufuk bütçeyle kırpılmaz; thesis_hybrid de bütçeyi bilmez ve tek
   B = 8000 koşusundan okunur.
   - **Segment 1:** mevcut konumdan g'nin merkezine düz çizgi, en fazla 300 m. g'ye 300 m'den önce varılırsa g'nin bloğu sanal ziyaret
     kümesine eklenir ve kalan mesafe taban politikaya geçer. Böylece her aday aynı toplam L_h mesafesiyle puanlanır.
   - **Taban politika:** thesis_hybrid'in hedef seçim kuralı. Sanal konum, sanal gözlem maskesi ve sanal ziyaret kümesiyle çalışır.
     Hedefe düz çizgiyle gidilir. Hedefe varışta ya da 300 m'de yeniden hedef seçilir. Eşitlikte RNG **kullanılmaz**: sıralamadaki
     ilk blok seçilir.
   - **Sanal gözlem:** `observed_cells_along_segment` ile aynı algılama modeli kullanılır. Görülen geçerli ve etiketli hücreler sanal
     maskeye eklenir. Sanal maske gerçek maskenin kopyasıdır ve gerçek maske değişmez.
   - Çizgiler pencere sınırına `world.clip_point` ile kırpılır.
3. **Değer.** V(g) = Σ_i γ^(i−1) · Σ_{segment i'de yeni görülen hücreler} u(c), γ = 1, u = `belief.entropy` (planlama inancı, T = 1).
   "Segment" = ardışık 300 m'lik dilim. γ = 1 olduğu için bu ayrım birincil varyantta sonucu etkilemez.
4. **Seçim.** g* = argmax V(g). |V(g) − V_max| ≤ TIE_ATOL olan adaylar arasında, thesis_hybrid skoru en yüksek olan seçilir. Kalan
   eşitlikte thesis_hybrid'in RNG çağrısı (`rng.integers` eşit adaylar üzerinde) aynen kullanılır.
5. **G = 1 durumu.** Seçim `ThesisHybridStrategy.select_global_goal` ile **aynı kod yolundan** yapılır; RNG tüketimi de aynıdır. Bu,
   T5r.1'in bit-özdeşliği için gereklidir.

**Etiket benzetimi yok (birincil).** İnanç rollout boyunca güncellenmez; yalnızca gözlem maskesi güncellenir. Gerekçe: Gauss yaklaşımı
altında tahmin varyansı gözlenen değerlere bağlı değildir (Cressie 1993 §5.6.1). Kochenderfer §9.9'da tartışılan, bilgi toplamayı
yok sayan yaklaşımların sınırı ayrıca raporlanır. Bu varyant "ileri bakışın kapsama etkisi"ni ölçer.

**İkincil varyant (`rollout_hybrid_lab`).** Segment 1 bittikten sonra, görülen hücrelerin etiketleri mevcut olasılıklardan L = 4 kez
örneklenir. Her örnek için ucuz güncelleme (§3) uygulanır, segment 2..D bu güncellenmiş entropiyle hem planlanır hem puanlanır. Değer
L örnek üzerinden ortalanır. Örnekleme kendi RNG'sini kullanır (tohum = koşu tohumu + 10 000). Planlayıcının RNG'si tüketilmez.

## 3. Ucuz inanç güncellemesi (yalnızca ikincil varyant)
Model yeniden eğitilmez. Hücre c'nin olasılığı, örneklenen etikete doğru çekilir:
- benzerlik: sanal gözlenen hücrelerle öznitelik uzayında RBF, k(c,j) = exp(−‖x_c − x_j‖²/(2ℓ²))
- ℓ = son SVGP refit'inin ARD uzunluk ölçeklerinin geometrik ortalaması, standartlaştırılmış öznitelik uzayında
- güncelleme: p_c ← (1−η_c) p_c + η_c · onehot(y_j*), η_c = 0.5 · max_j k(c,j), j* = argmax_j k(c,j)

Yalnızca pencere hücreleri güncellenir; S = 1. Bu kaba bir vekildir. Yalnızca ikincil varyantta kullanılır ve "keşifsel" olarak raporlanır.

## 4. Karmaşıklık ve süre
**Birincil:** her yeniden planlamada G aday × en fazla ⌈L_h / 25 m⌉ segment parçası, ayrıca taban politika için en fazla ~6 blok taraması
(her biri 25 blok). Tahmin: < 0,5 s/yeniden planlama (ölçülmedi). Görev başına ~27–40 yeniden planlama → ihmal edilebilir.

**İkincil:** × L = 4, artı güncelleme maliyeti (pencere 200 × 200 hücre × gözlenen ~100 hücre). Tahmin: 2–5 s/yeniden planlama.

**Pilot:** hmb_p00 ve hmb_p01, tohum 0, üç strateji, B = 8000 (6 koşu). Yeniden planlama başına süre loglanır.

DUR kuralları:
- (a) `_lab` ortalaması > 10 s/yeniden planlama ise `_lab` koşulmaz. Birincil ve D = 1 devam eder; durum SAPMA olarak yazılır.
- (b) Tam koşunun süre tahmini > 8 saat ise DUR ve rapor et.

Pilot pencereleri analizde kullanılmaz.

## 5. Koşullar ve kapsam
Stratejiler:
- `rollout_hybrid` (G = 12, D = 3): birincil
- `rollout_hybrid_d1` (G = 12, D = 1): ablasyon. Değer yalnızca segment 1'den gelir; yani "ölçütü değiştirilmiş thesis_hybrid"
- `rollout_hybrid_lab` (G = 12, D = 3, L = 4): ikincil

Karşılaştırma: M5'te kayıtlı thesis_hybrid (`thesis_hybrid_seed{s}`, T = 1) ve lawnmower (`lawnmower_B{b}_seed{s}`). Bunlar yeniden
koşulmaz. Şart: T5r.1 bit-özdeşliği ve T5r.5.

GP, öznitelik seti H, M5 görev parametreleri, `exact_refit: true`. Her strateji, pencere ve tohum için B = 8000'de **bir** koşu yapılır;
4000 ve 5500 m değerleri eğriden okunur (M5'te thesis_hybrid için de böyle yapıldı).

Toplam: 20 değerlendirme penceresi × 3 tohum × 3 strateji = **180 koşu** + 6 pilot. M5c hızında (9 işçi) ~3 saat.

## 6. Analiz (ön kayıtlı)
- **Birincil ölçüt:** `nll`. Bütçe mesafesindeki satırdan, tüm geçerli hücrelerde, T = 1 inançla okunur. Pencere başına önce tohum
  ortalaması alınır.
- **Aile R (birincil, 6 test):** {rollout_hybrid − thesis_hybrid, rollout_hybrid − lawnmower} × B ∈ {4000, 5500, 8000}.
  - Kesin iki yönlü Wilcoxon (zsplit), iki bölge birlikte, n = 20, Holm, α = 0.05.
  - Etki büyüklüğü farkların medyanı. Pencere düzeyinde bootstrap ile **medyanın** %95 GA'sı (10 000, tohum 42).
  - Eşdeğerlik bandı ±0,01 nat. Bölge bazındaki sonuçlar betimleyici olarak verilir.
- **Aile R' (keşifsel, 6 test, Holm ayrı):** {rollout_hybrid − rollout_hybrid_d1, rollout_hybrid_d1 − thesis_hybrid} × 3 bütçe.
  İlki ileri bakışın katkısını, ikincisi ölçüt değişikliğinin katkısını ayırır.
- **Betimleyici (test yok):**
  - `_lab` − rollout_hybrid
  - acc, ece
  - yayılım: her bütçede gözlem içeren 200 m blok sayısı (25 üzerinden) ve gözlenen hücrelerin eksen hizalı sınırlayıcı kutu alanı /
    pencere alanı
  - yol tekrarı: aynı hücreyi ikinci kez gören adım oranı
  - yeniden planlama başına süre

  Yayılım ve tekrar metrikleri thesis_hybrid ve lawnmower için M5 yörüngelerinden aynı kodla hesaplanır.
- **Yorum kuralları (önceden):**
  - rollout_hybrid, thesis_hybrid'i yalnızca Holm sonrası anlamlı **ve** GA eşdeğerlik bandının dışındaysa "iyileştirir" denir.
  - Anlamlı değilse ve GA bant içindeyse: "bu ölçekte tek adımlık blok seçimi yeterli; ileri bakış ek kazanç sağlamıyor".
  - Anlamlı değil ama GA bandı aşıyorsa: "sonuçsuz".
  - rollout_hybrid lawnmower'ı 8 km'de de geçerse, makalenin "yayılım + uyarlanabilirlik" yorumu güçlenir. Geçemezse thesis_hybrid için
    söylenen "yalnız düşük bütçede" sınırı rollout için de geçerli sayılır.

## 7. Testler (`tests/test_m6_*.py`; birim testleri CPU, toplam < 2 dk; gerçek veri testleri `@pytest.mark.data`)
- **T5r.1:** G = 1, D = 1 iken `rollout_hybrid`, thesis_hybrid ile bit-özdeş yol üretir (waypoints, observed_mask, curve). Kapsam:
  küçük sentetik dünyada 5 tohum ve gerçek veride hmb_p00 tohum 0, B = 1500 m (`@pytest.mark.data`).
- **T5r.2:** Rollout sonrası gerçek `state.observed_mask` ve `_visited_blocks` değişmez. Benzetim öncesi ve sonrası kopyaları eşit olmalı.
- **T5r.3:** Oyuncak dünya: iki yüksek entropili bölge var. Biri yakın ama küçük; diğeri biraz uzak ama büyük ve yolu üzerinde üçüncü bir
  bölge bulunuyor. D = 3 uzak bölgeyi, D = 1 yakını seçer.
- **T5r.4:** Ucuz güncellemede η = 0 iken (k ≡ 0) inanç değişmez. η = 0.5 ve k = 1 iken p_c = 0.5 · p_c + 0.5 · onehot.
- **T5r.5:** Mevcut kodla bir M5 thesis_hybrid koşusu (hmb_e00 tohum 0, B = 8000) yeniden üretilir ve M5 curve.csv ile bit-özdeş olmalı
  (`@pytest.mark.data`). Başarısızsa karşılaştırma koşuları yeniden kullanılamaz: DUR.
- **T5r.6:** Her aday için toplam benzetim mesafesi L_h'ye eşittir (pencere kırpmasıyla kısalma hariç; bu durum testte ayrı işaretlenir).

## 8. Bilinen sınırlar
- Etiketsiz birincil varyant gerçek bilgi değerini değil, belirsizlik ağırlıklı kapsamayı ölçer.
- Benzetimde araç hedefe düz çizgiyle gider; gerçek yerel adım entropiye göre sapabilir.
- Taban politika thesis_hybrid olduğu için onun zaafları (ör. 400 m indirim ölçeği) rollout'a taşınır.
- MCTS (Kochenderfer §9.6) daha güçlü olabilir. Burada bilinçli olarak en basit miyopik olmayan genişleme seçildi.

## 9. Taslaktan (7fc6acf) sonra yapılan değişiklikler (2026-12-14, M5c sonuçları görüldükten sonra)
Hiçbiri G, D, γ, u, Aile R'nin testlerini ya da yorum kuralını değiştirmez.
1. **Koşu sayısı 540 → 180.** Taslak bütçe başına ayrı koşu sayıyordu. Planlayıcı bütçeyi bilmediği için M5'teki thesis_hybrid gibi tek
   B = 8000 koşusu yeterli. Bu bir hesap düzeltmesidir.
2. **Eşit ufuk kuralı (§2.2).** Segment 1 g'ye erken varırsa kalan mesafe taban politikaya geçer. Taslak bunu belirtmiyordu; bu kural
   olmadan yakın adaylar sistematik olarak kısa ufukla puanlanırdı.
3. **Eşitlik bozma ve RNG ayrımı (§2.4, §2.5, `_lab` RNG'si).** T5r.1 bit-özdeşliği için gerekli.
4. **ℓ tanımı (§3):** "ortalama" yerine geometrik ortalama, standartlaştırılmış uzayda. Yalnızca ikincil varyantı etkiler.
5. **Aile R' eklendi (keşifsel).** Taslakta "D=3 − D=1" Holm dışı ikincil olarak vardı. Bu karşıtlık ölçüt etkisiyle (D=1 − thesis)
   birlikte ayrı bir aileye alındı.
6. **Yayılım metrikleri betimleyiciye eklendi.** M5c raporunda hesaplanmamış olarak bırakılan aynı metrikler. Kod M5c için de kullanılacak.
7. **T5r.5 ve T5r.6 eklendi; pilot ve DUR kuralları netleştirildi.**
8. **GA tanımı açıkça medyanın GA'sı yapıldı** (M5b denetiminde görülen tanım belirsizliği nedeniyle).
