# M7 — Öznitelik uzayında kapsama: görev öncesi akustik bilgiyle yayılım (ön kayıt, KESİN 2026-12-14)

Durum: KESİN (2026-12-14). Taslak M6 sonuçları görülmeden yazıldı (commit `e8c8524`). Kesinleştirme M6 sonuçlarından ve
yayılım metriklerinden sonra yapıldı; değişiklikler §8'de. Strateji tanımları, parametreler (K = 32, m = 10, ρ = 0.5), aileler ve
yorum kuralları değişmedi.

## 1. Soru ve gerekçe
M5, M5b ve M5c'nin ortak bulgusu şu: belirsizlik ölçütünü değiştirmek, kalibre etmek ya da harita geneline yaymak greedy
planlayıcıların kaybını gidermedi. Lawnmower'ı yalnızca uzak bloklara giden ve ziyaret edilenleri hatırlayan planlayıcı
(thesis_hybrid) geçebildi, o da yalnızca düşük bütçede.

Şimdiye kadar hiçbir planlayıcının kullanmadığı bir bilgi var: batimetri ve backscatter öznitelikleri görevden **önce**, pencerenin
her hücresinde biliniyor. Shields vd. (2023), etiketsiz öznitelik uzayını keşfeden ilk görevleri önerdi; ancak görev içinde sıfırdan
öğrenme, bütçesi eşlenmiş kaplama ve kalibrasyon o çalışmada yoktu.

**Soru:** Rotayı model belirsizliği yerine öznitelik uzayındaki az örneklenmiş bölgelere göre yaymak, bütçesi eşlenmiş lawnmower'ı ve
thesis_hybrid'i geçer mi?

**Ablasyon:** "Önce kaplama, sonra uyarlanma" düzeni tek başına aynı kazancı veriyor mu?

## 2. Stratejiler
Hepsi `ThesisHybridStrategy` mekanizmasını kullanır: blok skoru × exp(−d/400 m), 300 m'de ya da varışta yeniden planlama, yerel adım.
Yalnızca hücre faydası u(c) değişir; thesis_hybrid'de u = entropi.

### 2.1 Görev öncesi öznitelik kümeleri (etiket kullanılmaz)
- Pencerenin geçerli hücrelerinde öznitelik seti H (17 öznitelik, M5'teki standartlaştırma) kullanılır.
- k-means: K = 32, k-means++, tohum 0, `n_init = 4`.
- Her hücreye bir küme k(c) atanır; küme payı π_k = n_k / N.
- Hiperparametre seçimi yapılmaz; K sabittir. Duyarlılık yalnızca betimleyici olarak verilir (§6).

### 2.2 Az örneklenme faydası
- n_obs,k: k kümesinde şu ana kadar gözlenen hücre sayısı.
- Hücre faydası: δ(c) = 1 / (1 + n_obs,k(c) / m), m = 10 hücre.
  - Gözlenmemiş kümeler 1 değer alır; m hücre gözlendikçe değer yarıya iner.
  - Bu, sayıma dayalı bir keşif bonusudur. Etiketlere ve modele bağlı değildir.

### 2.3 Stratejiler
1. `fcover_hybrid` (**birincil**): u(c) = δ(c).
   - Model kullanılmaz. Rota yalnızca gözlem maskesine ve görev öncesi kümelere bağlıdır; yani akıllı bir ön plan gibi davranır.
   - Model yine her 500 m'de yeniden eğitilir, ama yalnızca harita metrikleri için.
2. `fcover_ent_hybrid` (ikincil): u(c) = [H(c) / log K_sınıf] · δ(c).
   - Model belirsizliği ile öznitelik uzayında yenilik birlikte kullanılır.
3. `cover_then_adapt` (ablasyon): bütçenin ρ = 0.5 kadarı lawnmower ile harcanır, kalanı thesis_hybrid ile.
   - Şerit aralığı, lawnmower deseni tam ρB kullanacak şekilde seçilir (M5'teki kuralla aynı).
   - thesis_hybrid aşaması lawnmower'ın bittiği noktadan, o ana kadarki gözlem maskesiyle başlar.
   - Bütçeye bağlı olduğu için B ∈ {4000, 5500, 8000} her biri ayrı koşulur.

Karşılaştırma: M5'te kayıtlı lawnmower ve thesis_hybrid koşuları (T = 1, GP, H). Bunlar yeniden koşulmaz.

## 3. Hesap
- k-means pencere başına bir kez yapılır (~40 000 × 17); 1 s'nin altında.
- δ güncellemesi gözlem başına O(1). Blok skoru thesis_hybrid ile aynı maliyette.
- Koşu süresi M6'nın rollout_hybrid_d1 koşularıyla aynı düzeyde (~250 s/koşu) bekleniyor.

## 4. Koşu sayısı
- `fcover_hybrid` ve `fcover_ent_hybrid`: 20 pencere × 3 tohum × B = 8000 (4000 ve 5500 eğriden okunur) = 120 koşu.
- `cover_then_adapt`: 20 × 3 × 3 bütçe = 180 koşu.
- Toplam 300 koşu + pilot. Tahmini süre ~2.5 saat (9 işçi).
- Pilot: hmb_p00 ve hmb_p01, tohum 0, üç strateji, B = 8000 (6 koşu).
  - Tahmin > 8 saat ise DUR.
  - k-means'te boş küme (n_k = 0) çıkarsa DUR ve rapor et.

## 5. Testler
- **T7.1:** `u = entropy` verildiğinde genelleştirilmiş strateji, thesis_hybrid ile bit-özdeş yol üretir.
  Kapsam: sentetik 5 tohum ve gerçek veride hmb_p00 tohum 0, B = 1500 m.
- **T7.2:** k-means aynı tohumla tekrarlanabilir. Kümeler yalnızca öznitelik ve valid maskesinden hesaplanır; `label.tif` açılmaz
  (sahte etiketlerle değiştirildiğinde atamalar aynı kalmalı).
- **T7.3:** δ elle hesaplanmış bir örnekte doğru. Ör. n_obs = 0, 10, 30 için δ = 1, 0.5, 0.25.
- **T7.4:** Oyuncak dünya: iki öznitelik kümesi var; biri yakın ama zaten örneklenmiş, diğeri uzak ve hiç örneklenmemiş.
  `fcover_hybrid` uzak kümeye gider.
- **T7.5:** `cover_then_adapt`'te lawnmower aşamasının mesafesi ρB'ye eşittir (±1 adım). Geçiş anında gözlem maskesi korunur.
- **T7.6:** Bir M5 thesis_hybrid koşusu mevcut kodla bit-özdeş yeniden üretilir (M6'daki T5r.5'in aynısı).

## 6. Analiz (ön kayıt adayı)
Birincil ölçüt `nll`; pencere başına tohum ortalaması; iki bölge birlikte, n = 20. Kesin iki yönlü Wilcoxon (zsplit), Holm.
Etki büyüklüğü farkların medyanı; medyanın bootstrap %95 GA'sı (10 000, tohum 42). Eşdeğerlik bandı ±0.01 nat.

- **Aile F (birincil, 6 test):** `fcover_hybrid` − {lawnmower, thesis_hybrid} × B ∈ {4000, 5500, 8000}.
- **Aile F' (keşifsel, 9 test, Holm ayrı):**
  - `fcover_ent_hybrid` − `fcover_hybrid`
  - `cover_then_adapt` − lawnmower
  - `cover_then_adapt` − thesis_hybrid

  Her biri 3 bütçe için.
- **Betimleyici:**
  - bölge bazında medyanlar
  - acc ve ece
  - yayılım metrikleri (M6 `spread.py`)
  - küme kaplaması: her bütçede en az bir gözlem içeren küme sayısı (32 üzerinden) ve π-ağırlıklı kaplama
  - K ∈ {16, 64} duyarlılığı yalnızca pilot pencerelerde
- **Yorum kuralları (önceden):**
  - `fcover_hybrid`, lawnmower'ı Holm sonrası anlamlı ve eşdeğerlik bandı dışında geçerse: "görev öncesi akustik bilgi, bütçesi
    eşlenmiş kaplamadan daha iyi bir yayılım sağlar".
  - Lawnmower'a karşı fark yok ve GA bant içindeyse: "öznitelik uzayında yayılım, geometrik yayılıma eşdeğer".
  - `cover_then_adapt` ile `fcover_hybrid` benzerse, kazancın kaynağı arazi bilgisi değil yayılım düzenidir.
  - Sonuçlar M6 ile birlikte okunur.

## 7. Bilinen sınırlar
- k-means kümeleri sınıf sınırlarıyla örtüşmek zorunda değil; öznitelik uzayında uzaklık, sınıf uzaklığı değildir.
- δ sayıma dayalıdır, uzamsal otokorelasyonu yok sayar: aynı kümedeki iki uzak bölge aynı değeri alır.
- `fcover_hybrid` etiketleri kullanmadığı için uyarlanabilir değildir. Bu bilinçli bir tasarım: "model bilgisi olmadan ne kadar
  gidilebilir?" sorusunu ölçer.
- Öznitelik seti H'dir; öğrenilmiş temsillerle kapsama M8'in konusudur.

## 8. Taslaktan sonra yapılan değişiklikler (M6 sonuçları görüldükten sonra)
1. Durum güncellendi. M6'nın sonucu: rollout ≡ thesis_hybrid. Yayılım: thesis_hybrid 4 km'de 25 bloğun ~19'una giriyor, greedy
   planlayıcılar ~8'ine. Bu bilgi tasarımı değiştirmedi.
2. Yayılım metrikleri için M6'nın `src/benthic/analysis/spread.py` kodu aynen kullanılacak (taslakta "M6 spread.py" olarak geçiyordu).
3. Bu bilgi M6'dan sonra öğrenildi ve önceden kayıtlı bir beklenti değildir: thesis_hybrid zaten geniş yayıldığı için
   `fcover_hybrid`'in thesis_hybrid'e göre kazanç alanı dar olabilir. Bu bir güç sınırlaması olarak raporda belirtilir.
4. **SAPMA-1 (2026-12-14, kod yazılmadan ve koşu yapılmadan önce):** `cover_then_adapt` için 0.5·B kuralı B = 4000 ve 5500'de
   uygulanamıyor. 1 km pencerede tam 2 şeritli lawnmower en az ~3080 m, medyan ~3400 m istiyor (200 m başlangıç transekti hariç);
   ρB − 200 ise 1800 m ve 2550 m. Taslakta bu kontrol edilmemişti.
   Karar: `cover_then_adapt` yalnızca B = 8000'de koşulur (60 koşu; toplam 300 yerine 180). Geçiş, başlangıç transekti dahil
   toplam mesafe 4000 m olduğunda yapılır. Aile F' 9 yerine 5 test olur:
   - `fcover_ent_hybrid − fcover_hybrid` × 3 bütçe
   - `cover_then_adapt − {lawnmower, thesis_hybrid}`, yalnızca B = 8000

   Aynı koşuların 4000 ve 5500 m'deki eğri değerleri yalnızca betimleyici olarak verilir; o mesafelerde rota henüz lawnmower
   aşamasındadır. Kesik lawnmower (Seçenek 1) reddedildi: B = 4000'de pencerenin bir kenarında tek şerit kalıyor. Bu bir kaplama
   değil, dolayısıyla ablasyonun sorusunu cevaplamaz.
