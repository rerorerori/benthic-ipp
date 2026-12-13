# Literatür okumasından çıkan öneriler (2026-12-13)

Kaynak notlar: `MultiAgentConsensus/research_notes/Literatur PDF okuma/` (shields2026, ibv_papers, auv_planner_papers,
labels_ssl_validation). Shields 2026 Claude tarafından tam okundu; diğerleri alt ajanlarca tam okundu.

## Uygulandı (bu oturumda)
- `paper/main.tex`: Shields 2026, Anyosa, Ge, Todd ifadeleri tam metne göre yeniden yazıldı; GeoCLR cümlesi düzeltildi
  (belirsizlik/akustik girdi yok); Misiuk atfı doğru iddiaya taşındı; özet "reorder methods" iddiası verilere indirildi;
  IBV yöntem paragrafı "birinci dereceden, sınıflar arası terimler yok, τ² = ayar parametresi" olarak düzeltildi;
  sınırlılıklara gürültü koşulunun tanımı, yapısal etiket gürültüsü (Hänsch 2019) ve navigasyon kayması
  (Lindzey 2022, GOSSIPP 2026) eklendi.

## Karar gerektiren: M5c (IBV) koşulmadan önce
Anyosa ile kıyas formülümüzde üç sapma buldu (ibv_papers.md §2):
1. Softmax sınıflar arası terimleri yok → üç sınıfta sıralama değişiyor (K=2'de yalnızca sabit çarpan).
2. Referans hücrenin kendi gizli varyansıyla sönümleme yok (1/(1+α²σ_j²)) → veriden uzak hücreler ~2,3× fazla ağırlık.
3. τ² sabit; Anyosa'da 1/(p(1−p)).
Ayrıca `segment_utility` hücre faydalarını topluyor → aynı segmentteki ilişkili hücreler çift sayılıyor.

Seçenekler:
- (A) Ön kayıtlı `ibv_greedy` aynen kalır; düzeltilmiş formül `ibv_greedy_v2` olarak yeni strateji eklenir, SAPMA notu.
  Eklenecek test: ikili durumda Anyosa kapalı formu (Φ₂(m, −m; ρ)) ile Spearman sıralama uyumu (T5c.7).
- (B) M5c aynen koşulur, sapmalar yalnızca makalede sınırlılık olarak yazılır.
Öneri: (A). Maliyet küçük (S), yorum gücü yüksek.

## Önerilen ek deneyler (öncelik sırasıyla)
| # | Deney | Kaynak | Efor | Neden |
|---|---|---|---|---|
| 1 | Kesik lawnmower kontrolü (8000 m desen 4000/5500'de kesilir) | Todd 2026 | S | Bütçe eşlemenin etkisini ölçer; Todd'un "%70" iddiasına karşı konumlandırır |
| 2 | "Maha" (öznitelik uzayı keşfi) ve Hibrit (Eş. 5) stratejileri | Shields 2026 | S–M | Yol maliyetli planlayıcının neden kazandığını (çeşitlilik mi, belirsizlik mi) ayırır |
| 3 | Video uyuşması için transekt-bootstrap güven aralıkları | Misiuk & Brown | S | Tablodaki 0,47/0,57 farkının belirsizliği |
| 4 | Sıralama kararlılığı: planlayıcı sıralaması harita-NLL ile video uyuşmasında aynı mı | Hänsch 2019 | S | Özetteki iddiayı veriye bağlar |
| 5 | Lawnmower yönü / başlangıç köşesi ortalaması | Todd 2026 | S | Şanslı şerit yönü itirazına karşı |
| 6 | Derinlik 2–3 ağaç araması | GOSSIPP, Todd | M | "Greedy miyop" hipotezini test eder |
| 7 | Yapısal etiket gürültüsü (USGS–video karışıklık matrisinden sınıfa bağlı) | Hänsch 2019 | M | NZ koşullarının gerçekçi sürümü |
| 8 | Navigasyon kayması (mesafeyle büyüyen rastgele yürüyüş) | Lindzey, GOSSIPP | M | Saha gerçekçiliği; T_cv için stres testi |
| 9 | GeoCLR tarzı konum-kontrastif kodlayıcı (batimetri+backscatter yamaları) | Yamada 2022 | L | DC7 için; başarısız autoencoder'ın yerine |

1, 3, 4 mevcut M5 kayıtlarıyla Claude tarafından yapılabilir (4'ün video tarafı yalnızca bitmiş haritalarla).
2, 5, 6, 7, 8 yeni koşu ister → Antigravity, M5b/M5c'den sonra.

## İkinci okuma turu (2026-12-13 akşam): Rückin ×2, Zurbrügg, Zhou & Shi, Zacchini, Liang UT, Nguyen, Hoarau, DEAL
Notlar: `robotic_al_ipp.md`, `marine_mapping_papers.md`, `uncertainty_sampling_al.md`.

Uygulandı: Rückin cümleleri düzeltildi (ECE yalnızca çevrim dışı ablasyonda; "zayıf korelasyon" nitel); robotik aktif
öğrenmede kapsama taramasının güçlü temel çizgi olduğu eklendi; Nguyen/Hoarau/DEAL tek cümle; K=2 sıralama iddiası
düzeltildi (örnek ortalamalı entropide K=2'de de değişebilir, sayısal doğrulandı); 05b §1'e düzeltme notu. Makale 7 sayfa.

Dosya sorunları: klasördeki "Stankiewicz" PDF'i aslında Berget vd. 2018 (IFAC); klasördeki Liang UT 2025 atıf yaptığımız
IJRR 2025 makalesi değil. İkisi de yeniden indirilmeli.

Yeni öneriler:
| # | Deney | Kaynak | Efor | Neden |
|---|---|---|---|---|
| 10 | Mekanizma analizi: T başına yayılım ve entropi–BALD harita korelasyonu (mevcut M5b kayıtlarından) | Nguyen; türetim | S–M | Family A yönünü (keskinleştirme greedy'yi kötüleştiriyor) açıklayan hipotezi test eder |
| 11 | Yüzdelik normalize belirsizlik (planlayıcıya harita içi sıra) | Zurbrügg | S | Sıcaklık etkisi ölçekten mi sıralamadan mı geliyor |
| 12 | Ziyaret sayısına bölünmüş greedy | Rückin | S | Hakemin bekleyeceği basit miyopi düzeltmesi |
| 13 | Margin-greedy (GP ve EDL) | DEAL | S | EDL literatürüyle uyum |
| 14 | EDL: entropi/BALD'ı α'dan kesin hesapla; vacuity ve discord kaydet; kaybı "Sensoy" diye adlandır | DEAL, Hoarau | S | EDL kolunun literatüre dayanması |
| 15 | Örtüşme oranı, km başına yön değişimi, kapsama-mesafe eğrileri | Zhou & Shi | S | Betimleyici; navigasyon maliyeti göstergesi |

## Üçüncü tur (kitaplar + Stankiewicz + Liang IJRR), 2026-12-13
Notlar: `stankiewicz_liang.md`, `acoustics_books.md`, `design_planning_books.md`, `ml_books.md`.

Uygulandı: Liang cümlesi tam metne göre; backscatter'ın kalibre olmayan gri seviye olduğu ve blokların farklı sonarlarla
tarandığı (Veri); greedy'nin neden kaybettiğine kuramsal dayanak (Eidsvik §5.9.1, Garnett §11.11, Cressie §5.6.1) ve
Stankiewicz karşıtlığı (Tartışma); backscatter fiziği sınırlılığı (Jackson & Richardson; Lurton & Lamarche). ibv_v2'de
λ² = π/8 (ders kitabı sabiti), τ² alt sınırı kaldırıldı, tam-W sınırlılığı not edildi (05c §11.8). Makale 7 sayfa.

Yeni öneriler:
| # | İş | Kaynak | Efor |
|---|---|---|---|
| 16 | USGS metadatasından sonar frekansı ve tarama yılları | Lurton & Lamarche | S |
| 17 | Hata dökümü `bs_source` ve dikiş mesafesine göre | Lurton & Lamarche, Blondel | M |
| 18 | Bodega'da yalnız batimetri öznitelikleriyle IPP | — | M |
| 19 | 7 backscatter bandı arası korelasyon raporu | — | S |
| 20 | `ibv_rollout`: 3 segment derinlik, 12 hedef × 4 etiket sonucu (M6) | Garnett §5, Kochenderfer §9 | M–L |
| 21 | M5d: bitişik/tamponlu katmanlarla CV sızıntı tanısı; lawnmower için ön kayıt "IW farkın yarısından azını kapatır" | ML kitapları (çıkarım) | M |
| 22 | Refit başına uzunluk ölçeği kaydı | GPML Bl. 5 | S |
T_cv'nin düşük çıkmasına önerilen açıklamalar (çıkarım): 250 m katmanların iç içe geçmesiyle sızıntı; katman modellerinin
tam modelden az güvenli olması; T'nin gizli örneklerde etkisinin √(T²+λ²σ²) ile hücre varyansına bağlı olması. Lawnmower'da da
sapma olduğu için yanlılığın çoğu aktif seçimden gelmiyor olabilir.
