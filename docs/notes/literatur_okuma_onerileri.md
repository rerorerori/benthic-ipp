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
