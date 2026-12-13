# M6 — Miyopik olmayan planlayıcı: rollout (taslak, 2026-12-13)

Durum: TASLAK. M5b ve M5c bitmeden uygulanmaz. Ön kayıt, M5c sonuçları görülmeden kesinleştirilecek.

## 1. Soru
Yol maliyetli planlayıcı (thesis_hybrid) tek bir hedef bloğu seçer: skor = blok ortalama gözlenmemiş entropi · exp(−d/400 m).
Bu, bir sonraki hedefin ardından ne yapılacağını hesaba katmaz. Garnett (2023, §5 ve §11.11) ve Kochenderfer vd. (2022, §9.2–9.9)
rollout yaklaşımını önerir: her aday ilk eylemi, ardından bir taban politikanın birkaç adım devam ettiği bir benzetimle puanla.
Soru: **İleriye bakmak, aynı belirsizlik ölçütüyle, thesis_hybrid'i iyileştirir mi?** Ölçüt ile ileri bakış birbirinden ayrılır.

## 2. Algoritma (`rollout_hybrid`)
Hedef seçimi anında (her 300 m ya da hedefe varışta; thesis_hybrid ile aynı tetikleyici):
1. **Adaylar:** thesis_hybrid skoruna göre en iyi G = 12 blok merkezi (ziyaret edilmemiş).
2. **Her aday g için benzetim**, derinlik D = 3 segment:
   - Segment 1: mevcut konumdan g'ye düz çizgi (en fazla 300 m; g daha uzaksa çizgi 300 m'de kesilir).
   - Segment 2..D: **taban politika** = thesis_hybrid hedef seçimi, sanal konum ve güncellenmiş sanal gözlem maskesiyle;
     her segment 300 m düz çizgi.
   - Sanal gözlem: `observed_cells_along_segment` ile aynı algılama modeli; görülen hücreler sanal maskeye eklenir.
3. **Değer:** V(g) = Σ_{segmentler} γ^(i−1) · Σ_{yeni görülen geçerli hücreler} u(c), γ = 1 (birincil), u = `belief.entropy`.
4. g* = argmax V(g); eşitlikte thesis_hybrid kuralı. Yerel adım seçimi thesis_hybrid ile aynı (progress + yerel entropi).

**Etiket benzetimi yok (birincil):** inanç rollout boyunca güncellenmez; yalnızca gözlem maskesi güncellenir. Gerekçe:
Gauss yaklaşımı altında tahmin varyansı gözlenen değerlere bağlı değildir (Cressie 1993 §5.6.1; Kochenderfer §9.9'daki
bilgi toplamayı yok sayan yaklaşımların sınırı ayrıca raporlanır). Bu, "ileri bakışın kapsama etkisi"ni ölçer.

**İkincil varyant (`rollout_hybrid_lab`):** segment 1 sonrası, görülen hücrelerin etiketleri mevcut olasılıklardan L = 4 kez
örneklenir, ucuz güncelleme (§3) uygulanır, değer L üzerinden ortalanır.

## 3. Ucuz inanç güncellemesi (yalnız ikincil varyant)
Model yeniden eğitilmez. Hücre c'nin olasılığı, sanal gözlenen hücrelerle öznitelik uzayındaki RBF benzerliği
k(c,j) = exp(−‖x_c − x_j‖²/(2ℓ²)) (ℓ = son SVGP uzunluk ölçeklerinin ortalaması) ile, örneklenen etikete doğru
p_c ← (1−η_c) p_c + η_c · onehot(y_j), η_c = max_j k(c,j) · 0.5 ile çekilir. Yalnızca pencere hücreleri; S = 1.
Bu kaba bir vekil; yalnızca ikincil varyantta ve "keşifsel" olarak raporlanır.

## 4. Karmaşıklık ve süre
Birincil: G × D = 36 segment benzetimi + G × (D−1) = 24 taban politika blok taraması (her biri ≤ 40×40 blok) / yeniden planlama.
Tahmin < 0,5 s/yeniden planlama (ölçülmedi). Görev başına ~27 yeniden planlama (8000 m) → ihmal edilebilir.
İkincil: × L = 4 ve güncelleme maliyeti (pencere 200×200 × gözlenen ~100 hücre) → tahmini 2–5 s/yeniden planlama.
**Pilot:** 3 koşu, süre ölçümü; ikincil varyant 10 s/yeniden planlamayı aşarsa DUR, rapor et.

## 5. Koşullar ve kapsam
Stratejiler: `rollout_hybrid` (D=3), `rollout_hybrid_d1` (D=1; ablasyon: değer yalnız segment 1 = "ölçütü değiştirilmiş
thesis_hybrid"), `rollout_hybrid_lab` (ikincil). Karşılaştırma: kayıtlı thesis_hybrid ve lawnmower (M5, T=1, yeniden koşulmaz;
T5r.1 bit-özdeşliği koşuluyla).
20 pencere × 3 tohum × {4000, 5500, 8000} m × 3 strateji = 540 koşu (~3,7 saat M5b hızında).

## 6. Analiz (ön kayıt adayı)
- Birincil ölçüt: son harita NLL (`nll_recon`), pencere başına tohum ortalaması.
- **Aile R (6 test):** {rollout_hybrid − thesis_hybrid, rollout_hybrid − lawnmower} × 3 bütçe. Tam Wilcoxon (zsplit),
  n = 20, Holm; bootstrap %95 GA (10 000, tohum 42); eşdeğerlik bandı ±0,01.
- İkincil (Holm dışı): D=3 − D=1 (ileri bakışın katkısı), `_lab` − birincil, kapsanan alan, gidiş yolu tekrarları.
- Yorum: rollout_hybrid ancak thesis_hybrid'i Holm sonrası anlamlı ve eşdeğerlik bandı dışında geçerse "iyileştirir" denir.

## 7. Testler
- **T5r.1:** D = 1, G = 1 ve u = entropy iken `rollout_hybrid` ile thesis_hybrid aynı hedefleri seçer (5 koşu, bit-özdeş yol).
- **T5r.2:** Sanal maske gerçek maskeyi değiştirmez (kopya; görev sonrası `observed_mask` thesis_hybrid ile aynı akışta).
- **T5r.3:** Oyuncak dünya: iki yüksek entropili bölge, biri yakın ama küçük, diğeri biraz uzak ama büyük ve yolu üzerinde
  üçüncü bir bölge var → D=3 uzak bölgeyi, D=1 yakını seçer.
- **T5r.4:** Ucuz güncellemede η = 0 iken inanç değişmez.

## 8. Bilinen sınırlar
- Etiketsiz birincil varyant gerçek bilgi değerini değil, belirsizlik ağırlıklı kapsamayı ölçer.
- Taban politika thesis_hybrid olduğu için onun zaafları (ör. 400 m indirim ölçeği) rollout'a taşınır.
- MCTS (Kochenderfer §9.6) daha güçlü olabilir; burada bilinçli olarak en basit miyopik olmayan genişleme seçildi.
