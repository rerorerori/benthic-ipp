# M5c sonuçları (keşifsel; spec 05c §7 ve §11.5)

Koşu: 2026-12-14 01:3x–04:44. Pilot 24 koşu, tam koşu 180/180, atlanan yok; tam koşunun süresi 3.12 saat.
Kod: `benthic-ipp-m5c` (HEAD 3183b67 + `results/m5c/code_at_pilot_src.patch`, AG-13 ile incelendi).

## Pilot
Pencereler hmb_p00 ve hmb_p01, tohum 0–2, B = 8000. Ortalama son NLL τ²'ye göre:

| τ² | ortalama son NLL |
|---|---|
| 0.25 | 0.566 |
| 1 | 0.534 |
| 4 | 0.431 |

τ² = 4 seçildi. Süre tahmini 2.5 saat olduğu için durdurma kuralı tetiklenmedi ve n_ref = 1024 olarak kaldı.

## Yöntem
- Analiz birimi pencere: önce 3 tohumun ortalaması alındı. İki bölge birlikte, n = 20.
- Test: eşleştirilmiş, kesin, iki yönlü Wilcoxon (zsplit). Holm düzeltmesi her ailenin kendi içinde.
- Güven aralığı: pencere düzeyinde bootstrap ile medyan için %95 (10 000 yeniden örnekleme, tohum 42).
- Pozitif fark, ilk stratejinin daha kötü olduğu anlamına gelir (NLL daha yüksek).
- Karşılaştırma koşuları M5'ten yeniden kullanıldı.

Betik: `paper/scripts/m5c_analysis.py`. Çıktılar: `paper/data/m5c/`.

## Aile C: ibv_greedy − X (NLL; n_neg = ibv_greedy'nin daha iyi olduğu pencere sayısı)

| X | B | medyan | %95 GA | n_neg | p_Holm |
|---|---|---|---|---|---|
| lawnmower | 4000 | +0.484 | [0.155, 0.667] | 0/20 | <1e-4 |
| lawnmower | 5500 | +0.248 | [0.088, 0.522] | 0/20 | <1e-4 |
| lawnmower | 8000 | +0.093 | [0.075, 0.247] | 0/20 | <1e-4 |
| entropy_greedy | 4000 | +0.153 | [0.049, 0.356] | 3/20 | 0.0035 |
| entropy_greedy | 5500 | +0.050 | [−0.011, 0.271] | 7/20 | 0.145 |
| entropy_greedy | 8000 | +0.019 | [−0.051, 0.081] | 10/20 | 0.737 |
| bald_greedy | 4000 | +0.089 | [0.041, 0.296] | 4/20 | 0.037 |
| bald_greedy | 5500 | +0.039 | [−0.032, 0.200] | 7/20 | 0.531 |
| bald_greedy | 8000 | +0.002 | [−0.030, 0.061] | 10/20 | 0.737 |

## Aile C′: ibv_v2 − X

| X | B | medyan | %95 GA | n_neg | p_Holm |
|---|---|---|---|---|---|
| ibv_greedy | 4000 | −0.063 | [−0.126, 0.016] | 13/20 | 0.209 |
| ibv_greedy | 5500 | −0.012 | [−0.095, 0.034] | 11/20 | 1.0 |
| ibv_greedy | 8000 | +0.014 | [−0.074, 0.099] | 9/20 | 1.0 |
| lawnmower | 4000 | +0.336 | [0.164, 0.571] | 1/20 | <1e-4 |
| lawnmower | 5500 | +0.261 | [0.106, 0.446] | 1/20 | <1e-4 |
| lawnmower | 8000 | +0.166 | [0.085, 0.231] | 0/20 | <1e-4 |

## Betimleyici sonuçlar

**bv_greedy (test yok):**
- Lawnmower'dan kötü: medyan fark +0.23 (B = 4000), +0.20 (B = 5500), +0.14 (B = 8000).
- ibv_greedy ile benzer: −0.03, +0.02, +0.02.

**thesis_hybrid:** ibv_greedy'den 20/20 pencerede daha iyi. Lawnmower'a ise çok yakın.

**B = 8000'de ek metrikler (pencere medyanları):**

| strateji | ibv_realised | mcp | acc |
|---|---|---|---|
| ibv_greedy | 0.195 | 0.228 | 0.827 |
| ibv_v2 | 0.210 | 0.235 | 0.824 |
| bv_greedy | 0.231 | 0.246 | 0.813 |

IBV planlayıcıları hedefledikleri büyüklüğü (ibv_realised) bv_greedy'den daha çok düşürüyor. Buna karşın NLL'de üstünlükleri yok.

## Ön kayıtlı yorum kurallarına göre okuma
- **ibv_greedy, bald_greedy'den daha iyi değil.** B = 4000'de anlamlı olarak daha kötü; 8000'de fark yok. Bu yüzden "miyopik davranışı azaltır" yorumu **desteklenmiyor**.
- **Lawnmower'a karşı eşdeğerlik yok.** ibv_greedy bütün bütçelerde, 20/20 pencerede daha kötü. Bütçesi eşlenmiş düzenli kaplama, harita geneli bilgi ölçütünü de geçiyor. Bu, M5'teki "greedy bilgi planlayıcıları lawnmower'ı geçemiyor" bulgusunu daha güçlü bir ölçüte genişletiyor.
- **ibv_v2 ile ibv_greedy arasında fark yok.** Kurala göre "birinci dereceden düzeltmeler planlamayı değiştirmiyor" denir. Makalede birincil IBV sonucu ön kayıtlı ibv_greedy'dir.
- **bv_greedy ≈ ibv_greedy.** Harita geneli entegrasyon, anlık Bernoulli varyansına göre ölçülebilir bir kazanç getirmiyor.

## Henüz yapılmayanlar (spec §4)
- Yörünge yayılım metrikleri (sınırlayıcı kutu ve 25 karelik kaplama).
- Video uyumu.
- Bölge bazında testler (yalnızca medyanlar verildi).
- Tek tek kötü koşular (ör. bodega_e09 ibv_greedy s2 NLL 2.20, bodega_e08 s0 1.36). Medyan sonuçları etkilemiyor, ama kalibrasyon açısından incelenmeli.
