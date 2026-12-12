# Antigravity görev promptları

Her dosya, Antigravity'ye **tek başına** yapıştırılacak bir görevdir. Yapıştırma sırası: önce `AG-00-ortak.md` bloğu, sonra görev dosyasının bloğu.
Her görev bitince Emre, Claude Code'a "AG-NN bitti" der; Claude Code branch'i denetler (testleri koşar, kodu okur, sayıları yeniden üretir).

| Prompt | Modül | Tür | Ne zaman verilir | Bağımlı |
|---|---|---|---|---|
| [AG-01](AG-01-ortam-metrikler.md) | M0 | uv ortamı + config/tohum + kalibrasyon metrikleri ve testleri | Hemen | — |
| [AG-02](AG-02-veri-kesfi.md) | M1a | Veri envanteri + indirme listesi (indirme yok) | Hemen, AG-01 ile paralel | — |
| [AG-03](AG-03-indirme-hizalama.md) | M1b | İndirme (onaylı manifest) + hizalama + video/habitat kontrol + karo + mekânsal bölme | AG-02 raporu Emre onaylı + AG-01 main'de | M0, M1a |
| [AG-04](AG-04-olasiliksal-siniflandirici.md) | M3 | Olasılıksal sınıflandırıcılar (sentetik veriyle) | AG-01 main'de; AG-03 ile paralel | M0 |
| [AG-05](AG-05-ipp-benzetimi.md) | M4 | IPP benzetimi + stratejiler (sentetik dünya) | AG-01 main'de; AG-03/04 ile paralel | M0 |
| AG-06 | M2a | El yapımı terrain + backscatter öznitelikleri + doğrusal sonda — **tamamlandı** (main'e birleşti) | AG-03 main'de | M1b |
| [AG-07](AG-07-ssl-kodlayici.md) | M2b | **Tamamlandı** (negatif sonuç) — Öz-denetimli evrişimli otokodlayıcı (depth+bs ve yalnızca-depth) + öznitelik değerlendirmesi (etiket sayısı eğrisi, iki bölge, Wilcoxon + Holm) | AG-06 main'de (`features.tif` iki blokta) | M2a, M3 |
| [AG-08](AG-08-deneyler.md) | M5 | Gerçek veride IPP deneyleri: 1 km pencereler, GP (birincil) + ensemble, bütçeye göre şerit aralıklı lawnmower, pilot, önceden kayıtlı Wilcoxon + Holm | AG-07 main'de | M2, M3, M4 |
| [AG-09](AG-09-ek-bloklar.md) | M1c | Ek USGS blokları: keşif (indirmesiz) → Emre onayı → indirme, hizalama, öznitelik, video uyumu, M5 pencere fizibilitesi | Aşama A hemen (ayrı worktree); Aşama B onaydan ve tercihen M5 koşusundan sonra | M1b, M2a |
| [AG-10](AG-10-kalibrasyon.md) | M5b | Kalibrasyonun planlamaya etkisi: sıcaklık müdahalesi (0.5/1/2), görev içi CV yeniden kalibrasyon, kahin T, etiket gürültüsü, EDL | M5 tam koşusu ve birleşmesinden sonra | M5 |
| [AG-11](AG-11-ibv.md) | M5c | IBV'den esinlenen harita geneli varyans azaltımı planlayıcısı (keşifsel), M5 karşılaştırmalarıyla | AG-10 kodu commit edildikten sonra; deney M5 ve M5b bitince | M5, M5b |

AG-03 ve sonrası, önceki görevlerin çıktısına göre Claude Code tarafından yazılır.

## Emre için kontrol listesi (her Antigravity çıktısında)
- [ ] Yalnızca promptta izin verilen dosyalara dokunulmuş mu? (`git diff --stat main...antigravity/<görev>`)
- [ ] Rapordaki pytest/ruff çıktısı gerçek mi? (Claude Code yeniden koşar.)
- [ ] İzinsiz veri indirilmiş mi? (`data/` klasörü)
- [ ] Testlerdeki beklenen değerler elle/analitik mi hesaplanmış, yoksa kodun çıktısından mı kopyalanmış?
