# benthic-ipp — Yol Haritası

Durum değerleri: `TODO` · `IN-PROGRESS` · `REVIEW` (testler yeşil, Claude Code denetimi + Emre onayı bekliyor) · `DONE` · `BLOCKED`

Kural: Bir modül, bağımlılıkları `DONE` olmadan `IN-PROGRESS`'e geçemez (paralel işaretli olanlar hariç).
Kodu çoğunlukla Antigravity yazar; Claude Code spec yazar, denetler, deney tasarımını ve istatistiği sahiplenir.

## Takvim (hedef: 2027-01-10'da M6 bitmiş, başvuru son tarihi 2027-01-25)

| Hafta | Tarih | Modüller |
|---|---|---|
| 1 | 12–19 Ara | M0, M1 |
| 2 | 20–27 Ara | M2, M3 (M3 sentetik veriyle M2'ye paralel başlar) |
| 3 | 28 Ara – 4 Oca | M4, M5 |
| 4 | 5–10 Oca | M6 (README, şekiller, kısa İngilizce rapor) |

## Bağımlılık grafiği

```
M0 ortam + metrikler ──► M1 veri ──► M2 öznitelikler ──► M3 olasılıksal harita ──► M4 IPP benzetimi ──► M5 deneyler ──► M6 vitrin
                     └──────────────────────────────────► M3 (sentetik veriyle birim testleri, paralel)
                     └──────────────────────────────────────────────────────────────► M4 (sentetik dünya ile, paralel)
```

## Modüller

| # | Modül | Spec | Bağımlı | Kod | Denetim | Durum |
|---|---|---|---|---|---|---|
| M0 | Repo iskeleti, uv ortamı (CUDA torch), config yükleyici, tohum yönetimi, **kalibrasyon metrikleri** (ACC, makro F1, NLL, Brier, ECE, güvenilirlik diyagramı) | [00](specs/00-env-metrics.md) | — | Antigravity (AG-01) | Claude Code | DONE |
| M1a | Veri keşfi: USGS Kaliforniya blokları, katman/etiket envanteri, **indirme listesi** (indirme yok) | [01](specs/01-data.md) §1–2 | — | Antigravity (AG-02) | Claude Code + Emre onayı | DONE |
| M1b | İndirme (onaydan sonra), hizalama, karo, mekânsal blok bölme | [01](specs/01-data.md) §3–5 | M0, M1a | Antigravity | Claude Code | DONE |
| M2 | Öznitelikler: el yapımı terrain (eğim, pürüzlülük, BPI, backscatter istatistikleri) + öz-denetimli CNN kodlayıcı; doğrusal sonda karşılaştırması. *Not: SSL kodlayıcı el yapımı öznitelikleri geçmedi (bölge içi tüm n'lerde Holm p<0.05); M5 öznitelikleri H/Hb. Ensemble bölge dışında mutlak derinliğe aşırı uyuyor (Hb, n=tümü, Bodega acc≈0.50) — M5'te ele alınacak.* | [02](specs/02-features.md) | M1b | Antigravity | Claude Code | DONE |
| M3 | Olasılıksal sınıflandırıcı: seyrek değişimsel GP + derin topluluk (ensemble) temel çizgisi; kalibrasyon raporu | [03](specs/03-prob-classifier.md) | M0 (+M2 gerçek veri için) | Antigravity | Claude Code | DONE (sentetik) |
| M4 | IPP benzetimi: AUV, yol bütçesi, kamera izi; stratejiler: şerit, rastgele, belirsizlik-açgözlü, yol maliyetli entropi (tez), epistemik belirsizlik | [04](specs/04-ipp-sim.md) | M0 (+M3 gerçek harita için) | Antigravity | Claude Code | DONE (sentetik) |
| M5 | Deneyler: 10 pencere × 3 tohum (bölge başına), bütçe–doğruluk/NLL eğrileri, Wilcoxon, iki test bölgesi | [05](specs/05-experiments.md) | M2, M3, M4 | Claude Code + Antigravity | Emre | TODO |
| M6 | README (İngilizce), 3–4 vitrin şekli, 4–6 sayfalık teknik not | — | M5 | Claude Code | Emre | TODO |

## Açık kararlar (Emre)

| Konu | Varsayım | Etkilediği |
|---|---|---|
| Ana veri | USGS California State Waters Map Series (bathymetry + backscatter + habitat/substrate haritaları, kamu malı). SeafloorAI henüz indirilemiyor (README: 400 GB, barındırma aranıyor) | M1 |
| "Yerinde gözlem" | AUV'nin geçtiği hücrelerde USGS habitat etiketi açığa çıkar (kamera sınıflandırmasının vekili). Bu sınırlama README'de açıkça yazılır | M4, M6 |
| Gerçek görüntü verisi (ileri aşama) | IMOS AUV Sirius Tasmania 2008 + Geoscience Australia multibeam (Shields 2020'nin verisi). Yalnızca zaman kalırsa | — |
| Repo adı / görünürlük | `benthic-ipp`, public, MIT | M6 |
