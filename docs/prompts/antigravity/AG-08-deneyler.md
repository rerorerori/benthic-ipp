# AG-08 — Gerçek veride IPP deneyleri (M5)

> Önce `AG-00-ortak.md` bloğunu yapıştır.

```text
GÖREV: docs/specs/05-experiments.md. Branch: antigravity/m5-experiments
Taban: main (M1b, M2a, M2b, M3, M4 birleşmiş olmalı). VERİ İNDİRME YOK; data/processed/ altındaki rasterleri kullan.
Spec'i baştan sona oku; özellikle §6 (pilot), §7 (önceden kayıtlı istatistik) ve §9 (kesme sırası). Belirsizlikte DUR ve AÇIK SORU yaz.

AMAÇ
Beş IPP stratejisini (M4) gerçek görev pencerelerinde (1 km × 1 km, HMB ve Bodega Head) M3 modelleriyle (birincil GP, ikincil ensemble)
koşmak; bütçeye göre şerit aralıklı lawnmower'a karşı önceden kayıtlı Wilcoxon + Holm analizini yapmak.

DOKUNABİLECEĞİN DOSYALAR
- src/benthic/ipp/world.py: YALNIZCA World.from_rasters (spec §2).
- src/benthic/ipp/strategies.py: YALNIZCA yeni budget_matched_lane_spacing fonksiyonu (spec §4); mevcut stratejilerin davranışı değişmez.
- src/benthic/ipp/loop.py: YALNIZCA exact_refit bayrağı (spec §4, varsayılan false).
- src/benthic/experiments/__init__.py, src/benthic/experiments/m5/{__init__,windows,models,runner,analysis,plots}.py (yeni)
- configs/m5.yaml
- scripts/m5_select_windows.py, scripts/m5_pilot.py, scripts/m5_run.py, scripts/m5_analyze.py
- tests/test_m5_*.py (fixture'lar test dosyalarının içinde)
- results/figures/m5_*.png
- docs/reports/antigravity-m5-experiments.md
DOKUNMA: src/benthic/models/*, src/benthic/features/*, src/benthic/data/*, diğer spec'ler, tests/test_ipp_*.py (M4 testleri değişmeden yeşil kalmalı).

ADIMLAR
1) Testleri önce yaz: T5.2, T5.3, T5.4, T5.5, T5.6 (CPU, sentetik, analitik/elle beklentiler; kodun çıktısını kopyalama),
   sonra T5.1, T5.7, T5.8 (@pytest.mark.data).
2) world.from_rasters, budget_matched_lane_spacing, loop exact_refit; M4 testleri + yeni testler yeşil.
3) Pencere seçimi (spec §2) → results/m5/windows.csv. Pencere sayıları ve sınıf oranlarını rapora yaz.
4) PİLOT (spec §6) → süre ölçümü + hiperparametre seçimi (yalnızca lawnmower B=8000). Seçilen değerleri configs/m5.yaml'a yaz.
   Ölçülen süreyle tam deneyin toplam süresini tahmin et. Tahmin > 12 saat ise §9 kesme sırasını uygula ve hangi adımın kesildiğini raporla.
   Pilot bitince DUR ve sohbete kısa ara rapor yaz (pilot tablosu, süre tahmini, kesme kararı), sonra tam deneye geç.
5) Tam deney (scripts/m5_run.py): koşular süreç havuzunda paralel (varsayılan 4 süreç, her süreçte torch_threads ile sınırlı iş parçacığı),
   kaldığı yerden devam (var olan curve.csv atlanır). Önce GP (birincil), sonra ensemble.
   GPU kullanma (CPU yeterli; HoloOcean ile çakışmasın). Uzun koşuyu arka planda çalıştır; bilgisayar uykuya geçerse devam ettirilebilir olmalı.
6) Analiz (scripts/m5_analyze.py): spec §5 ve §7 aynen. Birincil aile 24 test, Holm. Pencere = analiz birimi (tohum ortalaması önce).
   Uyarlanabilir stratejilerin B=3000/5000 değerleri B_max koşusunun dist_m = B satırından okunur.
7) Şekiller (spec §10) ve rapor.

KISITLAR
- Sonuçlara bakarak pencere, metrik, hiperparametre veya test değiştirme YOK. Gerekirse "SAPMA" başlığıyla raporla, gerekçesiyle.
- Yorum kuralları spec §7'deki gibi: p_holm ≥ 0.05 → "fark gösterilemedi". Abartma yok.
- Sihirli sayı yok; hepsi configs/m5.yaml'da.
- label.tif yalnızca gözlem (araç geçince açığa çıkan) ve değerlendirme için; strateji ve model yalnızca gözlenen etiketleri görür (T5.7).

KABUL
- `uv run ruff check .` temiz; `uv run pytest -q` yeşil (< 2 dk, süreyi yaz); `uv run pytest -m data -q` yeşil.
- Rapor (AG-00 formatı): test tablosu T5.1–T5.8; pencere tablosu; pilot tablosu ve seçilen hiperparametreler; toplam ve koşu başı süreler;
  birincil istatistik tablosu (24 satır: strateji, bütçe, bölge, ortalama Δ, medyan Δ, %95 GA, Δ<0 olan pencere sayısı, p_raw, p_holm);
  ikincil tablolar; video tablosu; şekil yolları; SAPMA ve AÇIK SORULAR; en başta Emre için 5 satırlık özet.
```
