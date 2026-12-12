# AG-10 — Kalibrasyonun planlamaya etkisi (M5b)

> Önce `AG-00-ortak.md` bloğunu yapıştır. Ön koşul: M5 tam koşusu bitmiş, M5 dalı main'e birleşmiş ve spec 05b main'de.

```text
GÖREV: docs/specs/05b-calibration.md. Branch: antigravity/m5b-calibration (main'den, ayrı worktree: C:\Users\reror\Desktop\benthic-ipp-m5b)
VERİ İNDİRME YOK. data/processed/ ve results/m5/ ana klasörden YALNIZCA OKUNUR (yollar configs/m5b.yaml'da mutlak verilir).
Spec'i baştan sona oku; özellikle §2 (yönlendirme/yeniden yapılandırma ayrımı), §6 (M5 koşularının yeniden kullanımı),
§8 (önceden kayıtlı istatistik) ve §10 (kesme sırası). Belirsizlikte DUR ve AÇIK SORU yaz.

AMAÇ
Aynı GP'nin yalnızca kalibrasyonunu sıcaklıkla değiştirip (T 0.5 / 1 / 2) ve görev içinde blok çapraz doğrulamayla yeniden
kalibre edip, uyarlanabilir planlayıcıların topladığı verinin kalitesine ve raporlanan haritaya etkisini ölçmek.
İkincil: kahin sıcaklık, etiket gürültüsü, EDL, ensemble.

DOKUNABİLECEĞİN DOSYALAR
- src/benthic/ipp/strategies.py: YALNIZCA ızgara örneklerini bir kez çeken yardımcı + örneklerden (sıcaklıklı) Belief kuran fonksiyon;
  build_belief_from_model bunları kullanacak biçimde yeniden düzenlenebilir ama çıktısı bit düzeyinde aynı kalmalı.
- src/benthic/ipp/loop.py: YALNIZCA spec §2/§4/§5'teki ekler (plan_temperature: float | "cv" | "oracle", recal ayarları, yeni sütunlar).
  Yeni parametrelerin varsayılanları eski davranışı aynen vermeli.
- src/benthic/models/edl.py (yeni), src/benthic/models/calibration.py (yalnızca sıcaklık-örnek dönüşümü ve t_grid araması eklenebilir)
- src/benthic/experiments/m5b/{__init__,conditions,runner,analysis,plots}.py (yeni; m5 modüllerini import ederek yeniden kullan)
- configs/m5b.yaml, scripts/m5b_pilot.py, scripts/m5b_run.py, scripts/m5b_analyze.py
- tests/test_m5b_*.py
- results/figures/m5b_*.png, docs/reports/antigravity-m5b-calibration.md
DOKUNMA: src/benthic/models/{gp,ensemble,base}.py, src/benthic/features/*, src/benthic/data/*, src/benthic/experiments/m5/*,
mevcut spec'ler, tests/test_ipp_*.py ve tests/test_m5_*.py (hepsi değişmeden yeşil kalmalı), ana klasördeki results/m5/.

ADIMLAR
1) Testleri önce yaz: T5b.2–T5b.8 (CPU, sentetik, beklentiler analitik/elle; kodun çıktısını kopyalama), sonra T5b.1 (@pytest.mark.data).
2) strategies/loop eklemeleri + edl.py. M4/M5 testleri ve yeni testler yeşil, ruff temiz.
3) T5b.1: spec §6'daki 6 M5 koşusunu yeni kodla T=1'de koş, M5 curve.csv ile bit düzeyinde karşılaştır. Eşit değilse DUR, AÇIK SORU.
4) PİLOT (spec §7): EDL weight_decay seçimi + süre ölçümü + recal_skipped oranı. Seçilen değeri configs/m5b.yaml'a yaz.
   Toplam süre tahmini > 20 saat ise §10 kesme sırasını uygula. Pilot bitince DUR ve sohbete kısa ara rapor yaz
   (pilot tablosu, süreler, tahmin, kesme kararı, recal_skipped), onay gelince tam deneye geç.
5) Tam deney (scripts/m5b_run.py): öncelik sırasıyla T05, T2, CV, OR, NZ, EDL, ENS-T. Süreç havuzu (4 süreç, torch_threads sınırlı),
   kaldığı yerden devam, CPU (GPU yok). Uzun koşuyu arka planda çalıştır.
6) Analiz (scripts/m5b_analyze.py): spec §5 ve §8 aynen. Aile A ve B ayrı Holm aileleri; birincil testlerde iki bölge birlikte n=20.
   Eşdeğerlik bandı ±0.01 nat. Bölge bazında betimleyici tablolar. Şerit taramanın nll_recon'u koşullar arasında değişirse DUR.
7) Şekiller (spec §11) ve rapor.

RAPOR (docs/reports/antigravity-m5b-calibration.md + sohbete özet)
- T5b.1 sonucu; pilot tablosu; gerçek süreler; yapılan kesmeler; SAPMA listesi.
- Aile A ve B tabloları (medyan Δ, GA, ham p, Holm p, eşdeğerlik yorumu), ikincil tablolar.
- T_cv vs T_or özeti, recal_skipped oranı, EDL K/Σα eğilimi, Jaccard ve rho_ent_err özetleri, video uyumu (0/10/20 m).
- Yorum yapma; sayıları ve spec §8 kurallarının hangisinin tetiklendiğini yaz. Yorum Claude Code'da.

BİTİNCE: commit (mesaj sonu: Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>), merge ETME, push ETME.
```
