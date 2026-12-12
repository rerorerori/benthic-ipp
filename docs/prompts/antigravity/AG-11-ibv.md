# AG-11 — IBV'den esinlenen planlayıcı (M5c)

> Önce `AG-00-ortak.md` bloğunu yapıştır. Ön koşul: AG-10 kod aşaması (`antigravity/m5b-calibration`) commit edilmiş. Deney adımı (5–7)
> için ek olarak: M5 tam koşusu bitmiş ve M5b tam koşusu bitmiş (işlemci boş).

```text
GÖREV: docs/specs/05c-ibv.md. Branch: antigravity/m5c-ibv, taban: antigravity/m5b-calibration (son commit).
Worktree: C:\Users\reror\Desktop\benthic-ipp-m5c. VERİ İNDİRME YOK. data/processed/ ve results/m5/ ana klasörden (C:\Users\reror\Desktop\benthic-ipp)
YALNIZCA OKUNUR; yollar configs/m5c.yaml'da mutlak verilir.
Spec'i baştan sona oku; özellikle §2 (formül ve türetim), §2.1 (gp.py değişmez), §2.2 (varsayılanlar bit düzeyinde aynı), §7 (aile C).
Belirsizlikte DUR ve AÇIK SORU yaz.

DOKUNABİLECEĞİN DOSYALAR
- src/benthic/ipp/ibv.py (yeni)
- src/benthic/ipp/strategies.py: YALNIZCA Belief.extras alanı (varsayılan None), IBVGreedyStrategy ve make_strategy'ye "ibv_greedy".
- src/benthic/ipp/loop.py: YALNIZCA belief_hook parametresi (varsayılan None).
- src/benthic/experiments/m5c/{__init__,runner,analysis,plots}.py (yeni; m5/m5b modüllerini import et)
- configs/m5c.yaml, scripts/m5c_pilot.py, scripts/m5c_run.py, scripts/m5c_analyze.py
- tests/test_m5c_*.py, results/figures/m5c_*.png, docs/reports/antigravity-m5c-ibv.md
DOKUNMA: src/benthic/models/* (gp.py dahil), experiments/m5/*, experiments/m5b/*, mevcut spec'ler, mevcut testler (hepsi yeşil kalmalı),
ana klasördeki results/.

ADIMLAR
1) Testleri önce yaz: T5c.1, T5c.2, T5c.3, T5c.5, T5c.6 (CPU, sentetik; beklentiler elle/analitik), sonra T5c.4 (@pytest.mark.data).
2) ibv.py + strategies/loop eklemeleri. Tüm testler yeşil, ruff temiz.
3) T5c.4: M5'te bitmiş 2 GP koşusunu (biri bald_greedy, biri lawnmower) yeni kodla koş, bit düzeyinde karşılaştır. Tek süreç, torch_threads=2.
4) Commit at (mesaj sonu: Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>) ve DUR: kısa ara rapor (değişen dosyalar, testler, T5c.4,
   tek bir HMB pilot penceresinde refit başına IBV süresi ve bellek). M5 ve M5b koşuları bitmeden 5. adıma GEÇME.
5) PİLOT (spec §5, onay gelince): τ² seçimi + süre tahmini. Sonuçları configs/m5c.yaml'a yaz, kısa ara rapor, onay bekle.
6) Tam deney: 60 koşu, süreç havuzu (varsayılan 9 süreç, torch_threads=2), kaldığı yerden devam, CPU (GPU yok).
7) Analiz (spec §4, §7 aynen; karşılaştırma koşuları M5'ten okunur), şekiller (§9), rapor.

RAPOR: pilot tablosu, τ², süreler, SAPMA listesi, aile C tablosu (medyan Δ, GA, ham p, Holm p, eşdeğerlik), bölge bazında tablolar,
yayılım metrikleri, video uyumu. Yorum yapma; §7 kurallarından hangisinin tetiklendiğini yaz.
BİTİNCE: commit, merge ETME, push ETME.
```
