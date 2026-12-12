# AG-04 — Olasılıksal sınıflandırıcılar, sentetik veriyle (M3)

> Önce `AG-00-ortak.md` bloğunu yapıştır.

```text
GÖREV: docs/specs/03-prob-classifier.md. Branch: antigravity/m3-prob-classifier
Taban: main. AG-03 (veri) ve AG-05 (IPP) ile PARALEL çalışır; onların dosyalarına dokunma.
VERİ İNDİRME YOK. Gerçek veri yok; yalnızca sentetik veri.

AMAÇ
IPP döngüsünün az etiketle defalarca yeniden eğiteceği, kalibrasyonu ölçülmüş üç model: lojistik referans,
derin topluluk (deep ensemble), seyrek değişimsel GP; artı sıcaklık ölçekleme.

DOKUNABİLECEĞİN DOSYALAR
- src/benthic/models/logistic.py, ensemble.py, gp.py, calibration.py, synthetic.py
- src/benthic/models/__init__.py (yalnızca yeni modelleri dışa aktarmak için ekleme; mevcut satırları silme)
- configs/models.yaml
- scripts/m3_synthetic_report.py
- tests/test_models_*.py (fixture'ları bu dosyaların içinde tanımla; tests/conftest.py'ye DOKUNMA)
- docs/reports/antigravity-m3-prob-classifier.md
DOKUNMA: src/benthic/models/base.py (arayüz sabit; değişiklik gerekiyorsa AÇIK SORU yaz), metrics.py, src/benthic/data/*,
src/benthic/ipp/*, pyproject.toml (yeni bağımlılık gerekmez: sklearn, torch, gpytorch kurulu).

ADIMLAR
1) synthetic.py (spec §4) ve analitik Bayes posterioru. Önce bunun testini yaz: Bayes posterioru, aynı veriden
   Monte Carlo ile hesaplanan sınıf frekanslarıyla uyumlu olmalı (kendi testin, toleransını gerekçelendir).
2) Spec §5 testlerini (T3.1–T3.7) yaz, sonra modelleri yaz. Her model base.ProbClassifier'a uymalı.
   Eğitimde görülmeyen sınıflar: çıktı yine K sütun ve NLL sonlu (T3.1). sklearn LogisticRegression yalnızca görülen
   sınıflar için sütun döndürür — bunu doğru şekilde K sütuna yerleştir ve eksik sınıflar için ne yaptığını raporda açıkla.
3) GP: GPyTorch ApproximateGP + VariationalStrategy (sınıf başına bağımsız gizil GP) + SoftmaxLikelihood ya da eşdeğeri.
   Hangi GPyTorch sınıflarını kullandığını ve nedenini raporda yaz. N < m ise indükleme sayısı N.
4) Varsayılan cihaz CPU; GPU kullanırsan config ile aç ve testleri CPU'da koş. Ensemble ve GP'nin CPU süresini T3.7'de ölç.
5) scripts/m3_synthetic_report.py (spec §6): 10 tohum tablosu + güvenilirlik diyagramı (M0 viz/reliability.py'yi kullan).

KABUL
- `uv run ruff check .` temiz, `uv run pytest -q` yeşil ve toplam < 2 dk (süreyi yaz).
- Rapor: T3.1–T3.7 tablosu (ölçülen değerlerle), T3.7 süreleri, 10 tohum metrik tablosu (ortalama ± std),
  şekil yolu, her modelin hiperparametreleri (configs/models.yaml'dan), eksik sınıf davranışı.
- Bir eşik geçmezse toleransı gevşetme; ölçülen değeri ve olası nedeni yaz, AÇIK SORU olarak bırak.
```
