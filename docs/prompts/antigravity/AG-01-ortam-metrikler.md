# AG-01 — Ortam, iskelet ve kalibrasyon metrikleri (M0)

> Önce `AG-00-ortak.md` bloğunu yapıştır.

```text
GÖREV: docs/specs/00-env-metrics.md (tamamı). Branch: antigravity/m0-env-metrics
Taban: main (ilk commit).

AMAÇ
Projenin çalışır iskeleti: uv ortamı (CUDA'lı PyTorch), config/tohum altyapısı ve sonraki tüm modüllerin
kullanacağı kalibrasyon metrikleri. Bu metrikler projenin "belirsizlik iyi mi" iddiasının temelidir; doğruluğu kritik.

DOKUNABİLECEĞİN DOSYALAR
- pyproject.toml, .gitignore, uv.lock (yeni)
- src/benthic/__init__.py, src/benthic/common/{__init__,config,seed,io}.py
- src/benthic/models/{__init__,metrics}.py, src/benthic/viz/{__init__,reliability}.py
- scripts/check_env.py
- tests/test_metrics.py, tests/test_common.py, tests/conftest.py
- docs/reports/antigravity-m0-env-metrics.md
Başka dosya oluşturma (ör. README.md, LICENSE) — onları Claude Code yazacak.

ADIMLAR
1) pyproject.toml: spec §1. src layout (src/benthic). PyTorch cu128 index'i explicit; torch yalnızca bu index'ten.
   pytest işaretleyicisi: markers = ["data: gerçek veri gerektirir"]; varsayılan koşu -m "not data".
2) uv sync. scripts/check_env.py'yi çalıştır; çıktıyı rapora koy. torch.cuda.is_available() False ise DUR değil:
   raporda yaz, CPU ile devam et (testler CPU'da çalışmak zorunda zaten).
3) common/: spec §2. config geçersiz kılma: "--set model.lr=1e-3" → iç içe dict'te float'a çevrilmiş değer
   (int/float/bool/str otomatik; yaml.safe_load ile parse et).
4) metrics.py: spec §3. Saf numpy, vektörize. probs satır toplamı 1'den 1e-6'dan fazla saparsa ValueError.
   ECE kutu sınırları: [0,1] eşit aralık, conf = max prob, son kutu 1.0'ı içerir.
5) reliability.py: matplotlib, Figure döndürür, dosyaya yazmaz (kaydetme çağıranın işi).
6) Testler: spec §4 T0.1–T0.7 + common için en az 3 test (config yükleme, --set geçersiz kılma, results_dir).
   T0.3'teki elle hesabı test yorumunda adım adım yaz.

KABUL
- uv run pytest -q: tümü yeşil, < 30 s (CPU). uv run ruff check . temiz.
- Rapor: check_env çıktısı, test tablosu, T0.4'te ölçülen iki ECE değeri.
```
