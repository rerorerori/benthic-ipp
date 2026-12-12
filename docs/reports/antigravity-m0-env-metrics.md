# AG-01 Raporu — M0: Ortam, İskelet ve Kalibrasyon Metrikleri

- **Branch:** `antigravity/m0-env-metrics`
- **Taban:** `main` (`cdfadf1`)
- **Spec:** `docs/specs/00-env-metrics.md`

## 1. Özet

Python 3.11.14 ve CUDA 12.8 destekli PyTorch (`torch 2.11.0+cu128`) ile `uv` proje ortamı ve `src/benthic` paket iskeleti kuruldu; `RTX 5060 Laptop GPU` üzerinde CUDA erişimi doğrulandı. `src/benthic/common/` altında YAML config yükleme + `--set` tip dönüşümlü geçersiz kılma, tohum yönetimi (`make_rng`, `make_torch_generator`, `seed_everything`) ve deney çıktı klasörü/config kopyalama (`results_dir`) eklendi. `src/benthic/models/metrics.py` altında saf NumPy ile vektörize sınıflandırma, kalibrasyon (ACC, makro F1, NLL, Brier, ECE, `reliability_curve`) ve belirsizlik (prediktif entropi, BALD karşılıklı bilgi) metrikleri ile `src/benthic/viz/reliability.py` altında dosya yazmadan `Figure` döndüren güvenilirlik diyagramı yazıldı. Spec §4 kabul testlerinin tamamı (T0.1–T0.7) ve ek birim testleri (toplam 18 test) CPU üzerinde 4.39 s'de geçti; `ruff check .` temiz.

## 2. Değiştirilen/eklenen dosyalar (`git diff --stat main...HEAD`)

```text
 .gitignore                              |  17 +
 docs/reports/antigravity-m0-env-metrics.md | (bu rapor dosyası)
 pyproject.toml                          |  56 +++
 scripts/check_env.py                    |  35 ++
 src/benthic/__init__.py                 |   3 +
 src/benthic/common/__init__.py          |  23 +
 src/benthic/common/config.py            | 109 +++++
 src/benthic/common/io.py                |  43 ++
 src/benthic/common/seed.py              |  33 ++
 src/benthic/models/__init__.py          |  27 +
 src/benthic/models/metrics.py           | 213 +++++++++
 src/benthic/viz/__init__.py             |   5 +
 src/benthic/viz/reliability.py          |  83 ++++
 tests/conftest.py                       |  23 +
 tests/test_common.py                    | 116 +++++
 tests/test_metrics.py                   | 230 ++++++++++
 uv.lock                                 | 964 +++++++++++++++++++++++++++++++++++++++++
```

*(Not: Commit sonrası tam `git diff --stat main...HEAD` çıktısı sohbet mesajında birebir paylaşılmıştır.)*

## 3. Test tablosu

| ID | Durum | Ölçülen | Beklenen | Tolerans |
|---|---|---|---|---|
| T0.1 | PASS | `acc=1.0`, `NLL=0.0`, `Brier=0.0`, `ECE=0.0` | `acc=1`, `NLL≈0`, `Brier=0`, `ECE=0` | `NLL < 1e-9`; diğerleri tam (`0.0` / `1.0`) |
| T0.2 | PASS | `K=5`: `NLL=1.6094379124341003`, `H=1.6094379124341005` (ayrıca `K=2, 7` parametrize) | `log(K)` (`K=5` için `1.6094379124341003`) | `rtol=1e-12` |
| T0.3 | PASS | `ECE=0.14999999999999997`, `conf=[0.4, 0.7]`, `acc=[0.5, 0.5]`, `count=[2, 2]` | `ECE=0.15` (elle hesap: `0.5*0.1 + 0.5*0.2`) | `atol=1e-12` |
| T0.4 | PASS | Kalibre `ECE = 0.002863`; Aşırı güvenli `ECE = 0.141416` (`N=200 000`, `seed=2026`) | Kalibre `< 0.01`; Aşırı güvenli `> 0.05` | Eşik: `< 0.01` ve `> 0.05` |
| T0.5 | PASS | Aynı örnekler `MI = 0.0`; `[1,0]` & `[0,1]` `MI = 0.6931471805599453` | `MI = 0` ve `MI = log(2) = 0.6931471805599453` | `< 1e-12` ve `rtol=1e-12, atol=1e-12` |
| T0.6 | PASS | İki `make_rng(7).normal(size=100)` dizisi birebir eşit | Birebir aynı dizi | Tam eşitlik (`assert_array_equal`) |
| T0.7 | PASS | `macro_f1 = 0.17878280400381746` (`N=1000, K=5, seed=7`) | `sklearn f1_score = 0.17878280400381746` (`|fark| = 0.0`) | `rtol=1e-12, atol=1e-12` |
| Ek: `common` (5 test) | PASS | YAML yükleme, `--set` (`1e-3`→`float`, `int`/`bool`/`str`), hatalı `--set` `ValueError`, `results_dir` + `config.yaml` kopyası, `seed_everything` + `make_torch_generator` | Beklenen tip/değer/dosya ve tekrarlanabilirlik | Tam / `pytest.approx` |
| Ek: `metrics` & `viz` (4 test) | PASS | Eksik sınıf dışlama (`5/6`), satır toplamı `>1e-6` `ValueError`, `conf=1.0` son kutuda, `plot_reliability_diagram` dosya yazmadan `Figure` döndürür | Spec §3 & AG-01 kuralları | `atol=1e-12` / yapısal |

### T0.4'te ölçülen ECE değerleri
- **Kalibre sentetik veri** (`p ~ U(0,1)`, `y ~ Bernoulli(p)`, `N=200 000`, `seed=2026`, `n_bins=15`): **`ECE = 0.002863`** (`< 0.01`)
- **Aşırı güvenli sürüm** (`p' = sigmoid(3 · logit(p))`): **`ECE = 0.141416`** (`> 0.05`)

## 4. Komut çıktıları

### `uv run python scripts/check_env.py`
```text
Python:            3.11.14 (Windows-10-10.0.26300-SP0)
torch:             2.11.0+cu128 (cuda=12.8)
CUDA available:    True
GPU name:          NVIDIA GeForce RTX 5060 Laptop GPU
gpytorch:          1.15.2
rasterio:          1.4.4
numpy:             2.4.6
scipy:             1.17.1
scikit-learn:      1.9.1
matplotlib:        3.11.2
```

### `uv run ruff check .`
```text
All checks passed!
```

### `uv run pytest -q`
```text
..................                                                       [100%]
18 passed in 4.39s
```

## 5. AÇIK SORULAR / varsayımlar

1. **`.gitignore` içinde `results/*` kullanımı (varsayım):** Spec §1'de `results/ !results/figures/` belirtilmiş; Git'te bir üst dizin (`results/`) yoksayıldığında alt dizin (`!results/figures/`) yeniden dahil edilemediği için `results/*` + `!results/figures/` kullanıldı ve `git check-ignore -v` ile `results/figures/fig1.png` dosyasının takip edildiği doğrulandı.
2. **PyYAML bilimsel gösterim (`--set model.lr=1e-3`):** PyYAML YAML 1.1 kuralları nedeniyle ondalık noktasız bilimsel sayıları (`1e-3`) metin olarak döndürür. `parse_override_value()` fonksiyonunda tırnaksız bilimsel gösterimler açıkça `float`'a dönüştürüldü.
3. **`macro_f1` eksik sınıf davranışı:** Spec §3 uyarınca `y` içinde gerçek örneği olmayan sınıflar ortalamadan dışlanır (`(y == k).sum() > 0`). `K` parametresi opsiyonel (`None` ise `probs.shape[1]`) tanımlandı.
4. **ECE kutu sınırları:** `[0, 1]` eşit aralıklı kutular `[e_0, e_1), ..., [e_{M-1}, e_M]` biçiminde tanımlandı; böylece `conf == 1.0` son kutuya düşer. Boş kutular `reliability_curve()` içinde `conf=nan`, `acc=nan`, `count=0` döner ve `ece()` hesabından ağırlık 0 ile dışlanır.
5. **Açık soru:** Yok; tüm kabul ölçütleri ve GPU/CUDA kurulumu sorunsuz tamamlandı.

## 6. Bir sonraki adım önerisi

1. Claude Code denetimi ve Emre onayı sonrasında `antigravity/m0-env-metrics` branch'inin `main`'e alınması ve `docs/ROADMAP.md` içinde M0 durumunun `DONE` olarak güncellenmesi.
2. Sıradaki görev olan **M1a (AG-02 — USGS Kaliforniya veri keşfi ve indirme listesi)** görevine `antigravity/m1a-data-discovery` branch'inde başlanması (ve paralel olarak istenirse M3/M4 spec'lerinin hazırlanması).
