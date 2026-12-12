# AG-10 (M5b) — Kalibrasyon Kod + Test + T5b.1 Ön Raporu (`antigravity/m5b-calibration`)

**Durum:** Yalnızca adımlar 1–3 (kod, sentetik birim testleri T5b.2–T5b.8 ve bit-düzeyinde M5 yeniden kullanım doğrulaması T5b.1). **Pilot ve tam deney ÇALIŞTIRILMADI** (M5 tam koşusu ana klasörde devam ediyor; ayrı onay bekleniyor).
**Worktree:** `C:\Users\reror\Desktop\benthic-ipp-m5b` (taban: `antigravity/m5-experiments @ d8b3771` + `main @ d42a5ca` merge `37b5b89`). Ana klasördeki `results/m5/` ve `data/processed/` yalnızca salt-okunur okundu; tüm T5b.1 çıktıları yalnız bu worktree altına (`results/m5b/t5b1_verify/`) yazıldı.

---

## 1. Değiştirilen ve Eklenen Dosyalar

Değiştirilen mevcut dosyalar (izin listesi dahilinde; `experiments/m5/*`, `models/{gp,ensemble,base}.py`, `tests/test_ipp_*.py` ve `tests/test_m5_*.py` DEĞİŞTİRİLMEDİ):
- `src/benthic/models/calibration.py`: `DEFAULT_T_GRID` (`2^linspace(-2, 2, 41)`), `apply_temperature_to_samples()` (`T == 1.0` sıfır dönüşümle bit-düzeyinde özdeş), `search_temperature_grid()` (eşitlikte 1'e en yakın `T`).
- `src/benthic/ipp/strategies.py`: `sample_grid_from_model()` (mevcut `batch_size` döngü sırasını korur), `build_belief_from_samples()`, ve bunları çağıran `build_belief_from_model()` (bit-düzeyinde özdeş).
- `src/benthic/ipp/loop.py`: `assign_cv_folds()`, ilk gözlenme mesafesi kaydı, yönlendirme (`belief_plan`) / yeniden yapılandırma (`belief_recon`) ayrımı, görev içi K=3 blok-CV yeniden kalibrasyonu (`plan_temperature="cv"`, atlama kontrolü `recal_skipped`), her refit'te `t_oracle`, `rho_ent_err`, `nll_recon`/`nll_plan`/`nll_cal` ve EDL gözlenen hücre `K/Σα` & BALD sütunları.

Eklenen yeni dosyalar:
- `src/benthic/models/edl.py`: `EDLClassifier` (`ProbClassifier`, Sensoy et al. 2018 Denk. 5 + `λ_t = min(1, epoch / 10)` KL, `DeepEnsemble` üyesiyle aynı MLP, tohumlu Dirichlet örnekleme, `predict_vacuity()`).
- `src/benthic/experiments/m5b/{__init__,conditions,runner}.py`: M5'i yalnızca import eden ön-kayıtlı koşul tablosu (`T1`, `T05`, `T2`, `CV`, `OR`, `NZ10`, `NZ20`, `EDL`, `ENS-T05`, `ENS-T2`), `make_m5b_model()` ve atomik kayıt/devam destekli `M5bRunJob` koşucusu.
- `configs/m5b.yaml`: ana klasörün `data/processed`, `results/m5` ve `windows.csv` mutlak salt-okunur yolları + M5b parametreleri (`edl.weight_decay: 5.0` pilot öncesi yer tutucu).
- `tests/test_m5b_unit.py`: T5b.2–T5b.8 + belief refactor özdeşliği + koşul/iş üretici testleri (9 test, CPU).
- `tests/test_m5b_data.py`: T5b.1 (`@pytest.mark.data`, 6 bitmiş M5 GP koşusu bit-düzeyinde doğrulama).
- `docs/reports/antigravity-m5b-calibration.md`: bu ön rapor.

---

## 2. Test Sonuçları

| ID | Durum | Ölçülen | Beklenen | Tolerans |
|---|---|---|---|---|
| **T5b.1** (`@pytest.mark.data`) | **PASS** | 6/6 bitmiş M5 GP koşusu × 17 satır × 15 M5 sütunu bit düzeyinde eşit (`np.testing.assert_array_equal`) | Bit düzeyinde özdeş | `0` |
| **T5b.2** | **PASS** | `T=1` `np.array_equal`; `T=1e-3` one-hot argmax (`atol=1e-12`); `T=2` entropi artar, `T=0.5` azalır | Analitik | `0` / `1e-12` |
| **T5b.3** | **PASS** | `lawnmower` ve `random` yörüngesi + `nll_recon` `T ∈ {0.5, 1, 2}` için özdeş; `nll_plan` değişir | Birebir eşit | `0` |
| **T5b.4** | **PASS** | 3-sınıf `a=(2,2,-3), b=(1.2,0,0)` `T=1 → b>a`, `T=0.5 → a>b`; 2-sınıf 1000 rastgele çiftte 0 terslenme | Analitik | `0` |
| **T5b.5** | **PASS** | 250 m bölütler round-robin `[0,0,0,1,1,2,2,0,1,2]`, deterministik, ayrık tam bölünme | Elle beklenti | `0` |
| **T5b.6** | **PASS** | `T*=2.0` ve `T*=0.5` sentetik veride ızgaradaki tam `T*` noktası seçildi | `2.0`, `0.5` | `1e-12` |
| **T5b.7** | **PASS** | `EDLClassifier` satır toplamı `1.0`, tohumlu Dirichlet özdeş, 2-küme `acc > 0.90`, `vacuity(OOD) > vacuity(ID)` | Spec §9 | `1e-12` |
| **T5b.8** | **PASS** | `nll_cal`, `ece_cal`, `t_cv` yalnız CV'de sonlu, diğerlerinde `NaN`; `t_oracle` her satırda sonlu ve `t_grid` içinde | Spec §9 | `1e-12` |
| **M0–M5b Regresyon** | **PASS** | `uv run pytest -q`: **`121 passed, 15 deselected`** (M4/M5 testleri dahil, 138.06s) | Tüm birim testleri yeşil | — |
| **Ruff (M5b dosyaları)** | **PASS** | `All checks passed!` *(depo geneli notu bkz. §4)* | 0 hata | — |

---

## 3. T5b.1 Bit-Düzeyinde Doğrulama Özeti (6 Bitmiş M5 GP Koşusu)

Bodega Head koşuları M5 tarafında henüz bitmediği için HMB'nin bitmiş ilk iki değerlendirme penceresinden (`hmb_e00`, `hmb_e01`) 3 uyarlanabilir stratejinin her biri için 2'şer koşu (`seed=0`, `torch_threads=2`, tek süreç) seçildi ve `plan_temperature=1.0` ile yeniden koşuldu. Çıktılar yalnızca `C:\Users\reror\Desktop\benthic-ipp-m5b\results\m5b\t5b1_verify\` altına yazıldı.

| # | Koşu (M5 `runs/gp/...`) | Satır (`refit`) | Son `nll` | Süre (`torch_threads=2`) | 15 M5 Sütunu Bit Düzeyinde Eşit mi? |
|---:|---|---:|---:|---:|---|
| 1 | `offshore_half_moon_bay/hmb_e00/entropy_greedy_seed0` | 17 | `0.415519` | `311.5s` | **EVET (0 fark)** |
| 2 | `offshore_half_moon_bay/hmb_e01/entropy_greedy_seed0` | 17 | `0.384427` | `306.6s` | **EVET (0 fark)** |
| 3 | `offshore_half_moon_bay/hmb_e00/bald_greedy_seed0` | 17 | `0.853539` | `302.0s` | **EVET (0 fark)** |
| 4 | `offshore_half_moon_bay/hmb_e01/bald_greedy_seed0` | 17 | `0.343305` | `313.5s` | **EVET (0 fark)** |
| 5 | `offshore_half_moon_bay/hmb_e00/thesis_hybrid_seed0` | 17 | `0.280959` | `297.6s` | **EVET (0 fark)** |
| 6 | `offshore_half_moon_bay/hmb_e01/thesis_hybrid_seed0` | 17 | `0.260336` | `267.2s` | **EVET (0 fark)** |

**Sonuç:** M5 GP koşuları `T1` tabanı olarak güvenle yeniden kullanılabilir (`T5b.1 PASSED`).

---

## 4. AÇIK SORULAR

1. **M5 ara anlık görüntüsünden gelen tek `ruff` hatası (`scripts/m5_analyze.py:152`):** Depo genelinde `uv run ruff check .` çalıştırıldığında yalnızca `scripts/m5_analyze.py` satır 152'de `E501 Line too long (102 > 100)` uyarısı görünmektedir (M5 WIP commit `d8b3771` kaynaklı). AG-10 izin listesi dışında olduğu için `scripts/m5_analyze.py`'ye dokunulmadı; dokunulan tüm M5b dosyaları `ruff` temizdir (`All checks passed!`). M5 tamamlanıp `main`'e birleşirken bu satırın M5 dalında düzeltilmesi önerilir.
2. **Bodega Head T5b.1 tekrarı:** M5 tam koşusu Bodega Head pencerelerini bitirdiğinde `select_six_finished_gp_runs()` otomatik olarak her strateji için 1 HMB + 1 Bodega seçecektir; pilot öncesi Bodega'da da T5b.1 hızlıca doğrulanabilir.
3. **M5b analiz ve betikler (`analysis.py`, `plots.py`, `scripts/m5b_*.py`):** Bu adımda istenen iskelet (`conditions.py`, `runner.py`, `edl.py`, `strategies.py`, `loop.py`, `calibration.py`, `configs/m5b.yaml`, `tests/test_m5b_*.py`) tamamlandı; pilot ve tam deney betikleri (`m5b_pilot.py`, `m5b_run.py`, `m5b_analyze.py`, `analysis.py`, `plots.py`) M5 bitip pilot onayı gelince eklenecektir.

---

## 5. Komut Çıktıları (Kopyala-Yapıştır)

```text
=== RUFF (m5b touched files) ===
All checks passed!

=== PYTEST (all unit) ===
121 passed, 15 deselected, 16 warnings in 138.06s (0:02:18)

=== PYTEST (T5b.1 data) ===
tests/test_m5b_data.py::test_t5b_1_m5_gp_bit_exact_reuse
[T5b.1 EXACT] offshore_half_moon_bay/hmb_e00/entropy_greedy_seed0 rows=17 final_nll=0.415519 elapsed=311.5s
[T5b.1 EXACT] offshore_half_moon_bay/hmb_e01/entropy_greedy_seed0 rows=17 final_nll=0.384427 elapsed=306.6s
[T5b.1 EXACT] offshore_half_moon_bay/hmb_e00/bald_greedy_seed0 rows=17 final_nll=0.853539 elapsed=302.0s
[T5b.1 EXACT] offshore_half_moon_bay/hmb_e01/bald_greedy_seed0 rows=17 final_nll=0.343305 elapsed=313.5s
[T5b.1 EXACT] offshore_half_moon_bay/hmb_e00/thesis_hybrid_seed0 rows=17 final_nll=0.280959 elapsed=297.6s
[T5b.1 EXACT] offshore_half_moon_bay/hmb_e01/thesis_hybrid_seed0 rows=17 final_nll=0.260336 elapsed=267.2s
PASSED
1 passed, 2 warnings in 571.56s (0:09:31)
```
