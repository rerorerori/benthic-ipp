# AG-11 (M5c) — IBV'den Esinlenen Planlayıcı Kod + Test + T5c.4 Ön Raporu (`antigravity/m5c-ibv`)

**Durum:** Yalnızca adımlar 1–4 (kod, sentetik birim testleri T5c.1–T5c.3/T5c.5–T5c.6, bit-düzeyinde T5c.4 doğrulaması ve tek-refit HMB pilot süre/bellek ölçümü). **Adım 5 (pilot) ve Adım 6–7 (tam deney / analiz) ÇALIŞTIRILMADI** (M5 ve M5b koşuları bitip onay gelince geçilecek).
**Worktree:** `C:\Users\reror\Desktop\benthic-ipp-m5c` (taban: `antigravity/m5b-calibration @ c778b11` + `main @ 38bb636` merge). Ana klasördeki `data/processed/` ve `results/m5/` yalnızca salt-okunur okundu; tüm T5c.4 çıktıları yalnızca `benthic-ipp-m5c\results\m5c\t5c4_verify\` altına yazıldı.

---

## 1. Özet

- `src/benthic/models/*` (`gp.py` dahil), `experiments/m5/*`, `experiments/m5b/*`, mevcut spec'ler ve mevcut testlere **hiç dokunulmadan** IBV'den esinlenen harita geneli varyans azaltımı (`ibv_greedy`) eklendi.
- `src/benthic/ipp/ibv.py` modülü, `SparseGPClassifier`'ın değişimsel sonsal stratejisinden (`_model.variational_strategy.base_variational_strategy`, `fast_pred_var()` kapalı, `chunk_size=1024`) tam kovaryans bloklarını akışlı olarak çekip `float64`'te `u(c) = Σ_k Σ_{j∈R} (p_jk(1−p_jk))² · Cov_k(c,j)² / (Var_k(c) + τ²)` faydasını hesaplar.
- `Belief.extras` (varsayılan `None`), `IBVGreedyStrategy` (`make_strategy("ibv_greedy", ...)`) ve `run_mission(..., belief_hook=None)` eklendi; varsayılan değerlerle M5 koşularının bit düzeyinde özdeş kaldığı **T5c.4** ile doğrulandı.
- HMB pilot penceresinde (`hmb_p00`, `39,649` geçerli hücre, `K=3`, `torch_threads=2`, M5 arka planda çalışırken) refit başına IBV süresi **`5.10–5.19s` (`M=1024`)** / **`2.96s` (`M=512`)**, tepe bellek **`30.60 MiB`** Python tracemalloc / **`1256.4 MiB`** OS RSS (`+390.3 MiB` delta) olarak ölçüldü.

---

## 2. Değiştirilen ve Eklenen Dosyalar

Değiştirilen mevcut dosyalar:
- `src/benthic/ipp/strategies.py` (`+24 / -0`): `Belief.extras: dict[str, np.ndarray] | None = None`, `IBVGreedyStrategy`, `make_strategy("ibv_greedy", ...)`.
- `src/benthic/ipp/loop.py` (`+7 / -1`): `belief_hook` parametresi (varsayılan `None`).

Eklenen yeni dosyalar:
- `src/benthic/ipp/ibv.py`: `sample_reference_indices`, `compute_ibv_utility_from_moments`, `extract_svgp_var_and_cov`, `compute_ibv_map`, `IBVBeliefHook`.
- `src/benthic/experiments/m5c/{__init__,runner}.py`: M5 `make_model`'i yalnızca import eden `M5cRunJob`, `execute_m5c_job`, `build_m5c_jobs`, `run_m5c_jobs_parallel`.
- `configs/m5c.yaml`: ana klasörün `data/processed`, `results/m5`, `windows.csv` salt-okunur mutlak yolları + IBV ve GP ayarları (`tau_sq: 1.0` pilot öncesi yer tutucu).
- `tests/test_m5c_unit.py`: T5c.1, T5c.2, T5c.3, T5c.5, T5c.6 + iş üretici testi (6 test, CPU).
- `tests/test_m5c_data.py`: T5c.4 (`@pytest.mark.data`, 2 bitmiş M5 GP koşusu bit-düzeyinde doğrulama).
- `docs/reports/antigravity-m5c-ibv.md`: bu ara rapor.

---

## 3. Test Tablosu

| ID | Durum | Ölçülen | Beklenen | Tolerans |
|---|---|---|---|---|
| **T5c.1** | **PASS** | `K=1` (`[0.0232, 0.0192]`) ve `K=2` elle hesaplanan fayda değerleri birebir tuttu | Analitik / elle | `1e-12` |
| **T5c.2** | **PASS** | `extract_svgp_var_and_cov` (`chunk=16` & `chunk=1024`) GPyTorch tam yoğun sonsal kovaryansla eşit; `compute_ibv_map` gruplamadan bağımsız | GPyTorch tam kovaryans | `1e-6` |
| **T5c.3** | **PASS** | `u(c) >= 0` her yerde; öznitelik uzayında uzak nokta (`[25,25,25,25]`) referans içi noktadan (`[0,0,0,0]`) kesinlikle düşük fayda | `u >= 0`, `u_far < u_id` | `0` |
| **T5c.4** (`@pytest.mark.data`) | **PASS** | 2 bitmiş M5 GP koşusu (`bald_greedy_seed0`, `lawnmower_B8000_seed0`) × 17 satır × 15 M5 sütunu bit düzeyinde eşit (`0` fark) | Bit düzeyinde özdeş | `0` |
| **T5c.5** | **PASS** | Aynı tohumla `ibv_greedy` yörünge/maske/NLL bit düzeyinde özdeş; farklı tohum ve farklı `refit_index` için `R` değişir | Deterministik / ayrık | `0` |
| **T5c.6** | **PASS** | `DeepEnsemble` ile `IBV` → `TypeError`; `extras` içinde `"ibv"` yoksa → `ValueError` | Açık hata türleri | — |
| **M0–M5c Regresyon** | **PASS** | `uv run pytest -q`: **`127 passed, 16 deselected`** (M4/M5/M5b/M5c birim testlerinin tamamı yeşil, 112.25s) | Tüm birim testleri yeşil | — |
| **Ruff (M5c dosyaları)** | **PASS** | `All checks passed!` *(depo geneli notu bkz. §6)* | 0 hata | — |

---

## 4. T5c.4 Sonucu (2 Bitmiş M5 GP Koşusu, `torch_threads=2`, Tek Süreç)

Çıktılar yalnızca `C:\Users\reror\Desktop\benthic-ipp-m5c\results\m5c\t5c4_verify\` altına yazıldı (`belief_hook=None`, `extras=None`).

| # | M5 Koşusu | Satır | Son `nll` | Süre | 15 M5 Sütunu Bit Düzeyinde Eşit mi? |
|---:|---|---:|---:|---:|---|
| 1 | `offshore_half_moon_bay/hmb_e00/bald_greedy_seed0` | 17 | `0.853539` | `322.0s` | **EVET (0 fark)** |
| 2 | `offshore_half_moon_bay/hmb_e00/lawnmower_B8000_seed0` | 17 | `0.268022` | `255.0s` | **EVET (0 fark)** |

---

## 5. Tek HMB Pilot Penceresinde Refit Başına IBV Süre ve Bellek Ölçümü

- **Pencere:** `hmb_p00` (`200 × 200`, `39,649` geçerli hücre, `K = 3`, `17` öznitelik, `SparseGPClassifier(n_inducing=128)`, `400` gözlemle eğitildi, `torch_threads = 2`, M5 arka planda 9 süreçte çalışırken).
- **IBV süresi (refit başına):**
  - `M = 1024, chunk_size = 1024`: **`5.10–5.19 s / refit`** (17 refit × ~5.15s ≈ ~88s ek IBV süresi / 8000 m koşu; `u_min = 2.81e-5`, `u_max = 0.502`).
  - `M = 512, chunk_size = 1024`: **`2.96 s / refit`**.
- **Bellek (`M = 1024, chunk_size = 1024`):**
  - Python `tracemalloc` tepe: **`30.60 MiB`**
  - OS süreç RSS (`WorkingSetSize`): öncesi `806.2 MiB` → sonrası `1224.2 MiB`, tepe **`1256.4 MiB`** (**`+390.3 MiB`** tepe artışı; 9 paralel süreçte ~11 GiB toplam RSS — işlemci boşaldığında pilot aşamasında 60 koşu toplam süresi ve bellek tavanı kesinleştirilecek).

---

## 6. Komut Çıktıları (Kopyala-Yapıştır)

```text
=== RUFF (m5c touched files) ===
All checks passed!

=== PYTEST (all unit) ===
127 passed, 16 deselected, 16 warnings in 112.25s (0:01:52)

=== PYTEST (T5c.4 data) ===
tests/test_m5c_data.py::test_t5c_4_defaults_bit_exact_with_m5
[T5c.4 EXACT] offshore_half_moon_bay/hmb_e00/bald_greedy_seed0 rows=17 final_nll=0.853539 elapsed=322.0s
[T5c.4 EXACT] offshore_half_moon_bay/hmb_e00/lawnmower_seed0 rows=17 final_nll=0.268022 elapsed=255.0s
PASSED
1 passed, 2 warnings in 584.54s (0:09:44)
```

---

## 7. AÇIK SORULAR

1. **M5 WIP'den gelen tek depo-geneli `ruff` uyarısı (`scripts/m5_analyze.py:152`):** `E501 Line too long (102 > 100)` (M5 ara commit `d8b3771` kaynaklı); AG-11 izin listesi dışında olduğu için dokunulmadı. Dokunulan tüm M5c dosyaları `ruff` temizdir (`All checks passed!`).
2. **RAM bütçesi (`n_workers: 9` vs `4`–`6`):** Tek süreçte tepe RSS `1.26 GiB` (`+390 MiB` IBV bloğu); 9 süreç ~`11.3 GiB` RAM ister. Makinede 16 GiB RAM varsa tam deneyde `n_workers: 6` (veya `chunk_size: 512`) daha güvenli olabilir; pilot onayında netleştirilebilir.
3. **Adım 5–7 betikleri (`scripts/m5c_{pilot,run,analyze}.py`, `experiments/m5c/{analysis,plots}.py`):** M5 ve M5b tam koşuları bitip pilot onayı gelince eklenip çalıştırılacaktır.
