# M6 Raporu — Miyopik Olmayan Planlayıcı (`rollout_hybrid`)

- **Dal:** `antigravity/m6-rollout`
- **Çalışma ağacı:** `C:\Users\reror\Desktop\benthic-ipp-m6`
- **Spesifikasyon:** `docs/specs/06-rollout.md` (ön kayıt, kesinleşti 2026-12-14)
- **Tarih:** 2026-12-14
- **Durum:** Tamamlandı (180 / 180 koşu + 6 pilot, 0 hata, 0 SAPMA). Merge/push yapılmadı.

---

## 1. Test Sonuçları ve Doğrulama (T5r.1–T5r.6)

| Test | Kapsam | Sonuç |
|---|---|---|
| **T5r.1 (sentetik)** (`tests/test_m6_unit.py`) | `G=1, D=1` `rollout_hybrid` vs `thesis_hybrid` 5 tohum (`0..4`): `waypoints`, `observed_mask`, `curve` bit-özdeş | GEÇTİ |
| **T5r.1 (gerçek veri)** (`tests/test_m6_data.py`, `-m data`) | `hmb_p00`, tohum 0, B = 1500 m, GP: `waypoints`, `observed_mask`, `curve` bit-özdeş | GEÇTİ |
| **T5r.2** (`tests/test_m6_unit.py`) | Rollout (`L=0` ve `L=4`) gerçek `observed_mask` ve `_visited_blocks` durumunu değiştirmez | GEÇTİ |
| **T5r.3** (`tests/test_m6_unit.py`) | Oyuncak dünya: `D=1` yakın bloğu `(2, 1)`, `D=3` uzak koridoru seçer | GEÇTİ |
| **T5r.4** (`tests/test_m6_unit.py`) | `cheap_belief_update`: `η=0` ve `k=0` → değişmez; `η=0.5, k=1` → `0.5·p + 0.5·onehot` | GEÇTİ |
| **T5r.5** (`tests/test_m6_data.py`, `-m data`) | Mevcut `ThesisHybridStrategy`, M5 `hmb_e00` tohum 0 B = 8000 `curve.csv` ile bit-özdeş | GEÇTİ |
| **T5r.6** (`tests/test_m6_unit.py`) | Tüm 12 adayda benzetim mesafesi `L_h = D · replan_m` (`D ∈ {1, 3}`) | GEÇTİ |
| **M6 birim testleri** (`pytest tests/test_m6_unit.py -v`) | T5r.1–T5r.4, T5r.6 + `make_strategy` + `spread.py` | `7 passed, 2 warnings in 4.91s` |
| **M6 gerçek veri testleri** (`pytest tests/test_m6_data.py -m data -v -s`) | T5r.1 (gerçek) + T5r.5 | `2 passed, 2 warnings in 257.78s (0:04:17)` |
| **Tüm repo birim testleri** (`uv run pytest -q`) | M0–M6 tüm birim testleri (CPU) | `154 passed, 6 skipped, 19 deselected, 16 warnings in 90.70s (0:01:30)` |
| **Ruff** (`uv run ruff check src scripts tests`) | `src/`, `scripts/`, `tests/` | `All checks passed!` |

---

## 2. Pilot Sonuçları, Çalışma Zamanı ve SAPMA Listesi

Pilot: `hmb_p00` ve `hmb_p01`, tohum 0, 3 strateji, B = 8000 m (`6 koşu`, `n_workers = 9`, `torch_threads = 2`, CPU; `results/m6/pilot_summary.json`). Pilot duvar süresi: `4.88 dk`.

| Strateji | Pilot Ort. Koşu Süresi (s) | Pilot Ort. Yeniden Planlama (s) | Pilot Ort. Son NLL | 60 Koşu Tahmini (9 işçi, sa) |
|---|---:|---:|---:|---:|
| `rollout_hybrid` | 251.47 | 0.0273 | 0.3159 | 0.466 |
| `rollout_hybrid_d1` | 243.56 | 0.0042 | 0.3358 | 0.451 |
| `rollout_hybrid_lab` | 286.63 | 1.8943 | 0.3336 | 0.531 |
| **Toplam (180 koşu)** | — | — | — | **1.448 sa** |

- **DUR kuralı (a):** `rollout_hybrid_lab` ort. yeniden planlama = `1.894 s ≤ 10.0 s` → GEÇTİ (`_lab` korundu).
- **DUR kuralı (b):** Toplam tam koşu tahmini = `1.448 sa ≤ 8.0 sa` → GEÇTİ.
- **SAPMA listesi:** Yok (`[]`).
- **Tam koşu:** 180 / 180 koşu tamamlandı, 0 hata, duvar süresi **`1.70 sa`** (koşu başı ortalama `303.2 s`, 9 işçi, CPU). Koşu başlangıcındaki `git diff main` anlık görüntüsü `results/m6/code_at_launch.patch` dosyasına kaydedildi; koşu sürerken kaynak koda dokunulmadı.

---

## 3. Aile R — Birincil Testler (6 Test, Holm, α = 0.05)

Ölçüt: `nll` (T = 1, tüm geçerli hücreler). Analiz birimi pencere (`n = 20`, HMB 10 + Bodega Head 10; önce tohum `{0, 1, 2}` ortalaması). Test: eşleştirilmiş iki yönlü kesin Wilcoxon (`zero_method="zsplit"`). GA: pencere düzeyinde 10.000 bootstrap (tohum 42) **medyanın** %95 GA'sı. Eşdeğerlik bandı: `±0.01` nat.

| Karşıtlık | Bütçe (m) | Medyan Fark (nat) | Medyan %95 GA | Ortalama Fark (nat) | `n_neg/20` | HMB Medyan | Bodega Medyan | `p_raw` | `p_holm` | Eşdeğerlik (`±0.01`) |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| `rollout_hybrid − thesis_hybrid` | 4000 | -0.0002 | `[-0.0075, +0.0069]` | -0.0012 | 10 | +0.0052 | -0.0059 | 0.7285 | 1.0000 | **Evet** |
| `rollout_hybrid − thesis_hybrid` | 5500 | +0.0003 | `[-0.0027, +0.0058]` | +0.0021 | 10 | -0.0007 | +0.0010 | 0.6477 | 1.0000 | **Evet** |
| `rollout_hybrid − thesis_hybrid` | 8000 | -0.0024 | `[-0.0055, +0.0006]` | -0.0028 | 14 | -0.0044 | -0.0010 | 0.0696 | 0.2783 | **Evet** |
| `rollout_hybrid − lawnmower` | 4000 | -0.0147 | `[-0.0269, -0.0031]` | -0.0288 | 16 | -0.0208 | -0.0115 | 0.0004 | **0.0024** | Hayır |
| `rollout_hybrid − lawnmower` | 5500 | -0.0161 | `[-0.0329, -0.0068]` | -0.0246 | 17 | -0.0250 | -0.0111 | 0.0006 | **0.0029** | Hayır |
| `rollout_hybrid − lawnmower` | 8000 | -0.0016 | `[-0.0062, +0.0039]` | +0.0013 | 12 | -0.0017 | -0.0012 | 0.9273 | 1.0000 | **Evet** |

**Spec §6 ön kayıtlı kuralların sayısal durumu:**
- `rollout_hybrid − thesis_hybrid`: 0 / 3 anlamlı (`p_holm ≥ 0.2783`), 3 / 3 bütçede GA `±0.01` nat eşdeğerlik bandı içinde.
- `rollout_hybrid − lawnmower`: B = 4000 ve 5500 m'de Holm-anlamlı (`p_holm = 0.0024, 0.0029`); B = 8000 m'de anlamlı değil (`p_holm = 1.0000`) ve GA eşdeğerlik bandı içinde.

---

## 4. Aile R' — Keşifsel Testler (6 Test, Ayrı Holm, α = 0.05)

| Karşıtlık | Bütçe (m) | Medyan Fark (nat) | Medyan %95 GA | Ortalama Fark (nat) | `n_neg/20` | HMB Medyan | Bodega Medyan | `p_raw` | `p_holm` | Eşdeğerlik (`±0.01`) |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| `rollout_hybrid − rollout_hybrid_d1` | 4000 | -0.0031 | `[-0.0095, +0.0039]` | -0.0058 | 11 | -0.0008 | -0.0045 | 0.2611 | 1.0000 | **Evet** |
| `rollout_hybrid − rollout_hybrid_d1` | 5500 | -0.0016 | `[-0.0040, +0.0012]` | +0.0011 | 12 | -0.0031 | -0.0002 | 0.5706 | 1.0000 | **Evet** |
| `rollout_hybrid − rollout_hybrid_d1` | 8000 | -0.0037 | `[-0.0079, +0.0018]` | -0.0027 | 14 | -0.0047 | -0.0022 | 0.2305 | 1.0000 | **Evet** |
| `rollout_hybrid_d1 − thesis_hybrid` | 4000 | +0.0063 | `[-0.0034, +0.0119]` | +0.0046 | 9 | +0.0083 | -0.0018 | 0.2305 | 1.0000 | Hayır |
| `rollout_hybrid_d1 − thesis_hybrid` | 5500 | +0.0002 | `[-0.0074, +0.0061]` | +0.0010 | 10 | +0.0035 | -0.0072 | 0.9273 | 1.0000 | **Evet** |
| `rollout_hybrid_d1 − thesis_hybrid` | 8000 | -0.0026 | `[-0.0049, +0.0026]` | -0.0000 | 13 | -0.0031 | -0.0013 | 0.5706 | 1.0000 | **Evet** |

---

## 5. Betimleyiciler (Hipotez Testi Yok)

### 5.1 `rollout_hybrid_lab − rollout_hybrid` (`nll`, `n = 20` pencere)

| Bütçe (m) | Medyan Fark (nat) | Medyan %95 GA | Ortalama Fark (nat) | `n_neg/20` |
|---:|---:|---|---:|---:|
| 4000 | +0.0063 | `[+0.0008, +0.0148]` | +0.0191 | 5 |
| 5500 | +0.0043 | `[+0.0002, +0.0179]` | +0.0091 | 6 |
| 8000 | +0.0054 | `[+0.0029, +0.0110]` | +0.0051 | 5 |

### 5.2 NLL, USGS Haritasıyla Uyum (`acc`), ECE ve Yeniden Planlama Süresi (`t_plan_mean_s`)

Pencere düzeyinde (tohum ortalamalı `n = 20` pencere) medyan / ortalama değerler:

| Strateji | Bütçe (m) | NLL (Medyan / Ort.) | USGS Uyum `acc` (Medyan / Ort.) | ECE (Medyan / Ort.) | `t_plan_mean_s` (Medyan / Ort., s) |
|---|---:|---:|---:|---:|---:|
| `rollout_hybrid` | 4000 | 0.3126 / 0.3379 | 0.8744 / 0.8609 | 0.0169 / 0.0174 | 0.0394 / 0.0391 |
| `rollout_hybrid` | 5500 | 0.2947 / 0.3193 | 0.8829 / 0.8686 | 0.0134 / 0.0149 | 0.0336 / 0.0334 |
| `rollout_hybrid` | 8000 | 0.2753 / 0.3039 | 0.8894 / 0.8740 | 0.0112 / 0.0122 | 0.0283 / 0.0281 |
| `rollout_hybrid_d1` | 4000 | 0.3301 / 0.3437 | 0.8668 / 0.8581 | 0.0185 / 0.0192 | 0.0056 / 0.0057 |
| `rollout_hybrid_d1` | 5500 | 0.2893 / 0.3181 | 0.8869 / 0.8685 | 0.0098 / 0.0134 | 0.0049 / 0.0050 |
| `rollout_hybrid_d1` | 8000 | 0.2765 / 0.3067 | 0.8881 / 0.8726 | 0.0096 / 0.0122 | 0.0042 / 0.0043 |
| `rollout_hybrid_lab` | 4000 | 0.3500 / 0.3570 | 0.8606 / 0.8562 | 0.0176 / 0.0228 | 2.4517 / 2.4352 |
| `rollout_hybrid_lab` | 5500 | 0.3231 / 0.3283 | 0.8751 / 0.8651 | 0.0144 / 0.0166 | 2.2831 / 2.2871 |
| `rollout_hybrid_lab` | 8000 | 0.2788 / 0.3090 | 0.8866 / 0.8720 | 0.0113 / 0.0130 | 2.0208 / 2.0455 |
| `thesis_hybrid` (M5) | 4000 | 0.3080 / 0.3391 | 0.8780 / 0.8603 | 0.0142 / 0.0165 | — |
| `thesis_hybrid` (M5) | 5500 | 0.2872 / 0.3172 | 0.8837 / 0.8684 | 0.0112 / 0.0133 | — |
| `thesis_hybrid` (M5) | 8000 | 0.2788 / 0.3067 | 0.8868 / 0.8724 | 0.0102 / 0.0120 | — |
| `lawnmower` (M5) | 4000 | 0.3588 / 0.3667 | 0.8547 / 0.8505 | 0.0201 / 0.0229 | — |
| `lawnmower` (M5) | 5500 | 0.3321 / 0.3439 | 0.8644 / 0.8589 | 0.0178 / 0.0188 | — |
| `lawnmower` (M5) | 8000 | 0.2721 / 0.3026 | 0.8845 / 0.8731 | 0.0094 / 0.0112 | — |

### 5.3 Yayılım ve Yol Tekrarı Metrikleri (M6, M5 ve M5c Birlikte; `n = 20` Pencere Medyanı)

`src/benthic/analysis/spread.py` ile tüm stratejilerde (her hücre 60 koşu = 20 pencere × 3 tohum, önce pencere başına tohum ortalaması) hesaplandı:

| Kaynak | Strateji | Gözlenen 200 m Blok /25 (4000 / 5500 / 8000 m) | Sınırlayıcı Kutu Oranı (4000 / 5500 / 8000 m) | Yol Tekrarı Oranı (4000 / 5500 / 8000 m) |
|---|---|---:|---:|---:|
| M6 | `rollout_hybrid` | 17.83 / 20.67 / 23.33 | 0.5870 / 0.6413 / 0.6467 | 0.0174 / 0.0313 / 0.0692 |
| M6 | `rollout_hybrid_d1` | 17.67 / 20.00 / 23.00 | 0.5973 / 0.6393 / 0.6427 | 0.0218 / 0.0391 / 0.0740 |
| M6 | `rollout_hybrid_lab` | 17.17 / 19.50 / 22.83 | 0.5839 / 0.6300 / 0.6433 | 0.0240 / 0.0540 / 0.0889 |
| M5 | `thesis_hybrid` | 19.17 / 23.67 / 25.00 | 0.6205 / 0.6467 / 0.6548 | 0.0131 / 0.0235 / 0.0522 |
| M5 | `lawnmower` | 14.33 / 18.33 / 25.00 | 1.0000 / 1.0000 / 1.0000 | 0.1139 / 0.1801 / 0.0638 |
| M5 | `entropy_greedy` | 8.67 / 9.33 / 11.17 | 0.2813 / 0.3445 / 0.4132 | 0.1223 / 0.1585 / 0.2011 |
| M5 | `bald_greedy` | 8.33 / 10.33 / 11.50 | 0.3107 / 0.4116 / 0.4875 | 0.1240 / 0.1615 / 0.1963 |
| M5c | `ibv_greedy` | 8.50 / 10.33 / 12.17 | 0.2936 / 0.3913 / 0.5809 | 0.1651 / 0.1587 / 0.1724 |
| M5c | `ibv_v2` | 7.67 / 9.67 / 11.83 | 0.3058 / 0.3744 / 0.4979 | 0.1927 / 0.1957 / 0.2257 |
| M5c | `bv_greedy` | 8.33 / 9.33 / 10.83 | 0.2682 / 0.3444 / 0.4480 | 0.1480 / 0.1747 / 0.2155 |

---

## 6. Şekil ve Çıktı Dosyaları

- Şekil: `results/figures/m6_nll_curves.png` (121.0 KB) — stratejilere göre NLL–mesafe eğrileri (`n = 20` pencere medyanı; `rollout_hybrid` için IQR gölgeli, bütçe eşlenmiş `lawnmower` noktaları işaretli).
- Git dışı analiz çıktıları (`results/m6/`): `pilot_summary.json`, `code_at_launch.patch`, `run.log`, `full_run_log.csv`, `summary.csv`, `stats_familyR.csv`, `stats_familyR_prime.csv`, `descriptive_lab_vs_rollout.csv`, `spread_metrics.csv`.
