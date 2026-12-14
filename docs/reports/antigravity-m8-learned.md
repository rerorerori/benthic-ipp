# M8 Raporu — Görev İçi Öğrenmede Öğrenilmiş Temsiller (`Z`, `HZ`)

- **Dal:** `antigravity/m8-learned`
- **Çalışma ağacı:** `C:\Users\reror\Desktop\benthic-ipp-m8`
- **Spesifikasyon:** `docs/specs/08-learned-features.md` (ön kayıt, kesinleşti 2026-12-14; SAPMA-1)
- **Tarih:** 2026-12-14
- **Durum:** Tamamlandı (675 / 675 koşu + 8 pilot koşusu, 0 hata, 0 kapsam kesmesi). Merge/push yapılmadı.

---

## 1. Test Sonuçları ve Doğrulama (T8.1–T8.4)

| Test | Kapsam | Sonuç |
|---|---|---|
| **T8.1, T8.2, T8.4 (sentetik)** (`tests/test_m8_unit.py`) | Izgara hizalama, ızgara uyuşmazlığı hatası, `HZ[:, :, :17] == H` bit-özdeş, Z NaN hücrelerinin maskeden atılması, karo sızıntı yardımcısı | GEÇTİ (`3 passed, 5 warnings in 7.94s`) |
| **T8.1, T8.2 (gerçek veri)** (`tests/test_m8_data.py`, `-m data`) | `hmb_e02` ve `bodega_e00`: `features.tif` ↔ `ssl_depth_bs.tif` ızgara özdeşliği, `HZ[:17] == H` bit-özdeş | GEÇTİ (`1 passed in 4.27s`) |
| **T8.3 (gerçek veri)** (`tests/test_m8_data.py`, `-m data`) | `feature_set="H"` ile `hmb_e02` tohum 0: M5 `lawnmower` B=4000 ve `thesis_hybrid` B=8000 `curve.csv` ile bit-özdeş | GEÇTİ |
| **Tüm repo birim testleri** (`uv run pytest -q`) | M0–M8 tüm birim testleri (CPU) | `157 passed, 6 skipped, 21 deselected, 19 warnings in 82.98s (0:01:22)` |
| **Ruff** (`uv run ruff check src scripts tests`) | `src/`, `scripts/`, `tests/` | `All checks passed!` |

---

## 2. Pilot Sonuçları, Çalışma Zamanı ve SAPMA Listesi

Pilot: `hmb_p00` ve `hmb_p01`, tohum 0, `Z` ve `HZ`, `lawnmower` B = 8000 + `thesis_hybrid` (`8 koşu`, `4.41 dk`, 9 işçi, CPU; `results/m8/pilot_summary.json`).

| Öznitelik Seti | Bant | Pilot Ort. Koşu Süresi (s) | Pilot Ort. Refit Süresi (s) | Son NLL Sonlu mu? |
|---|---:|---:|---:|---|
| `Z` (`ssl_depth_bs.tif`) | 32 | 243.46 | 10.02 | Evet (4/4) |
| `HZ` (`H + Z`) | 49 | 253.62 | 10.65 | Evet (4/4) |

- **Tam koşu tahmini (675 koşu, 9 işçi, CPU):** **`4.412 sa`** (`≤ 10.0 sa` → kapsam kesmesi yok, 3 strateji ve 3 tohum korundu).
- **SAPMA listesi:**
  - **SAPMA-1 (sonuç öncesi onaylandı, spec §8 madde 2):** 5 değerlendirme penceresinde (`hmb_e00`, `hmb_e01`, `hmb_e07`, `bodega_e05`, `bodega_e09`) `H_valid ∩ Z_finite` kesişimi `H_valid`'den %3.00–4.82 farklı olduğu için bu 5 pencerede `H` koşuları (`lawnmower` 3 bütçe + `thesis_hybrid` + `entropy_greedy`, 3 tohum = `75 koşu`) `H_intersect` altında kesişim maskesiyle yeniden koşuldu (`results/m8/runs/gp/H_intersect/...`). Diğer 15 sıfır-fark penceresinde M5 `H` koşuları kullanıldı.
- **Tam koşu:** **675 / 675** koşu (`300 Z + 300 HZ + 75 H_intersect`) tamamlandı, 0 hata, duvar süresi **`4.43 sa`** (koşu başı ortalama `211.8 s`, 9 işçi, CPU). `results/m8/code_at_launch.patch` kaydedildi; koşu sürerken kaynak koda dokunulmadı.

---

## 3. Hücre Kesişimi (T8.1 / T8.4), `H_intersect − H_m5` ve Sızıntı Raporu (§2)

### 3.1 T8.1 / T8.4 — Pencere Başına Atılan Hücre Oranı (`H_valid` vs `H_valid ∩ Z_finite`)

| Rol | Pencere | `n_h_valid` | `n_inter` | Atılan Hücre | Atılan Oran |
|---|---|---:|---:|---:|---:|
| pilot | `hmb_p00` | 39.649 | 39.495 | 154 | %0.39 |
| pilot | `hmb_p01` | 39.962 | 39.909 | 53 | %0.13 |
| eval | `hmb_e00` | 38.688 | 37.168 | 1.520 | %3.93 |
| eval | `hmb_e01` | 38.335 | 36.488 | 1.847 | %4.82 |
| eval | `hmb_e07` | 38.813 | 36.967 | 1.846 | %4.76 |
| eval | `bodega_e05` | 38.378 | 36.875 | 1.503 | %3.92 |
| eval | `bodega_e09` | 36.805 | 35.700 | 1.105 | %3.00 |
| eval | *(Diğer 15 değerlendirme penceresi)* | — | — | **0** | **%0.00** |

### 3.2 Betimleyici: 5 Pencerede `H_intersect − H_m5` NLL Farkı (SAPMA-1)

| Strateji | Bütçe 4000 m (Medyan / Ort.) | Bütçe 5500 m (Medyan / Ort.) | Bütçe 8000 m (Medyan / Ort.) |
|---|---:|---:|---:|
| `lawnmower` | +0.0090 / +0.0082 | -0.0057 / -0.0012 | +0.0029 / +0.0007 |
| `thesis_hybrid` | +0.0005 / -0.0048 | +0.0101 / -0.0023 | +0.0041 / -0.0035 |
| `entropy_greedy` | +0.0717 / +0.1128 | +0.0952 / +0.1785 | +0.0093 / -0.0413 |

### 3.3 Sızıntı Raporu (§2) — HMB Değerlendirme Pencereleri ↔ M2b CAE Karo Kesişimi

Bodega Head'i kodlayıcı hiç görmemiştir (kesişim `%0.0`). HMB değerlendirme pencerelerinin `tiles_offshore_half_moon_bay.csv` (16×16 piksel karolar) ile piksel kesişim oranları:

| Pencere | `train` | `val` | `train ∪ val` (CAE gördü, etiketsiz) | `test` |
|---|---:|---:|---:|---:|
| `hmb_e00` | 0.5764 | 0.0000 | 0.5764 | 0.1536 |
| `hmb_e01` | 0.3104 | 0.3344 | 0.6448 | 0.0000 |
| `hmb_e02` | 0.0000 | 0.4048 | 0.4048 | 0.3344 |
| `hmb_e03` | 0.4048 | 0.3344 | 0.7392 | 0.0000 |
| `hmb_e04` | 0.3192 | 0.1748 | 0.4940 | 0.2116 |
| `hmb_e05` | 0.7744 | 0.0000 | 0.7744 | 0.0000 |
| `hmb_e06` | 0.0000 | 0.0000 | 0.0000 | 0.8096 |
| `hmb_e07` | 0.0000 | 0.7296 | 0.7296 | 0.0000 |
| `hmb_e08` | 0.1900 | 0.3896 | 0.5796 | 0.1932 |
| `hmb_e09` | 0.8096 | 0.0000 | 0.8096 | 0.0000 |

---

## 4. Aile L — Birincil Testler (`lawnmower`, 6 Test, Holm, α = 0.05)

Ölçüt: `nll` (T = 1, kesişim hücre kümesi, `n = 20` pencere; tohum `{0, 1, 2}` ortalamalı). Test: kesin iki yönlü Wilcoxon (`zsplit`). GA: 10.000 bootstrap (tohum 42) **medyanın** %95 GA'sı. Eşdeğerlik bandı: `±0.01` nat.

| Karşıtlık | Bütçe (m) | Medyan Fark (nat) | Medyan %95 GA | Ortalama Fark (nat) | `n_neg/20` | HMB Medyan | Bodega Medyan | `p_raw` | `p_holm` | Eşdeğerlik (`±0.01`) |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| `lawnmower: Z − H` | 4000 | +0.2816 | `[+0.2180, +0.3215]` | +0.2660 | 0 | +0.3056 | +0.2180 | 2e-6 | **1.1e-5** | Hayır |
| `lawnmower: Z − H` | 5500 | +0.2412 | `[+0.1952, +0.2729]` | +0.2392 | 0 | +0.2916 | +0.1952 | 2e-6 | **1.1e-5** | Hayır |
| `lawnmower: Z − H` | 8000 | +0.2143 | `[+0.1573, +0.2450]` | +0.2040 | 0 | +0.2450 | +0.1743 | 2e-6 | **1.1e-5** | Hayır |
| `lawnmower: HZ − H` | 4000 | +0.0283 | `[+0.0190, +0.0488]` | +0.0328 | 2 | +0.0213 | +0.0441 | 1.9e-5 | **5.7e-5** | Hayır |
| `lawnmower: HZ − H` | 5500 | +0.0168 | `[+0.0125, +0.0238]` | +0.0138 | 4 | +0.0206 | +0.0143 | 0.0049 | **0.0049** | Hayır |
| `lawnmower: HZ − H` | 8000 | +0.0087 | `[+0.0036, +0.0186]` | +0.0117 | 4 | +0.0065 | +0.0156 | 0.0002 | **0.0004** | Hayır |

**Spec §6 yönlü beklenti kontrolü (sayısal):**
- `Z − H > 0`: tüm 3 bütçede ve her iki bölgede (`HMB` ve `Bodega`) `> 0` (`n_neg = 0/20`, `p_holm = 1.1e-5`).
- `HZ − H` (`±0.02` içinde beklentisi): B = 4000 m medyan `+0.0283` nat (`> 0.02`), B = 5500 m `+0.0168` nat (`≤ 0.02`), B = 8000 m `+0.0087` nat (`≤ 0.02`); tüm 3 bütçede `p_holm ≤ 0.0049` (HZ > H).

---

## 5. Aile L' — Keşifsel Etkileşim Testleri (12 Test, Ayrı Holm, α = 0.05)

| Karşıtlık | Bütçe (m) | Medyan Fark (nat) | Medyan %95 GA | Ortalama Fark (nat) | `n_neg/20` | HMB Medyan | Bodega Medyan | `p_raw` | `p_holm` | Eşdeğerlik (`±0.01`) |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| `[thesis_hybrid − lm]_Z − [thesis_hybrid − lm]_H` | 4000 | -0.0302 | `[-0.0581, +0.0123]` | -0.0354 | 12 | -0.0446 | -0.0107 | 0.0583 | 0.6408 | Hayır |
| `[thesis_hybrid − lm]_Z − [thesis_hybrid − lm]_H` | 5500 | -0.0163 | `[-0.0381, -0.0010]` | -0.0245 | 14 | -0.0233 | -0.0092 | 0.0049 | 0.0583 | Hayır |
| `[thesis_hybrid − lm]_Z − [thesis_hybrid − lm]_H` | 8000 | +0.0059 | `[-0.0120, +0.0170]` | -0.0029 | 9 | +0.0150 | +0.0001 | 0.9563 | 1.0000 | Hayır |
| `[thesis_hybrid − lm]_HZ − [thesis_hybrid − lm]_H` | 4000 | -0.0044 | `[-0.0116, +0.0146]` | -0.0061 | 11 | -0.0081 | +0.0016 | 0.7562 | 1.0000 | Hayır |
| `[thesis_hybrid − lm]_HZ − [thesis_hybrid − lm]_H` | 5500 | -0.0010 | `[-0.0078, +0.0116]` | +0.0035 | 10 | -0.0033 | +0.0059 | 0.8408 | 1.0000 | Hayır |
| `[thesis_hybrid − lm]_HZ − [thesis_hybrid − lm]_H` | 8000 | -0.0012 | `[-0.0133, +0.0062]` | -0.0031 | 10 | +0.0001 | -0.0015 | 0.4091 | 1.0000 | Hayır |
| `[entropy_greedy − lm]_Z − [entropy_greedy − lm]_H` | 4000 | -0.0129 | `[-0.1232, +0.2904]` | +0.0790 | 10 | +0.0304 | -0.0574 | 0.6215 | 1.0000 | Hayır |
| `[entropy_greedy − lm]_Z − [entropy_greedy − lm]_H` | 5500 | -0.0025 | `[-0.0828, +0.1296]` | +0.0127 | 10 | +0.0529 | -0.0752 | 0.8124 | 1.0000 | Hayır |
| `[entropy_greedy − lm]_Z − [entropy_greedy − lm]_H` | 8000 | +0.0336 | `[-0.0357, +0.1982]` | +0.0825 | 9 | +0.1516 | -0.0240 | 0.3118 | 1.0000 | Hayır |
| `[entropy_greedy − lm]_HZ − [entropy_greedy − lm]_H` | 4000 | +0.0281 | `[-0.1355, +0.4043]` | +0.1214 | 9 | +0.0042 | +0.0572 | 0.3488 | 1.0000 | Hayır |
| `[entropy_greedy − lm]_HZ − [entropy_greedy − lm]_H` | 5500 | -0.0153 | `[-0.1414, +0.2048]` | +0.0981 | 11 | +0.0002 | -0.0302 | 0.7012 | 1.0000 | Hayır |
| `[entropy_greedy − lm]_HZ − [entropy_greedy − lm]_H` | 8000 | -0.0162 | `[-0.0880, +0.2503]` | +0.1487 | 11 | +0.0160 | -0.0229 | 0.4524 | 1.0000 | Hayır |

---

## 6. Betimleyiciler (Bölge Bazında, USGS Uyum `acc`, ECE ve Refit Süresi)

### 6.1 Bölge Bazında Pencere Medyan NLL (`n = 10` Pencere / Bölge)

| Bölge | Set | Strateji | B = 4000 m | B = 5500 m | B = 8000 m |
|---|---|---|---:|---:|---:|
| **Bodega Head** (kodlayıcı görmedi) | `H` | `lawnmower` / `thesis_hybrid` / `entropy_greedy` | 0.3605 / 0.3001 / 0.6624 | 0.3391 / 0.2847 / 0.5392 | 0.2789 / 0.2711 / 0.4914 |
| **Bodega Head** (kodlayıcı görmedi) | `HZ` | `lawnmower` / `thesis_hybrid` / `entropy_greedy` | 0.4031 / 0.3433 / 0.6862 | 0.3528 / 0.2981 / 0.6434 | 0.2932 / 0.2795 / 0.5454 |
| **Bodega Head** (kodlayıcı görmedi) | `Z` | `lawnmower` / `thesis_hybrid` / `entropy_greedy` | 0.6002 / 0.5008 / 0.7916 | 0.5669 / 0.4693 / 0.6492 | 0.4696 / 0.4528 / 0.5860 |
| **Half Moon Bay** | `H` | `lawnmower` / `thesis_hybrid` / `entropy_greedy` | 0.3430 / 0.3047 / 0.5505 | 0.3099 / 0.2883 / 0.5342 | 0.2757 / 0.2809 / 0.4065 |
| **Half Moon Bay** | `HZ` | `lawnmower` / `thesis_hybrid` / `entropy_greedy` | 0.3632 / 0.3392 / 0.6363 | 0.3355 / 0.3049 / 0.5872 | 0.2846 / 0.2843 / 0.4491 |
| **Half Moon Bay** | `Z` | `lawnmower` / `thesis_hybrid` / `entropy_greedy` | 0.6466 / 0.6092 / 0.8850 | 0.5980 / 0.5720 / 0.8753 | 0.5232 / 0.5481 / 0.8452 |

### 6.2 Havuzlanmış (`n = 20`) NLL, USGS Haritasıyla Uyum (`acc`), ECE ve `t_refit_mean_s`

| Set | Strateji | Bütçe (m) | NLL (Medyan / Ort.) | USGS Uyum `acc` (Medyan / Ort.) | ECE (Medyan / Ort.) | `t_refit_mean_s` (Medyan / Ort., s) |
|---|---|---:|---:|---:|---:|---:|
| `H` | `lawnmower` | 4000 / 5500 / 8000 | 0.3556 / 0.3270 / 0.2757 | 0.8547 / 0.8675 / 0.8837 | 0.0201 / 0.0185 / 0.0103 | 5.06 / 6.61 / 8.73 *(5 pencere)* |
| `H` | `thesis_hybrid` | 4000 / 5500 / 8000 | 0.3047 / 0.2873 / 0.2760 | 0.8780 / 0.8821 / 0.8864 | 0.0153 / 0.0111 / 0.0105 | 5.23 / 6.97 / 9.75 *(5 pencere)* |
| `H` | `entropy_greedy` | 4000 / 5500 / 8000 | 0.5818 / 0.5342 / 0.4307 | 0.7873 / 0.8014 / 0.8357 | 0.0637 / 0.0627 / 0.0358 | 5.72 / 7.54 / 9.98 *(5 pencere)* |
| `HZ` | `lawnmower` | 4000 / 5500 / 8000 | 0.3752 / 0.3493 / 0.2870 | 0.8469 / 0.8578 / 0.8816 | 0.0236 / 0.0168 / 0.0129 | 5.79 / 7.71 / 11.03 |
| `HZ` | `thesis_hybrid` | 4000 / 5500 / 8000 | 0.3392 / 0.3037 / 0.2796 | 0.8653 / 0.8785 / 0.8834 | 0.0162 / 0.0115 / 0.0111 | 6.28 / 8.14 / 11.24 |
| `HZ` | `entropy_greedy` | 4000 / 5500 / 8000 | 0.6598 / 0.6434 / 0.5115 | 0.7596 / 0.7893 / 0.8126 | 0.0723 / 0.0606 / 0.0422 | 7.64 / 9.82 / 13.45 |
| `Z` | `lawnmower` | 4000 / 5500 / 8000 | 0.6380 / 0.5725 / 0.5026 | 0.7472 / 0.7611 / 0.8009 | 0.0473 / 0.0453 / 0.0322 | 5.63 / 7.42 / 10.69 |
| `Z` | `thesis_hybrid` | 4000 / 5500 / 8000 | 0.5274 / 0.5021 / 0.4859 | 0.7797 / 0.7892 / 0.7956 | 0.0350 / 0.0342 / 0.0277 | 6.05 / 7.90 / 10.91 |
| `Z` | `entropy_greedy` | 4000 / 5500 / 8000 | 0.8503 / 0.8472 / 0.7210 | 0.6961 / 0.7186 / 0.7456 | 0.1064 / 0.1021 / 0.0767 | 7.30 / 9.44 / 13.04 |

---

## 7. Şekil ve Çıktı Dosyaları

- Şekil: `results/figures/m8_nll_curves.png` (123.7 KB) — `H`, `Z`, `HZ` için `lawnmower` ve `thesis_hybrid` pencere medyan NLL–mesafe eğrileri (`n = 20`).
- Git dışı analiz çıktıları (`results/m8/`): `pilot_summary.json`, `code_at_launch.patch`, `run.log`, `full_run_log.csv`, `summary.csv`, `stats_familyL.csv`, `stats_familyL_prime.csv`, `mask_drop_audit.csv`, `hmb_tile_leakage.csv`, `descriptive_h_intersect_vs_m5.csv`.
