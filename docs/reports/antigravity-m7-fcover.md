# M7 Raporu — Öznitelik Uzayında Kapsama (`fcover_hybrid`)

- **Dal:** `antigravity/m7-fcover`
- **Çalışma ağacı:** `C:\Users\reror\Desktop\benthic-ipp-m7`
- **Spesifikasyon:** `docs/specs/07-feature-cover.md` (ön kayıt, kesinleşti 2026-12-14; SAPMA-1 `b3cae44`)
- **Tarih:** 2026-12-14
- **Durum:** Tamamlandı (180 / 180 koşu + 10 pilot/duyarlılık koşusu, 0 hata). Merge/push yapılmadı.

---

## 1. Test Sonuçları ve Doğrulama (T7.1–T7.6)

| Test | Kapsam | Sonuç |
|---|---|---|
| **T7.1 (sentetik)** (`tests/test_m7_unit.py`) | `u = entropy` genelleştirilmiş strateji vs `thesis_hybrid`, 5 tohum (`0..4`): bit-özdeş | GEÇTİ |
| **T7.1 (gerçek veri)** (`tests/test_m7_data.py`, `-m data`) | `hmb_p00`, tohum 0, B = 1500 m, GP: `waypoints`, `observed_mask`, `curve` bit-özdeş | GEÇTİ |
| **T7.2** (`tests/test_m7_unit.py`) | k-means aynı tohumla tekrarlanabilir; sahte etiketlerle değiştirilince atamalar özdeş | GEÇTİ |
| **T7.3** (`tests/test_m7_unit.py`) | `compute_delta([0, 10, 30], m=10)` = `[1.0, 0.5, 0.25]` | GEÇTİ |
| **T7.4** (`tests/test_m7_unit.py`) | Oyuncak dünya: yakın/örneklenmiş vs uzak/örneklenmemiş küme → `fcover_hybrid` uzak kümeyi seçer | GEÇTİ |
| **T7.5** (`tests/test_m7_unit.py`) | `cover_then_adapt` lawnmower aşaması `ρB = 4000 m` (±1 adım), geçişte gözlem maskesi korunur | GEÇTİ |
| **T7.6** (`tests/test_m7_data.py`, `-m data`) | Mevcut `ThesisHybridStrategy`, M5 `hmb_e00` tohum 0 B = 8000 `curve.csv` ile bit-özdeş | GEÇTİ |
| **M7 birim testleri** (`pytest tests/test_m7_unit.py -v`) | T7.1–T7.5 + `make_strategy` + küme kaplama | `6 passed, 2 warnings in 8.68s` |
| **M7 gerçek veri testleri** (`pytest tests/test_m7_data.py -m data -v -s`) | T7.1 (gerçek) + T7.6 | `2 passed, 2 warnings in 255.79s (0:04:15)` |
| **Tüm repo birim testleri** (`uv run pytest -q`) | M0–M7 tüm birim testleri (CPU) | `160 passed, 6 skipped, 21 deselected, 16 warnings in 95.81s (0:01:35)` |
| **Ruff** (`uv run ruff check src scripts tests`) | `src/`, `scripts/`, `tests/` | `All checks passed!` |

---

## 2. Pilot Sonuçları, K Duyarlılığı ve SAPMA Listesi

Pilot: `hmb_p00` ve `hmb_p01`, tohum 0, 3 strateji (`K = 32`), B = 8000 m (`6 çekirdek koşu`) + betimleyici `K ∈ {16, 64}` (`fcover_hybrid`, `4 koşu`) = 10 koşu (`7.41 dk`, 9 işçi, CPU; `results/m7/pilot_summary.json`).

| Strateji | Pilot Ort. Koşu Süresi (s) | Pilot Ort. Son NLL | 60 Koşu Tahmini (9 işçi, sa) |
|---|---:|---:|---:|
| `fcover_hybrid` | 283.46 | 0.3238 | 0.525 |
| `fcover_ent_hybrid` | 280.92 | 0.3285 | 0.520 |
| `cover_then_adapt` | 269.19 | 0.3150 | 0.499 |
| **Toplam (180 koşu, SAPMA-1)** | — | — | **1.544 sa** |

**`K` Duyarlılığı (`fcover_hybrid`, pilot pencereleri `hmb_p00` ve `hmb_p01`, tohum 0, B = 8000 m, betimleyici):**

| `K` | Ort. Son NLL | Ort. USGS Uyum (`acc`) | Ort. Gözlenen Küme | Ort. `π`-Kaplama |
|---:|---:|---:|---:|---:|
| 16 | 0.3272 | 0.8640 | 16.0 / 16 | 1.0000 |
| 32 | 0.3238 | 0.8646 | 31.0 / 32 | 0.9957 |
| 64 | 0.3324 | 0.8625 | 63.0 / 64 | 0.9966 |

- **DUR kuralları:** Boş küme yok (`0` boş küme); tam koşu tahmini `1.544 sa ≤ 8.0 sa` → GEÇTİ.
- **SAPMA listesi:**
  - **SAPMA-1 (sonuç öncesi onaylandı, spec §8 madde 4):** `1000 m × 1000 m` pencerede en geniş 2 şeritli lawnmower uzunluğu `3080–3602 m` olduğundan `ρB = 2000 m` (`B=4000`) ve `2750 m` (`B=5500`) sığmamaktadır. `cover_then_adapt` yalnızca `B = 8000` (`ρB = 4000 m`, 200 m transekt + 3800 m lawnmower) için koşuldu (60 koşu; toplam 180 koşu; Aile F' 5 test).
- **Tam koşu:** 180 / 180 koşu tamamlandı, 0 hata, duvar süresi **`1.51 sa`** (koşu başı ortalama `269.3 s`, 9 işçi, CPU). `results/m7/code_at_launch.patch` kaydedildi; koşu sürerken kaynak koda dokunulmadı.

---

## 3. Aile F — Birincil Testler (6 Test, Holm, α = 0.05)

Ölçüt: `nll` (T = 1, tüm geçerli hücreler). Analiz birimi pencere (`n = 20`, HMB 10 + Bodega Head 10; önce tohum `{0, 1, 2}` ortalaması). Test: eşleştirilmiş iki yönlü kesin Wilcoxon (`zero_method="zsplit"`). GA: pencere düzeyinde 10.000 bootstrap (tohum 42) **medyanın** %95 GA'sı. Eşdeğerlik bandı: `±0.01` nat.

| Karşıtlık | Bütçe (m) | Medyan Fark (nat) | Medyan %95 GA | Ortalama Fark (nat) | `n_neg/20` | HMB Medyan | Bodega Medyan | `p_raw` | `p_holm` | Eşdeğerlik (`±0.01`) |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| `fcover_hybrid − lawnmower` | 4000 | -0.0153 | `[-0.0317, -0.0073]` | -0.0250 | 16 | -0.0165 | -0.0153 | 0.0136 | 0.0681 | Hayır |
| `fcover_hybrid − lawnmower` | 5500 | -0.0147 | `[-0.0278, -0.0039]` | -0.0219 | 16 | -0.0173 | -0.0112 | 0.0032 | **0.0189** | Hayır |
| `fcover_hybrid − lawnmower` | 8000 | +0.0090 | `[+0.0006, +0.0122]` | +0.0063 | 6 | +0.0099 | +0.0017 | 0.0362 | 0.1449 | Hayır |
| `fcover_hybrid − thesis_hybrid` | 4000 | +0.0044 | `[-0.0046, +0.0105]` | +0.0026 | 7 | +0.0105 | -0.0046 | 0.5217 | 0.5217 | Hayır |
| `fcover_hybrid − thesis_hybrid` | 5500 | +0.0032 | `[-0.0006, +0.0106]` | +0.0048 | 6 | +0.0116 | -0.0000 | 0.0696 | 0.2087 | Hayır |
| `fcover_hybrid − thesis_hybrid` | 8000 | +0.0031 | `[-0.0020, +0.0067]` | +0.0022 | 7 | +0.0059 | -0.0026 | 0.1650 | 0.3299 | **Evet** |

---

## 4. Aile F' — Keşifsel Testler (5 Test, Ayrı Holm, SAPMA-1, α = 0.05)

| Karşıtlık | Bütçe (m) | Medyan Fark (nat) | Medyan %95 GA | Ortalama Fark (nat) | `n_neg/20` | HMB Medyan | Bodega Medyan | `p_raw` | `p_holm` | Eşdeğerlik (`±0.01`) |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| `fcover_ent_hybrid − fcover_hybrid` | 4000 | -0.0040 | `[-0.0144, +0.0061]` | -0.0056 | 12 | -0.0144 | +0.0041 | 0.1893 | 0.7074 | Hayır |
| `fcover_ent_hybrid − fcover_hybrid` | 5500 | -0.0061 | `[-0.0098, -0.0026]` | -0.0060 | 16 | -0.0065 | -0.0060 | 0.0027 | **0.0136** | **Evet** |
| `fcover_ent_hybrid − fcover_hybrid` | 8000 | -0.0014 | `[-0.0029, +0.0003]` | -0.0019 | 13 | -0.0015 | +0.0003 | 0.1769 | 0.7074 | **Evet** |
| `cover_then_adapt − lawnmower` | 8000 | +0.0004 | `[-0.0023, +0.0025]` | +0.0022 | 8 | +0.0012 | -0.0016 | 0.6477 | 1.0000 | **Evet** |
| `cover_then_adapt − thesis_hybrid` | 8000 | +0.0002 | `[-0.0112, +0.0058]` | -0.0019 | 10 | +0.0058 | -0.0112 | 0.6477 | 1.0000 | Hayır |

---

## 5. Betimleyiciler (Hipotez Testi Yok)

### 5.1 NLL, USGS Haritasıyla Uyum (`acc`), ECE ve Küme Kaplaması (`n = 20` Pencere Medyanı / Ort.)

| Strateji | Bütçe (m) | NLL (Medyan / Ort.) | USGS Uyum `acc` (Medyan / Ort.) | ECE (Medyan / Ort.) | Gözlenen Küme /32 (Medyan / Ort.) | `π`-Kaplama (Medyan / Ort.) | Not |
|---|---:|---:|---:|---:|---:|---:|---|
| `fcover_hybrid` | 4000 | 0.3200 / 0.3417 | 0.8702 / 0.8586 | 0.0161 / 0.0172 | 32.00 / 31.18 | 1.0000 / 0.9971 | — |
| `fcover_hybrid` | 5500 | 0.2949 / 0.3220 | 0.8807 / 0.8660 | 0.0131 / 0.0146 | 32.00 / 31.23 | 1.0000 / 0.9973 | — |
| `fcover_hybrid` | 8000 | 0.2842 / 0.3089 | 0.8838 / 0.8709 | 0.0114 / 0.0122 | 32.00 / 31.45 | 1.0000 / 0.9981 | — |
| `fcover_ent_hybrid` | 4000 | 0.3127 / 0.3361 | 0.8744 / 0.8610 | 0.0163 / 0.0171 | 31.67 / 31.17 | 0.9972 / 0.9939 | — |
| `fcover_ent_hybrid` | 5500 | 0.2884 / 0.3160 | 0.8838 / 0.8690 | 0.0119 / 0.0136 | 31.83 / 31.27 | 0.9991 / 0.9964 | — |
| `fcover_ent_hybrid` | 8000 | 0.2863 / 0.3070 | 0.8835 / 0.8724 | 0.0107 / 0.0118 | 32.00 / 31.40 | 1.0000 / 0.9979 | — |
| `cover_then_adapt` | 4000 | 0.3588 / 0.3667 | 0.8547 / 0.8505 | 0.0201 / 0.0229 | 31.17 / 30.83 | 0.9900 / 0.9829 | rota henüz lawnmower aşamasında (test yok) |
| `cover_then_adapt` | 5500 | 0.3165 / 0.3307 | 0.8699 / 0.8635 | 0.0162 / 0.0164 | 31.67 / 31.50 | 0.9988 / 0.9936 | geçiş sonrası (test yok, SAPMA-1) |
| `cover_then_adapt` | 8000 | 0.2729 / 0.3048 | 0.8863 / 0.8736 | 0.0109 / 0.0121 | 32.00 / 31.68 | 1.0000 / 0.9974 | — |
| `thesis_hybrid` (M5) | 4000 / 5500 / 8000 | 0.3080 / 0.2872 / 0.2788 | 0.8780 / 0.8837 / 0.8868 | 0.0142 / 0.0112 / 0.0102 | — | — | M5 referans |
| `lawnmower` (M5) | 4000 / 5500 / 8000 | 0.3588 / 0.3321 / 0.2721 | 0.8547 / 0.8644 / 0.8845 | 0.0201 / 0.0178 / 0.0094 | — | — | M5 referans |

### 5.2 Yayılım ve Yol Tekrarı Metrikleri (`src/benthic/analysis/spread.py`, `n = 20` Pencere Medyanı)

| Kaynak | Strateji | Gözlenen 200 m Blok /25 (4000 / 5500 / 8000 m) | Sınırlayıcı Kutu Oranı (4000 / 5500 / 8000 m) | Yol Tekrarı Oranı (4000 / 5500 / 8000 m) |
|---|---|---:|---:|---:|
| M7 | `fcover_hybrid` | 19.67 / 23.67 / 25.00 | 0.6413 / 0.6453 / 0.6554 | 0.0087 / 0.0196 / 0.0506 |
| M7 | `fcover_ent_hybrid` | 19.33 / 23.33 / 25.00 | 0.6413 / 0.6480 / 0.6568 | 0.0109 / 0.0243 / 0.0543 |
| M7 | `cover_then_adapt` | 14.33 / 18.00 / 23.33 | 1.0000 / 1.0000 / 1.0000 | 0.1139 / 0.0890 / 0.0685 |
| M5 | `thesis_hybrid` | 19.17 / 23.67 / 25.00 | 0.6205 / 0.6467 / 0.6548 | 0.0131 / 0.0235 / 0.0522 |
| M5 | `lawnmower` | 14.33 / 18.33 / 25.00 | 1.0000 / 1.0000 / 1.0000 | 0.1139 / 0.1801 / 0.0638 |

---

## 6. Şekil ve Çıktı Dosyaları

- Şekil: `results/figures/m7_nll_curves.png` (122.3 KB) — stratejilere göre NLL–mesafe eğrileri (`n = 20` pencere medyanı; M5 `lawnmower` ve `thesis_hybrid` dahil).
- Git dışı analiz çıktıları (`results/m7/`): `pilot_summary.json`, `code_at_launch.patch`, `run.log`, `full_run_log.csv`, `summary.csv`, `stats_familyF.csv`, `stats_familyF_prime.csv`, `spread_metrics.csv`.
