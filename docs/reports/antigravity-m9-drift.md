# Rapor — `antigravity/m9-drift` (AG-17 / M9: Sentetik Seyir Kayması)

- **Tarih:** 2026-12-14
- **Dal / Worktree:** `antigravity/m9-drift` (`C:/Users/reror/Desktop/benthic-ipp-m9`, taban: `main` @ `540f78e`)
- **Spec:** `docs/specs/09-nav-drift.md` (ön kayıt, KESİN 2026-12-14; §8 SAPMA-1 dahil)
- **Durum:** Tamamlandı (480/480 koşu, 0 hata; analiz ve şekil üretildi).

---

## 1. Değiştirilen / Eklenen Dosyalar

- `src/benthic/ipp/drift.py` — `DriftModel`, `DriftTracker`, `PaddedLabelGrid` (SAPMA-1), `step_vehicle_with_drift`
- `src/benthic/ipp/loop.py` — iki çerçeveli gözlem eşleştirmesi (`drift_model=None` veya `kappa=0` iken bit-özdeş hızlı yol; `curve.csv`'ye `drift_m`, `n_lost_true`, `n_lost_est`, `n_obs_events`, `frac_mislabeled` ve `trajectory.npz`'ye `true_waypoints` eklendi)
- `configs/m9.yaml` — M9 deney konfigürasyonu (`kappa ∈ {0.001, 0.005}`, `sigma_theta_deg_per_sqrt_km: 10.0`, `drift_seed_offset: 20000`, `n_workers: 9`, `torch_threads: 2`)
- `src/benthic/experiments/m9/{__init__.py,runner.py,analysis.py}` — pilot + tam koşu yürütücüsü ve §6 istatistiksel analiz / çizim modülü
- `scripts/m9_run.py`, `scripts/m9_analyze.py` — CLI giriş noktaları
- `tests/test_m9_unit.py`, `tests/test_m9_data.py` — T9.1–T9.5 ve SAPMA-1 birim testi
- `results/figures/m9_nll_curves.png` — NLL–mesafe eğrileri (117.4 KB)
- `docs/reports/antigravity-m9-drift.md` — bu rapor

> Koşu başlangıcındaki `git diff main` çıktısı `results/m9/code_at_launch.patch` olarak kaydedildi; tam koşu süresince kaynak kod değiştirilmedi.

---

## 2. Test ve Kod Kalitesi Sonuçları

Tüm testler SAPMA-1 uygulandıktan sonra ve tam koşu başlamadan önce koşuldu:

| Kontrol | Komut | Sonuç |
|---|---|---|
| Lint | `uv run ruff check src scripts tests` | `All checks passed!` |
| M9 birim testleri (T9.2–T9.5 + SAPMA-1) | `uv run pytest tests/test_m9_unit.py -v` | **5 passed** (`4.63 s`) |
| M9 gerçek veri testi (T9.1, κ=0 bit-özdeşlik) | `uv run pytest tests/test_m9_data.py -m data -v` | **1 passed** (`342.46 s`; `hmb_e00`, s0, B=8000 `lawnmower` ve `thesis_hybrid` M5 ile bit-özdeş) |
| Tüm repo birim testleri | `uv run pytest -q` | **168 passed, 6 skipped, 24 deselected** (`80.30 s`) |

---

## 3. Pilot Sonuçları ve SAPMA-1

### SAPMA-1 (Onaylandı — Spec 09 §8 Madde 1)
İlk pilotta (`κ = 0.005`, `B = 8000`, tohum 0, 4 koşu) yalnızca 1 km pencere içi etiketler kullanıldığında `lawnmower` koşularında gözlem kaybı `%24.32–25.30` çıktı ve §4 kapısını (`≤ %20`) aştı. Onaylanan Seçenek 1 (SAPMA-1) ile pencere dışına düşen gerçek hücrelerin etiketi tam bloğun referans `label.tif` rasterinden okundu (`PaddedLabelGrid`, 20 hücre = 100 m tampon); tahmini çerçeve, planlayıcı, maske, model girdisi ve değerlendirme hücreleri değiştirilmedi.

### Eski vs. Yeni (SAPMA-1) Pilot Karşılaştırması

| Pencere | Strateji | Eski Kayıp (%) | Eski `n_lost_true` / `n_lost_est` / `n_obs` | Yeni Kayıp (%) | Yeni `n_lost_true` / `n_lost_est` / `n_obs` | Yeni `|e|` (m) | Yeni Yanlış Etiket (%) | Yeni NLL | Süre (s) |
|---|---|---:|---|---:|---|---:|---:|---:|---:|
| `hmb_p00` | `lawnmower` | 25.30 | 456 / 8 / 1370 | **1.36** | 16 / 8 / 1737 | 39.92 | 29.42 | 0.6182 | 162.9 |
| `hmb_p01` | `lawnmower` | 24.32 | 443 / 3 / 1388 | **0.43** | 5 / 3 / 1844 | 39.92 | 16.92 | 0.3176 | 166.5 |
| `hmb_p00` | `thesis_hybrid` | 0.68 | 5 / 8 / 1891 | **0.68** | 5 / 8 / 1891 | 39.92 | 34.74 | 0.6809 | 170.4 |
| `hmb_p01` | `thesis_hybrid` | 0.27 | 3 / 2 / 1822 | **0.27** | 3 / 2 / 1822 | 39.92 | 15.86 | 0.3450 | 164.0 |

### Yeni Pilot Özeti (`results/m9/pilot_summary.json`)
- **Duvar saati süresi (4 koşu, 9 işçi):** `175.48 s` (`2.92 dk`); ortalama koşu süresi: `165.95 s`
- **Koşu başına en yüksek gözlem kaybı:** `1.36%` (`≤ 20%` kapısı GEÇTİ); genel kayıp: `0.68%`
- **480 koşu süre tahmini:** `2.01 saat` (`≤ 8.0 saat` kapısı GEÇTİ)

---

## 4. Tam Koşu Özeti

- **Tamamlanan koşu:** `480 / 480` (`2 κ × 20 değerlendirme penceresi × 3 tohum × (lawnmower 3 bütçe + thesis_hybrid)`)
- **Hata sayısı:** `0`
- **Toplam duvar saati süresi:** `2.26 saat` (`9 işçi`, `torch_threads = 2`, CPU; ortalama aktif koşu süresi `150.8 s`)
- **M5 taban koşuları (`κ = 0`):** yeniden koşulmadı; `results/m5/runs/gp/` dizininden okundu.

---

## 5. İstatistiksel Testler (Spec 09 §6)

Birincil ölçüt `nll` (pencere başına 3 tohum ortalaması; iki bölge birlikte, `n = 20`). Kesin iki yönlü Wilcoxon (`zsplit`), aile içi Holm düzeltmesi, etki büyüklüğü farkların medyanı, medyanın bootstrap %95 GA'sı (`10 000`, tohum `42`), eşdeğerlik bandı `±0.01 nat`.

### 5.1. Aile N (Birincil, 12 test): `[strateji]_κ − [strateji]_0`

Kaynak: `results/m9/stats_familyN.csv`

| Strateji | κ | B (m) | Medyan Fark | Ort. Fark | %95 GA (Medyan) | `n_neg`/20 | HMB Medyan | Bodega Medyan | `p_raw` | `p_holm` | Eşdeğerlik (`±0.01`) |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| `lawnmower` | 0.001 | 4000 | +0.0044 | +0.0047 | [+0.0004, +0.0117] | 5 | +0.0079 | +0.0008 | 0.036234 | **0.036234** | Hayır |
| `lawnmower` | 0.001 | 5500 | +0.0160 | +0.0166 | [+0.0107, +0.0231] | 1 | +0.0269 | +0.0116 | 0.000004 | **0.000023** | Hayır |
| `lawnmower` | 0.001 | 8000 | +0.0280 | +0.0339 | [+0.0197, +0.0420] | 0 | +0.0459 | +0.0191 | 0.000002 | **0.000023** | Hayır |
| `lawnmower` | 0.005 | 4000 | +0.0818 | +0.0962 | [+0.0707, +0.1114] | 1 | +0.1212 | +0.0592 | 0.000004 | **0.000023** | Hayır |
| `lawnmower` | 0.005 | 5500 | +0.1023 | +0.1223 | [+0.0811, +0.1429] | 0 | +0.1784 | +0.0811 | 0.000002 | **0.000023** | Hayır |
| `lawnmower` | 0.005 | 8000 | +0.1535 | +0.1685 | [+0.1123, +0.2023] | 0 | +0.2259 | +0.1070 | 0.000002 | **0.000023** | Hayır |
| `thesis_hybrid` | 0.001 | 4000 | +0.0135 | +0.0164 | [+0.0071, +0.0293] | 4 | +0.0323 | +0.0071 | 0.000105 | **0.000210** | Hayır |
| `thesis_hybrid` | 0.001 | 5500 | +0.0184 | +0.0239 | [+0.0092, +0.0359] | 2 | +0.0403 | +0.0066 | 0.000019 | **0.000057** | Hayır |
| `thesis_hybrid` | 0.001 | 8000 | +0.0349 | +0.0381 | [+0.0266, +0.0448] | 0 | +0.0457 | +0.0284 | 0.000002 | **0.000023** | Hayır |
| `thesis_hybrid` | 0.005 | 4000 | +0.0955 | +0.1214 | [+0.0677, +0.1575] | 0 | +0.1783 | +0.0642 | 0.000002 | **0.000023** | Hayır |
| `thesis_hybrid` | 0.005 | 5500 | +0.1039 | +0.1350 | [+0.0830, +0.1666] | 0 | +0.1732 | +0.0796 | 0.000002 | **0.000023** | Hayır |
| `thesis_hybrid` | 0.005 | 8000 | +0.1402 | +0.1686 | [+0.1046, +0.2005] | 0 | +0.2155 | +0.1028 | 0.000002 | **0.000023** | Hayır |

### 5.2. Aile N' (6 test, Holm ayrı): `[thesis_hybrid − lawnmower]_κ − [thesis_hybrid − lawnmower]_0`

Kaynak: `results/m9/stats_familyN_prime.csv`

| κ | B (m) | Medyan Fark | Ort. Fark | %95 GA (Medyan) | `n_neg`/20 | HMB Medyan | Bodega Medyan | `p_raw` | `p_holm` | Eşdeğerlik (`±0.01`) |
|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| 0.001 | 4000 | +0.0128 | +0.0117 | [+0.0026, +0.0199] | 5 | +0.0199 | +0.0006 | 0.005581 | **0.033485** | Hayır |
| 0.001 | 5500 | +0.0033 | +0.0073 | [-0.0047, +0.0125] | 9 | +0.0099 | -0.0047 | 0.105398 | 0.421593 | Hayır |
| 0.001 | 8000 | +0.0066 | +0.0042 | [+0.0008, +0.0144] | 5 | +0.0066 | +0.0047 | 0.153646 | 0.460939 | Hayır |
| 0.005 | 4000 | +0.0176 | +0.0252 | [+0.0040, +0.0349] | 5 | +0.0176 | +0.0171 | 0.036234 | 0.181170 | Hayır |
| 0.005 | 5500 | +0.0040 | +0.0128 | [-0.0132, +0.0159] | 8 | +0.0068 | -0.0083 | 0.452375 | 0.860867 | Hayır |
| 0.005 | 8000 | -0.0072 | +0.0001 | [-0.0148, +0.0017] | 13 | +0.0066 | -0.0090 | 0.430433 | 0.860867 | Hayır |

### 5.3. Spec 09 §6 Kurallarının Tetiklenme Durumu

- **Aile N (12/12 test `p_holm < 0.05`, 0/12 eşdeğerlik bandı içinde):** Hem `κ = 0.001` (medyan fark `+0.0044` ile `+0.0349` nat; `lawnmower B=4000` hariç tüm medyanlar `> 0.01`, `lawnmower B=4000` GA üst sınırı `+0.0117`) hem `κ = 0.005` (medyan fark `+0.0818` ile `+0.1535` nat) pozitif ve anlamlıdır; §6'daki "bant dışında ve anlamlı" kuralı tetiklenir.
- **Aile N' (1/6 test `p_holm < 0.05`, 0/6 eşdeğerlik bandı içinde):** Yalnızca `κ = 0.001, B = 4000` anlamlıdır (`medyan = +0.0128 nat`, `p_holm = 0.0335`, `n_neg = 5/20`); diğer 5 karşılaştırmada `p_holm ≥ 0.1812`. §6'daki "Aile N' anlamlıysa" kuralı `κ = 0.001, B = 4000` için pozitif yönde tetiklenir (`thesis_hybrid`'in `lawnmower`'a göre NLL avantajı `κ = 0.001`'de küçülmüştür).

---

## 6. Betimleyici Metrikler

Kaynak: `results/m9/summary.csv` (1080 satır: 360 M5 `κ = 0` + 720 M9 `κ > 0`). NLL, USGS haritasıyla uyum (`acc`) ve ECE pencere ortalamalarının 20 pencere (HMB: 10, Bodega: 10) üzerindeki medyanlarıdır; `|e|`, gözlem kaybı ve yanlış etiketleme oranları koşu (tohum) düzeyinde verilmiştir (`n = 60` koşu / hücre).

| κ | Strateji | B (m) | NLL Med. | HMB NLL | Bodega NLL | USGS Haritasıyla Uyum (`acc`) | ECE Med. | `|e|` Med. [IQR] (m) | Kayıp Med. (Maks.) (%) | Yanlış Etiket Med. [IQR] (%) |
|---:|---|---:|---:|---:|---:|---:|---:|---|---|---|
| 0.000 | `lawnmower` | 4000 | 0.3588 | 0.3363 | 0.3662 | 0.8547 | 0.0201 | 0.00 [0.00–0.00] | 0.00 (0.00) | 0.00 [0.00–0.00] |
| 0.000 | `lawnmower` | 5500 | 0.3321 | 0.3215 | 0.3478 | 0.8644 | 0.0178 | 0.00 [0.00–0.00] | 0.00 (0.00) | 0.00 [0.00–0.00] |
| 0.000 | `lawnmower` | 8000 | 0.2721 | 0.2721 | 0.2789 | 0.8845 | 0.0094 | 0.00 [0.00–0.00] | 0.00 (0.00) | 0.00 [0.00–0.00] |
| 0.000 | `thesis_hybrid` | 4000 | 0.3080 | 0.3047 | 0.3150 | 0.8780 | 0.0142 | 0.00 [0.00–0.00] | 0.00 (0.00) | 0.00 [0.00–0.00] |
| 0.000 | `thesis_hybrid` | 5500 | 0.2872 | 0.2839 | 0.3023 | 0.8837 | 0.0112 | 0.00 [0.00–0.00] | 0.00 (0.00) | 0.00 [0.00–0.00] |
| 0.000 | `thesis_hybrid` | 8000 | 0.2788 | 0.2788 | 0.2824 | 0.8868 | 0.0102 | 0.00 [0.00–0.00] | 0.00 (0.00) | 0.00 [0.00–0.00] |
| 0.001 | `lawnmower` | 4000 | 0.3542 | 0.3390 | 0.3600 | 0.8556 | 0.0206 | 3.99 [3.91–4.00] | 0.00 (23.53) | 2.99 [1.27–5.17] |
| 0.001 | `lawnmower` | 5500 | 0.3524 | 0.3399 | 0.3646 | 0.8592 | 0.0182 | 5.49 [5.39–5.49] | 0.00 (25.44) | 6.44 [3.76–8.91] |
| 0.001 | `lawnmower` | 8000 | 0.3186 | 0.3417 | 0.3065 | 0.8666 | 0.0107 | 7.98 [7.85–7.99] | 0.00 (12.95) | 9.52 [6.17–12.47] |
| 0.001 | `thesis_hybrid` | 4000 | 0.3369 | 0.3457 | 0.3236 | 0.8611 | 0.0164 | 3.99 [3.91–3.99] | 0.00 (3.70) | 4.08 [2.62–5.80] |
| 0.001 | `thesis_hybrid` | 5500 | 0.3233 | 0.3340 | 0.3117 | 0.8716 | 0.0114 | 5.48 [5.39–5.49] | 0.00 (3.01) | 5.99 [4.49–8.30] |
| 0.001 | `thesis_hybrid` | 8000 | 0.3430 | 0.3549 | 0.3213 | 0.8658 | 0.0131 | 7.97 [7.83–7.98] | 0.00 (4.09) | 9.88 [6.84–12.94] |
| 0.005 | `lawnmower` | 4000 | 0.4369 | 0.4476 | 0.4242 | 0.8126 | 0.0286 | 19.95 [19.54–19.98] | 0.00 (25.19) | 15.90 [10.11–21.38] |
| 0.005 | `lawnmower` | 5500 | 0.4419 | 0.4915 | 0.4333 | 0.8133 | 0.0303 | 27.44 [26.95–27.46] | 0.00 (25.76) | 19.02 [12.40–25.21] |
| 0.005 | `lawnmower` | 8000 | 0.4490 | 0.5464 | 0.4342 | 0.8042 | 0.0250 | 39.89 [39.26–39.93] | 0.08 (14.88) | 21.51 [16.59–27.69] |
| 0.005 | `thesis_hybrid` | 4000 | 0.4452 | 0.5326 | 0.3939 | 0.8128 | 0.0256 | 19.94 [19.55–19.97] | 0.00 (4.41) | 20.39 [13.96–24.40] |
| 0.005 | `thesis_hybrid` | 5500 | 0.4192 | 0.5256 | 0.3995 | 0.8224 | 0.0193 | 27.42 [26.95–27.46] | 0.00 (5.09) | 18.79 [14.47–25.81] |
| 0.005 | `thesis_hybrid` | 8000 | 0.4496 | 0.5536 | 0.4240 | 0.8086 | 0.0214 | 39.86 [39.14–39.90] | 0.00 (5.76) | 24.03 [17.09–30.63] |

### Gözlem Kaybı Dağılımı Notu (`κ > 0`, 720 satır)
- Çeyreklikler: `%50 = 0.00%`, `%75 = 0.16%`, `%90 = 5.58%`, `%95 = 11.45%`, `maks = 25.76%`.
- Kayıp oranı `> 5%` olan 77/720 satırın tamamı, tam blok `label.tif` rasterinde kenar/nodata boşluğu bulunan 5 pencerede yoğunlaşmıştır: `hmb_e00`, `hmb_e01`, `hmb_e07`, `bodega_e05`, `bodega_e09` (ağırlıklı olarak dış kenar şeritleri geçen `lawnmower` koşuları).

---

## 7. Şekil

- `results/figures/m9_nll_curves.png` — `lawnmower` (`B = 8000`) ve `thesis_hybrid` (`B = 8000`) için `κ ∈ {0, 0.001, 0.005}` düzeylerinde 20 değerlendirme penceresi üzerindeki medyan NLL–mesafe eğrileri.
