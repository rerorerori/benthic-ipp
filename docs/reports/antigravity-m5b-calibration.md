# M5b Raporu — Kalibrasyonun Bilgi-Güdümlü Planlamaya Etkisi

- **Dal:** `antigravity/m5b-calibration`
- **Çalışma ağacı:** `C:\Users\reror\Desktop\benthic-ipp-m5b`
- **Spesifikasyon:** `docs/specs/05b-calibration.md`
- **Tarih:** 2026-12-14
- **Durum:** Tamamlandı (3.120 / 3.120 koşu, 0 hata, 0 kapsam kesmesi). Merge/push yapılmadı.

---

## 1. Özet ve §8 Kurallarının Tetiklenme Durumu

Bu raporda birincil etki büyüklüğü olarak **medyan farkı** (`median_diff`), ikincil olarak ve adıyla **ortalama farkı** (`mean_diff`) verilmiştir. Testler pencere düzeyindedir (tohum {0, 1, 2} ortalaması alınmış `n = 20` pencere; HMB 10 + Bodega Head 10), eşleştirilmiş iki yönlü kesin Wilcoxon işaretli sıra testi (`zero_method="zsplit"`), Holm düzeltmesi (`α = 0.05`) ve 10.000 yeniden örneklemeli (tohum 42) pencere düzeyinde bootstrap %95 GA ile hesaplanmıştır. Haritaya göre hesaplanan doğruluk **"USGS haritasıyla uyum"** olarak adlandırılır.

**Spec §8 önceden kayıtlı karar kurallarının sayısal durumu:**

1. **Şerit tarama (`lawnmower`) `nll_recon` değişmezliği kontrolü (§2, §8):**
   - `max |nll_recon(koşul) − nll_recon(T1)|`: `T05 = 0.0`, `T2 = 0.0`, `CV = 0.0`, `OR = 0.0`.
   - **Durum:** GEÇTİ (analiz durdurma kuralı tetiklenmedi).
2. **Aile A (birincil, S1, 18 test, GP `nll_recon`, `T05 − T1` ve `T2 − T1`):**
   - Holm-düzeltilmiş anlamlı fark (`p_holm < 0.05`): **0 / 18** (`min p_holm = 0.0760`, `T2 − T1`, `thesis_hybrid`, B = 4000 m, `p_raw = 0.0042`).
   - Pratik eşdeğerlik (%95 GA tamamen `(−0.01, +0.01)` nat içinde): **4 / 18** hücrede tetiklendi — tamamı `thesis_hybrid` stratejisinde (`T05 − T1` B = 4000, 5500, 8000 m; `T2 − T1` B = 8000 m).
   - Kalan **14 / 18** hücrede (`entropy_greedy` 6/6, `bald_greedy` 6/6, `thesis_hybrid` `T2 − T1` B = 4000 ve 5500 m) ne Holm anlamlılığı (`p_holm < 0.05`) ne de `(−0.01, +0.01)` nat pratik eşdeğerliği sağlandı.
   - §8 kuralı: Aile A'da anlamlı fark yoktur; ancak GA'lar tüm hücrelerde eşdeğerlik bandında değildir (`thesis_hybrid` 4/6 eşdeğer, `entropy_greedy` ve `bald_greedy` 0/6 eşdeğer).
3. **Aile B (birincil, S2, 18 test, GP `CV − T1`, `nll_cal` ve `nll_recon`):**
   - Holm-düzeltilmiş anlamlı fark (`p_holm < 0.05`): **0 / 18** (`min p_holm = 0.9570`).
   - Pratik eşdeğerlik (`(−0.01, +0.01)` nat): **5 / 18** hücrede tetiklendi — tamamı `thesis_hybrid` (`CV(nll_cal) − T1` B = 4000, 8000 m; `CV(nll_recon) − T1` B = 4000, 5500, 8000 m).
   - Tam değerlendirmede `CV` `recal_skipped` oranı: `287 / 1920 = %14.95` (≤ %30 eşiği).
4. **İkincil aileler (keşifsel, kendi Holm aileleri):**
   - `OR vs T1` (18 test): **0 / 18** anlamlı (`min p_holm = 0.7930`); `thesis_hybrid` 6/6 pratik eşdeğer.
   - `NZ10 vs T1` (9 test): **6 / 9** anlamlı (`thesis_hybrid` 3/3 ve `lawnmower` 3/3, `p_holm = 1.7e-5`, medyan `+0.075` ila `+0.094` nat); `bald_greedy` 0/3 (`p_holm = 0.883`).
   - `NZ20 vs T1` (9 test): **6 / 9** anlamlı (`thesis_hybrid` 3/3 ve `lawnmower` 3/3, `p_holm = 1.7e-5`, medyan `+0.159` ila `+0.192` nat); `bald_greedy` 0/3 (`p_holm ≥ 0.248`).
   - `EDL vs GP(T1)` (12 test): **9 / 12** anlamlı (EDL daha yüksek `nll_recon`: `thesis_hybrid` 3/3, `lawnmower` 3/3, `entropy_greedy` 3/3, `p_holm ≤ 0.0365`, medyan `+0.144` ila `+0.210` nat); `bald_greedy` 0/3 (`p_holm = 0.607`).
   - `ENS-T05 / ENS-T2 vs ENS-T1` (18 test): **0 / 18** anlamlı (`min p_holm = 0.1496`); `thesis_hybrid` B = 8000 m her iki karşıtlıkta pratik eşdeğer.
5. **EDL eleştiri kontrolü (§4.3):** Gözlenen hücrelerde medyan `K / Σα` 200 m'de `0.6437`'den 8000 m'de `0.4131–0.4621`'e, medyan BALD `0.1647`'den `0.1079–0.1214`'e inmektedir; ancak 2000 m sonrasında plato göstermekte ve `bald_greedy` stratejisinde 2000 → 4000 m arasında hafif artış (`0.4706 → 0.4767`) sergilemektedir.

---

## 2. Kabul Ölçütleri ve Test Çıktıları (T5b.1–T5b.8)

| Test | Kapsam | Sonuç |
|---|---|---|
| **T5b.1** (`tests/test_m5b_data.py`, `-m data`) | 6/6 koşu (3 uyarlanabilir strateji × HMB + Bodega Head, tohum 0) M5 `curve.csv` ile bit düzeyinde eşitlik | GEÇTİ (`1 passed in 481.30s`) |
| **T5b.2–T5b.8** (`tests/test_m5b_unit.py`) | Sıcaklık dönüşümü, sentetik lawnmower değişmezliği, 3-sınıf karşı örneği + 2-sınıf 1000 çift, CV 250 m round-robin katman, `t_grid` kurtarma, EDL simplex/tohum/OOD `K/Σα`, `nll_cal` NaN ve `t_oracle` geçerliliği | GEÇTİ (`9 passed in 6.25s`) |
| **Tüm birim testleri** (`uv run pytest -q`) | M0–M5b tüm birim testleri (CPU) | GEÇTİ (`121 passed, 15 deselected, 16 warnings in 156.24s (0:02:36)`) |
| **Ruff** (`uv run ruff check .`) | Kod stili ve lint | GEÇTİ (`All checks passed!`) |

Birebir son komut çıktıları:

```text
All checks passed!
121 passed, 15 deselected, 16 warnings in 156.24s (0:02:36)
```

---

## 3. Pilot Sonuçları ve Kapsam Kararı (§7, §10)

Pilot, HMB'nin 2 pilot penceresinde (`tohum ∈ {0, 1, 2}`, 28 koşu, `n_workers = 9`, `torch_threads = 2`, CPU) yürütüldü. Pilot pencereleri değerlendirme analizine dahil edilmedi.

### 3.1 EDL `weight_decay` Seçimi (lawnmower, B = 8000 m, 2 HMB pilot penceresi × 3 tohum)

| `weight_decay` | Ortalama `nll_recon` | Medyan `nll_recon` | USGS haritasıyla uyum (`acc_recon`) | `ece_recon` | Seçim |
|---:|---:|---:|---:|---:|---|
| **5.0** | **0.5047** | **0.5074** | **0.8385** | **0.1331** | **SEÇİLDİ** (`configs/m5b.yaml`) |
| 20.0 | 0.6531 | — | — | — | — |
| 50.0 | 0.7927 | — | — | — | — |

### 3.2 Pilot Kapı Kontrolleri ve Süre Tahmini

- `cv_recal_skipped_rate`: `3 / 16 = %18.75` (≤ %30 kapısı GEÇTİ).
- `lawnmower_nll_recon_max_diff_T05_vs_T2`: `0.0` (GEÇTİ).
- Koşu başı ortalama pilot süreleri (`bald_greedy`, B = 8000 m): `T05_gp = 250.5 s`, `CV_gp = 389.0 s`, `EDL = 99.9 s`, `ENS_ref = 75.0 s`.
- 9 işçiyle toplam duvar saati tahmini: **`17.24 sa`** (≤ 20 sa eşiği → **§10 kesmesi uygulanmadı**, tüm 9 koşul tam kapsamla koşuldu).

---

## 4. Tam Deney Çalışma Zamanı ve Süreler

- **Çalışma zamanı ayarı (sonuçları etkilemez):** `configs/m5b.yaml` içinde `runtime.n_workers = 9`, `runtime.torch_threads = 2`, CPU.
- **Tamamlanan koşu sayısı:** **3.120 / 3.120** (0 hata, 0 yarım/atlanan koşu).
- **Toplam işçi-saati:** `167.65 sa` (9 işçiyle yaklaşık `18.63 sa` duvar saati).

| Koşul | Model | Koşu Sayısı | Medyan Süre (s) | Ortalama Süre (s) | Toplam İşçi-Saati (sa) |
|---|---|---:|---:|---:|---:|
| `T05` | `gp` | 360 | 244.53 | 212.23 | 21.22 |
| `T2` | `gp` | 360 | 240.81 | 212.34 | 21.23 |
| `CV` | `gp` | 360 | 405.98 | 346.77 | 34.68 |
| `OR` | `gp` | 360 | 254.36 | 222.60 | 22.26 |
| `NZ10` | `gp` | 300 | 251.12 | 206.46 | 17.20 |
| `NZ20` | `gp` | 300 | 255.61 | 212.84 | 17.74 |
| `EDL` | `edl` | 360 | 96.50 | 84.50 | 8.45 |
| `ENS-T05` | `ensemble` | 360 | 146.62 | 123.84 | 12.38 |
| `ENS-T2` | `ensemble` | 360 | 141.75 | 124.82 | 12.48 |
| **Toplam** | — | **3.120** | — | — | **167.65** |

---

## 5. Aile A — Birincil S1 Sonuçları (GP `nll_recon`, 18 Test, Holm)

Negatif fark (`< 0`), birinci koşulun daha düşük (daha iyi) `nll_recon` verdiğini gösterir. `n_neg`: 20 pencere içinde farkı `< 0` olan pencere sayısı.

| Karşıtlık | Strateji | Bütçe (m) | Medyan Fark (nat) | Ortalama Fark (nat) | Bootstrap %95 GA | `n_neg/20` | HMB Medyan | Bodega Medyan | `p_raw` | `p_holm` | Pratik Eşdeğer (`±0.01`) |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| `T05 − T1` | `entropy_greedy` | 4000 | +0.0531 | +0.1423 | `[-0.0278, +0.1588]` | 8 | +0.0352 | +0.1164 | 0.0897 | 1.0000 | Hayır |
| `T05 − T1` | `entropy_greedy` | 5500 | +0.0713 | +0.1014 | `[-0.0337, +0.1454]` | 7 | +0.0713 | +0.0654 | 0.0897 | 1.0000 | Hayır |
| `T05 − T1` | `entropy_greedy` | 8000 | +0.0258 | +0.0468 | `[-0.0211, +0.0563]` | 6 | +0.0269 | +0.0206 | 0.3884 | 1.0000 | Hayır |
| `T05 − T1` | `bald_greedy` | 4000 | +0.0927 | +0.1171 | `[-0.0320, +0.2759]` | 8 | +0.2176 | -0.0320 | 0.1536 | 1.0000 | Hayır |
| `T05 − T1` | `bald_greedy` | 5500 | +0.1282 | +0.1063 | `[-0.0500, +0.1747]` | 7 | +0.1537 | -0.0500 | 0.0973 | 1.0000 | Hayır |
| `T05 − T1` | `bald_greedy` | 8000 | +0.0580 | +0.0491 | `[+0.0060, +0.0918]` | 6 | +0.0837 | +0.0060 | 0.1327 | 1.0000 | Hayır |
| `T05 − T1` | `thesis_hybrid` | 4000 | +0.0017 | +0.0044 | `[-0.0059, +0.0078]` | 9 | +0.0026 | +0.0003 | 0.4980 | 1.0000 | **Evet** |
| `T05 − T1` | `thesis_hybrid` | 5500 | +0.0016 | +0.0025 | `[-0.0010, +0.0073]` | 6 | +0.0073 | -0.0010 | 0.1536 | 1.0000 | **Evet** |
| `T05 − T1` | `thesis_hybrid` | 8000 | +0.0016 | +0.0025 | `[-0.0010, +0.0041]` | 8 | +0.0041 | -0.0010 | 0.1893 | 1.0000 | **Evet** |
| `T2 − T1` | `entropy_greedy` | 4000 | -0.0187 | +0.0039 | `[-0.1591, +0.0388]` | 12 | -0.0263 | +0.0101 | 0.6215 | 1.0000 | Hayır |
| `T2 − T1` | `entropy_greedy` | 5500 | -0.0111 | +0.0213 | `[-0.0904, +0.0378]` | 12 | -0.0369 | +0.0338 | 0.7285 | 1.0000 | Hayır |
| `T2 − T1` | `entropy_greedy` | 8000 | -0.0248 | -0.0204 | `[-0.0462, +0.0165]` | 12 | -0.0309 | +0.0165 | 0.2455 | 1.0000 | Hayır |
| `T2 − T1` | `bald_greedy` | 4000 | -0.0180 | -0.0891 | `[-0.0746, +0.0423]` | 11 | +0.0001 | -0.0746 | 0.2943 | 1.0000 | Hayır |
| `T2 − T1` | `bald_greedy` | 5500 | -0.0346 | -0.1108 | `[-0.1650, +0.0704]` | 12 | +0.0415 | -0.1266 | 0.1327 | 1.0000 | Hayır |
| `T2 − T1` | `bald_greedy` | 8000 | -0.0134 | -0.0742 | `[-0.1147, +0.0037]` | 12 | -0.0127 | -0.0659 | 0.0696 | 1.0000 | Hayır |
| `T2 − T1` | `thesis_hybrid` | 4000 | +0.0112 | +0.0129 | `[+0.0023, +0.0184]` | 4 | +0.0154 | +0.0065 | 0.0042 | 0.0760 | Hayır |
| `T2 − T1` | `thesis_hybrid` | 5500 | +0.0069 | +0.0062 | `[+0.0023, +0.0115]` | 4 | +0.0115 | +0.0036 | 0.0064 | 0.1086 | Hayır |
| `T2 − T1` | `thesis_hybrid` | 8000 | +0.0032 | +0.0015 | `[-0.0023, +0.0059]` | 7 | +0.0047 | +0.0010 | 0.3300 | 1.0000 | **Evet** |

---

## 6. Aile B — Birincil S2 Sonuçları (GP `CV − T1`, 18 Test, Holm)

| Karşıtlık | Strateji | Bütçe (m) | Medyan Fark (nat) | Ortalama Fark (nat) | Bootstrap %95 GA | `n_neg/20` | HMB Medyan | Bodega Medyan | `p_raw` | `p_holm` | Pratik Eşdeğer (`±0.01`) |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| `CV(nll_cal) − T1(nll_recon)` | `entropy_greedy` | 4000 | +0.0077 | +0.0207 | `[-0.0080, +0.0266]` | 7 | +0.0081 | +0.0046 | 0.3884 | 1.0000 | Hayır |
| `CV(nll_cal) − T1(nll_recon)` | `entropy_greedy` | 5500 | +0.0131 | +0.0560 | `[-0.0170, +0.0476]` | 9 | -0.0053 | +0.0241 | 0.3488 | 1.0000 | Hayır |
| `CV(nll_cal) − T1(nll_recon)` | `entropy_greedy` | 8000 | +0.0162 | +0.0297 | `[-0.0153, +0.0577]` | 8 | +0.0010 | +0.0294 | 0.1769 | 1.0000 | Hayır |
| `CV(nll_cal) − T1(nll_recon)` | `bald_greedy` | 4000 | -0.0109 | +0.0096 | `[-0.0276, +0.0242]` | 11 | +0.0242 | -0.0235 | 1.0000 | 1.0000 | Hayır |
| `CV(nll_cal) − T1(nll_recon)` | `bald_greedy` | 5500 | -0.0108 | -0.0181 | `[-0.0590, +0.0299]` | 10 | +0.0333 | -0.0218 | 0.4749 | 1.0000 | Hayır |
| `CV(nll_cal) − T1(nll_recon)` | `bald_greedy` | 8000 | -0.0077 | -0.0257 | `[-0.0215, +0.0163]` | 11 | +0.0022 | -0.0098 | 0.4524 | 1.0000 | Hayır |
| `CV(nll_cal) − T1(nll_recon)` | `thesis_hybrid` | 4000 | -0.0003 | +0.0034 | `[-0.0024, +0.0096]` | 11 | +0.0005 | -0.0003 | 0.5459 | 1.0000 | **Evet** |
| `CV(nll_cal) − T1(nll_recon)` | `thesis_hybrid` | 5500 | +0.0054 | +0.0041 | `[-0.0002, +0.0109]` | 6 | +0.0071 | +0.0035 | 0.0532 | 0.9570 | Hayır |
| `CV(nll_cal) − T1(nll_recon)` | `thesis_hybrid` | 8000 | -0.0000 | +0.0009 | `[-0.0026, +0.0069]` | 10 | -0.0011 | +0.0006 | 0.5706 | 1.0000 | **Evet** |
| `CV(nll_recon) − T1(nll_recon)` | `entropy_greedy` | 4000 | +0.0061 | +0.0241 | `[-0.0001, +0.0269]` | 6 | +0.0078 | +0.0053 | 0.2025 | 1.0000 | Hayır |
| `CV(nll_recon) − T1(nll_recon)` | `entropy_greedy` | 5500 | +0.0209 | +0.0583 | `[-0.0105, +0.0448]` | 9 | -0.0044 | +0.0371 | 0.3300 | 1.0000 | Hayır |
| `CV(nll_recon) − T1(nll_recon)` | `entropy_greedy` | 8000 | +0.0165 | +0.0310 | `[-0.0098, +0.0538]` | 8 | +0.0028 | +0.0279 | 0.1429 | 1.0000 | Hayır |
| `CV(nll_recon) − T1(nll_recon)` | `bald_greedy` | 4000 | -0.0098 | +0.0100 | `[-0.0325, +0.0208]` | 11 | +0.0208 | -0.0238 | 0.8983 | 1.0000 | Hayır |
| `CV(nll_recon) − T1(nll_recon)` | `bald_greedy` | 5500 | -0.0108 | -0.0161 | `[-0.0575, +0.0313]` | 10 | +0.0320 | -0.0221 | 0.4980 | 1.0000 | Hayır |
| `CV(nll_recon) − T1(nll_recon)` | `bald_greedy` | 8000 | -0.0082 | -0.0254 | `[-0.0244, +0.0144]` | 11 | +0.0006 | -0.0091 | 0.4304 | 1.0000 | Hayır |
| `CV(nll_recon) − T1(nll_recon)` | `thesis_hybrid` | 4000 | +0.0000 | +0.0020 | `[-0.0037, +0.0065]` | 9 | +0.0003 | -0.0007 | 0.7562 | 1.0000 | **Evet** |
| `CV(nll_recon) − T1(nll_recon)` | `thesis_hybrid` | 5500 | +0.0013 | +0.0021 | `[-0.0016, +0.0065]` | 8 | +0.0033 | +0.0000 | 0.3118 | 1.0000 | **Evet** |
| `CV(nll_recon) − T1(nll_recon)` | `thesis_hybrid` | 8000 | -0.0004 | +0.0008 | `[-0.0031, +0.0056]` | 10 | -0.0012 | +0.0006 | 0.6215 | 1.0000 | **Evet** |

**Şerit tarama (`lawnmower`) CV betimleyici sonucu (`CV(nll_cal) − T1(nll_recon)`, hipotez testi yok):**

- B = 4000 m: medyan `+0.00060` nat (ortalama `+0.00248` nat), `n_neg = 8/20`.
- B = 5500 m: medyan `+0.00131` nat (ortalama `+0.00085` nat), `n_neg = 8/20`.
- B = 8000 m: medyan `+0.00018` nat (ortalama `+0.00063` nat), `n_neg = 9/20`.

**Tam değerlendirme `CV` atlanma (`recal_skipped`) oranı:** 240 adet B = 8000 m koşusunda toplam `1.920` yeniden kalibrasyon noktasından `287` tanesi atlandı (**`%14.95`**).

---

## 7. İkincil (Keşifsel) Aileler

Tüm ikincil aileler kendi içinde Holm düzeltmesiyle hesaplanmış ve keşifsel olarak etiketlenmiştir (`results/m5b/stats_secondary.csv`).

### 7.1 Kahin Sıcaklık (`OR vs T1`, 18 test)

| Karşıtlık | Strateji | Bütçe (m) | Medyan Fark (nat) | Ortalama Fark (nat) | %95 GA | `n_neg/20` | `p_raw` | `p_holm` | Pratik Eşdeğer |
|---|---|---:|---:|---:|---|---:|---:|---:|---|
| `OR(nll_plan) − T1` | `entropy_greedy` | 4000 / 5500 / 8000 | -0.0272 / -0.0125 / -0.0132 | -0.0297 / -0.0501 / -0.0430 | geniş | 11 / 12 / 14 | 0.498 / 0.498 / 0.177 | 1.000 / 1.000 / 1.000 | Hayır |
| `OR(nll_plan) − T1` | `bald_greedy` | 4000 / 5500 / 8000 | -0.0108 / +0.0052 / -0.0318 | -0.0544 / -0.0517 / -0.0775 | geniş | 11 / 10 / 14 | 0.648 / 0.701 / 0.048 | 1.000 / 1.000 / 0.823 | Hayır |
| `OR(nll_plan) − T1` | `thesis_hybrid` | 4000 / 5500 / 8000 | -0.0004 / +0.0026 / -0.0003 | +0.0019 / +0.0010 / +0.0002 | `[-0.006, +0.005]` | 11 / 6 / 11 | 0.956 / 0.133 / 0.985 | 1.000 / 1.000 / 1.000 | **Evet (3/3)** |
| `OR(nll_recon) − T1` | `entropy_greedy` | 4000 / 5500 / 8000 | +0.0394 / +0.0039 / -0.0015 | +0.0953 / +0.0360 / +0.0444 | geniş | 8 / 9 / 11 | 0.245 / 0.784 / 0.898 | 1.000 / 1.000 / 1.000 | Hayır |
| `OR(nll_recon) − T1` | `bald_greedy` | 4000 / 5500 / 8000 | +0.0334 / +0.0706 / -0.0293 | +0.0886 / +0.0769 / -0.0390 | geniş | 8 / 9 / 13 | 0.368 / 0.330 / 0.189 | 1.000 / 1.000 / 1.000 | Hayır |
| `OR(nll_recon) − T1` | `thesis_hybrid` | 4000 / 5500 / 8000 | +0.0023 / +0.0032 / +0.0001 | +0.0046 / +0.0024 / +0.0015 | `[-0.005, +0.007]` | 9 / 5 / 9 | 0.622 / 0.044 / 0.674 | 1.000 / 0.793 / 1.000 | **Evet (3/3)** |

### 7.2 Gözlem Etiketi Gürültüsü (`NZ10 vs T1` ve `NZ20 vs T1`, 9'ar test)

| Karşıtlık | Strateji | Bütçe (m) | Medyan Fark (nat) | Ortalama Fark (nat) | %95 GA | `n_neg/20` | `p_raw` | `p_holm` |
|---|---|---:|---:|---:|---|---:|---:|---:|
| `NZ10 − T1` | `bald_greedy` | 4000 | +0.0473 | +0.0229 | `[-0.0889, +0.2319]` | 8 | 0.5459 | 0.8828 |
| `NZ10 − T1` | `bald_greedy` | 5500 | +0.0862 | +0.0267 | `[+0.0182, +0.1466]` | 5 | 0.2943 | 0.8828 |
| `NZ10 − T1` | `bald_greedy` | 8000 | +0.0610 | +0.0156 | `[-0.0188, +0.0973]` | 6 | 0.3488 | 0.8828 |
| `NZ10 − T1` | `thesis_hybrid` | 4000 | +0.0941 | +0.0899 | `[+0.0746, +0.1064]` | 0 | 2e-6 | **1.7e-5** |
| `NZ10 − T1` | `thesis_hybrid` | 5500 | +0.0915 | +0.0870 | `[+0.0784, +0.0984]` | 0 | 2e-6 | **1.7e-5** |
| `NZ10 − T1` | `thesis_hybrid` | 8000 | +0.0843 | +0.0837 | `[+0.0743, +0.0935]` | 0 | 2e-6 | **1.7e-5** |
| `NZ10 − T1` | `lawnmower` | 4000 | +0.0753 | +0.0760 | `[+0.0560, +0.0865]` | 0 | 2e-6 | **1.7e-5** |
| `NZ10 − T1` | `lawnmower` | 5500 | +0.0760 | +0.0738 | `[+0.0655, +0.0904]` | 1 | 4e-6 | **1.7e-5** |
| `NZ10 − T1` | `lawnmower` | 8000 | +0.0843 | +0.0832 | `[+0.0717, +0.0965]` | 0 | 2e-6 | **1.7e-5** |
| `NZ20 − T1` | `bald_greedy` | 4000 | +0.1179 | +0.0571 | `[+0.0271, +0.1558]` | 5 | 0.2162 | 0.3299 |
| `NZ20 − T1` | `bald_greedy` | 5500 | +0.1073 | +0.0432 | `[+0.0285, +0.1887]` | 4 | 0.1650 | 0.3299 |
| `NZ20 − T1` | `bald_greedy` | 8000 | +0.1485 | +0.0736 | `[+0.0823, +0.1741]` | 4 | 0.0826 | 0.2477 |
| `NZ20 − T1` | `thesis_hybrid` | 4000 | +0.1916 | +0.1853 | `[+0.1674, +0.1997]` | 0 | 2e-6 | **1.7e-5** |
| `NZ20 − T1` | `thesis_hybrid` | 5500 | +0.1812 | +0.1758 | `[+0.1688, +0.1909]` | 0 | 2e-6 | **1.7e-5** |
| `NZ20 − T1` | `thesis_hybrid` | 8000 | +0.1897 | +0.1846 | `[+0.1755, +0.1964]` | 0 | 2e-6 | **1.7e-5** |
| `NZ20 − T1` | `lawnmower` | 4000 | +0.1607 | +0.1606 | `[+0.1397, +0.1891]` | 0 | 2e-6 | **1.7e-5** |
| `NZ20 − T1` | `lawnmower` | 5500 | +0.1586 | +0.1566 | `[+0.1399, +0.1705]` | 0 | 2e-6 | **1.7e-5** |
| `NZ20 − T1` | `lawnmower` | 8000 | +0.1851 | +0.1781 | `[+0.1577, +0.1965]` | 0 | 2e-6 | **1.7e-5** |

### 7.3 EDL vs GP (`T1`, 12 test) ve §4.3 Eleştiri Kontrolü

| Strateji | Bütçe (m) | Medyan Fark `EDL − GP` (nat) | Ortalama Fark (nat) | %95 GA | `n_neg/20` | `p_raw` | `p_holm` |
|---|---:|---:|---:|---|---:|---:|---:|
| `entropy_greedy` | 4000 | +0.1704 | +0.1477 | `[+0.0543, +0.2639]` | 5 | 0.0083 | **0.0365** |
| `entropy_greedy` | 5500 | +0.1441 | +0.1595 | `[+0.0563, +0.2683]` | 5 | 0.0073 | **0.0365** |
| `entropy_greedy` | 8000 | +0.1507 | +0.1424 | `[+0.0760, +0.2320]` | 3 | 0.0017 | **0.0101** |
| `bald_greedy` | 4000 | +0.1121 | +0.0494 | `[+0.0084, +0.1705]` | 5 | 0.3118 | 0.6073 |
| `bald_greedy` | 5500 | +0.1056 | +0.0176 | `[-0.0124, +0.1284]` | 6 | 0.2943 | 0.6073 |
| `bald_greedy` | 8000 | +0.1282 | +0.0596 | `[-0.0483, +0.1664]` | 7 | 0.2025 | 0.6073 |
| `thesis_hybrid` | 4000 | +0.2081 | +0.2098 | `[+0.1922, +0.2410]` | 0 | 2e-6 | **2.3e-5** |
| `thesis_hybrid` | 5500 | +0.2101 | +0.2022 | `[+0.1909, +0.2206]` | 0 | 2e-6 | **2.3e-5** |
| `thesis_hybrid` | 8000 | +0.1959 | +0.1884 | `[+0.1818, +0.2110]` | 0 | 2e-6 | **2.3e-5** |
| `lawnmower` | 4000 | +0.2030 | +0.2089 | `[+0.1784, +0.2377]` | 0 | 2e-6 | **2.3e-5** |
| `lawnmower` | 5500 | +0.2048 | +0.2042 | `[+0.1670, +0.2399]` | 0 | 2e-6 | **2.3e-5** |
| `lawnmower` | 8000 | +0.1952 | +0.1975 | `[+0.1791, +0.2258]` | 0 | 2e-6 | **2.3e-5** |

**EDL gözlenen hücrelerde `K / Σα` ve BALD seyri (§4.3):**

| Strateji | Mesafe (m) | Medyan `K / Σα` | Ortalama `K / Σα` | Medyan BALD | Ortalama BALD |
|---|---:|---:|---:|---:|---:|
| `bald_greedy` | 200 / 2000 / 4000 / 8000 | 0.6437 / 0.4706 / 0.4767 / 0.4621 | 0.5796 / 0.4493 / 0.4488 / 0.4581 | 0.1647 / 0.1231 / 0.1262 / 0.1214 | 0.1536 / 0.1178 / 0.1180 / 0.1203 |
| `entropy_greedy` | 200 / 2000 / 4000 / 8000 | 0.6437 / 0.4585 / 0.4282 / 0.4338 | 0.5796 / 0.4373 / 0.4286 / 0.4247 | 0.1647 / 0.1205 / 0.1136 / 0.1139 | 0.1536 / 0.1151 / 0.1127 / 0.1113 |
| `thesis_hybrid` | 200 / 2000 / 4000 / 8000 | 0.6437 / 0.4945 / 0.4710 / 0.4220 | 0.5796 / 0.4850 / 0.4549 / 0.4263 | 0.1647 / 0.1300 / 0.1225 / 0.1109 | 0.1536 / 0.1274 / 0.1193 / 0.1116 |
| `lawnmower` | 200 / 2000 / 4000 / 8000 | 0.6437 / 0.4806 / 0.4284 / 0.4131 | 0.5796 / 0.4651 / 0.4246 / 0.4145 | 0.1647 / 0.1265 / 0.1123 / 0.1079 | 0.1536 / 0.1225 / 0.1115 / 0.1088 |

### 7.4 DeepEnsemble Sıcaklık Müdahalesi (`ENS-T05 / ENS-T2 vs ENS-T1`, 18 test)

| Karşıtlık | Strateji | Bütçe (m) | Medyan Fark (nat) | Ortalama Fark (nat) | %95 GA | `n_neg/20` | `p_raw` | `p_holm` | Pratik Eşdeğer |
|---|---|---:|---:|---:|---|---:|---:|---:|---|
| `ENS-T05 − ENS-T1` | `entropy_greedy` | 4000 / 5500 / 8000 | +0.0843 / +0.1464 / +0.0829 | +0.1527 / +0.2039 / +0.3226 | geniş | 8 / 7 / 7 | 0.330 / 0.294 / 0.105 | 1.000 / 1.000 / 1.000 | Hayır |
| `ENS-T05 − ENS-T1` | `bald_greedy` | 4000 / 5500 / 8000 | +0.0498 / +0.0223 / +0.0196 | +0.1751 / +0.1083 / +0.1443 | geniş | 8 / 9 / 9 | 0.368 / 0.985 / 0.674 | 1.000 / 1.000 / 1.000 | Hayır |
| `ENS-T05 − ENS-T1` | `thesis_hybrid` | 4000 / 5500 / 8000 | +0.0085 / +0.0037 / +0.0041 | +0.0379 / +0.0012 / +0.0031 | `[-0.002, +0.008]` @8000 | 8 / 9 / 8 | 0.133 / 0.349 / 0.177 | 1.000 / 1.000 / 1.000 | Hayır / Hayır / **Evet** |
| `ENS-T2 − ENS-T1` | `entropy_greedy` | 4000 / 5500 / 8000 | -0.1586 / -0.2424 / -0.0860 | -0.3590 / -0.4267 / -0.3915 | `[-0.468, -0.077]` @5500 | 14 / 16 / 16 | 0.044 / 0.008 / 0.017 | 0.705 / 0.150 / 0.292 | Hayır |
| `ENS-T2 − ENS-T1` | `bald_greedy` | 4000 / 5500 / 8000 | -0.0429 / -0.0605 / -0.0516 | -0.2013 / -0.0979 / -0.1395 | geniş | 12 / 10 / 13 | 0.312 / 0.571 / 0.261 | 1.000 / 1.000 / 1.000 | Hayır |
| `ENS-T2 − ENS-T1` | `thesis_hybrid` | 4000 / 5500 / 8000 | +0.0022 / +0.0023 / -0.0002 | +0.0470 / +0.0308 / +0.0007 | `[-0.005, +0.005]` @8000 | 10 / 8 / 10 | 0.498 / 0.231 / 0.985 | 1.000 / 1.000 / 1.000 | Hayır / Hayır / **Evet** |

---

## 8. Mekanizma Metrikleri (Betimleyici, Hipotez Testi Yok)

`results/m5b/mechanism.csv` (720 koşu) özetleri:

| Koşul | Strateji | Jaccard @4000 m (Medyan / Ort.) | Jaccard @8000 m (Medyan / Ort.) | `rho_ent_err` (Medyan / Ort.) | `|log T_cv − log T_or|` (Medyan / Ort.) |
|---|---|---:|---:|---:|---:|
| `T05` | `bald_greedy` | 0.0675 / 0.0819 | 0.0608 / 0.0691 | 0.7630 / 0.7296 | — |
| `T05` | `entropy_greedy` | 0.0585 / 0.0833 | 0.0588 / 0.0885 | 0.7495 / 0.7266 | — |
| `T05` | `thesis_hybrid` | 0.2153 / 0.2683 | 0.1653 / 0.1827 | 0.8334 / 0.8268 | — |
| `T2` | `bald_greedy` | 0.0828 / 0.0881 | 0.0592 / 0.0723 | 0.7968 / 0.7672 | — |
| `T2` | `entropy_greedy` | 0.0744 / 0.0828 | 0.0631 / 0.0677 | 0.8091 / 0.7612 | — |
| `T2` | `thesis_hybrid` | 0.1833 / 0.2373 | 0.1696 / 0.1742 | 0.8461 / 0.8197 | — |
| `CV` | `bald_greedy` | 0.4202 / 0.5288 | 0.2202 / 0.3656 | 0.7629 / 0.7576 | 0.3894 / 0.5005 |
| `CV` | `entropy_greedy` | 0.3904 / 0.5430 | 0.2380 / 0.3397 | 0.8092 / 0.7617 | 0.4179 / 0.5252 |
| `CV` | `thesis_hybrid` | 0.9201 / 0.7567 | 0.4405 / 0.4981 | 0.8487 / 0.8295 | 0.3078 / 0.2986 |
| `OR` | `bald_greedy` | 0.0708 / 0.0891 | 0.0684 / 0.0799 | 0.7613 / 0.7408 | — |
| `OR` | `entropy_greedy` | 0.0839 / 0.1078 | 0.0821 / 0.0925 | 0.7969 / 0.7603 | — |
| `OR` | `thesis_hybrid` | 0.1797 / 0.3139 | 0.1539 / 0.2119 | 0.8469 / 0.8292 | — |

---

## 9. Video Doğrulama — Tamponlu MAJOR_GEO Uyumu (Betimleyici, B = 8000 m)

`results/m5b/video_m5b.csv` (120 satır; 0, 10 ve 20 m tamponda çoğunluk tahmini doğruluğu):

| Koşul | Bölge | `bald_greedy` (0 / 10 / 20 m) | `entropy_greedy` (0 / 10 / 20 m) | `thesis_hybrid` (0 / 10 / 20 m) | `lawnmower` (0 / 10 / 20 m) |
|---|---|---|---|---|---|
| `T05` | Bodega Head | 0.6471 / 0.6569 / 0.6601 | 0.6340 / 0.6373 / 0.6471 | 0.6536 / 0.6503 / 0.6569 | 0.6503 / 0.6471 / 0.6536 |
| `T05` | Half Moon Bay | 0.4348 / 0.4589 / 0.4444 | 0.4589 / 0.4396 / 0.4686 | 0.5121 / 0.5169 / 0.5266 | 0.4783 / 0.5266 / 0.5217 |
| `T2` | Bodega Head | 0.5686 / 0.5980 / 0.6078 | 0.6765 / 0.6667 / 0.6732 | 0.6634 / 0.6699 / 0.6634 | 0.6503 / 0.6471 / 0.6536 |
| `T2` | Half Moon Bay | 0.4783 / 0.4976 / 0.4783 | 0.4686 / 0.4976 / 0.4928 | 0.5266 / 0.5121 / 0.5169 | 0.4783 / 0.5266 / 0.5217 |
| `CV` | Bodega Head | 0.5686 / 0.5784 / 0.5882 | 0.5915 / 0.6405 / 0.6275 | 0.6667 / 0.6601 / 0.6765 | 0.6503 / 0.6471 / 0.6536 |
| `CV` | Half Moon Bay | 0.4831 / 0.5266 / 0.4879 | 0.4203 / 0.4928 / 0.4638 | 0.6087 / 0.5411 / 0.5507 | 0.4783 / 0.5266 / 0.5217 |
| `OR` | Bodega Head | 0.6373 / 0.6405 / 0.6601 | 0.6307 / 0.6242 / 0.6569 | 0.6765 / 0.6667 / 0.6830 | 0.6503 / 0.6471 / 0.6536 |
| `OR` | Half Moon Bay | 0.4831 / 0.5024 / 0.4976 | 0.4638 / 0.4831 / 0.4879 | 0.5556 / 0.5411 / 0.5411 | 0.4783 / 0.5266 / 0.5217 |
| `EDL` | Bodega Head | 0.5882 / 0.5948 / 0.6046 | 0.6144 / 0.5948 / 0.5980 | 0.6797 / 0.6765 / 0.6830 | 0.6569 / 0.6536 / 0.6503 |
| `EDL` | Half Moon Bay | 0.3478 / 0.3623 / 0.3430 | 0.4058 / 0.4251 / 0.4203 | 0.5652 / 0.6135 / 0.6184 | 0.6908 / 0.6957 / 0.6232 |

---

## 10. Üretilen Şekiller ve Çıktı Dosyaları

- `results/figures/m5b_temperature.png` (63.6 KB): Aile A `ΔNLL_recon` (`T05 − T1`, `T2 − T1`), pencere noktaları + %95 GA + `±0.01` nat eşdeğerlik bandı.
- `results/figures/m5b_recal.png` (77.5 KB): (sol) B = 8000 m `CV` vs `T1` medyan NLL; (sağ) görev boyunca `log2(T_cv)` ve `log2(T_oracle)` medyan + IQR eğrileri.
- `results/figures/m5b_mechanism.png` (54.6 KB): `T05/T2/CV/OR` vs `T1` Jaccard (4000/8000 m) ve `rho_ent_err` kutu grafikleri.
- `results/figures/m5b_edl.png` (117.9 KB): (sol) EDL vs GP(T1) öğrenme eğrileri; (sağ) gözlenen hücrelerde `K / Σα` seyri.
- Git dışı analiz tabloları (`results/m5b/`): `summary.csv` (7.560 satır), `stats_familyA.csv` (18), `stats_familyB.csv` (18), `stats_secondary.csv` (66), `mechanism.csv` (720), `video_m5b.csv` (120).

---

## 11. Sapmalar ve Çalışma Zamanı Notları

- **Kapsam kesmesi:** Yok (pilot tahmini `17.24 sa ≤ 20 sa`).
- **Bilimsel/istatistiksel sapma:** Yok; tüm hipotezler, metrikler, pencereler, tohumlar ve istatistiksel testler `docs/specs/05b-calibration.md` ile birebir aynıdır.
- **Çalışma zamanı ayarı (sonuçları etkilemez):** `configs/m5b.yaml` içinde `runtime.n_workers = 9`, `torch_threads = 2`, CPU.
- **Kod düzeltmesi:** `scripts/m5_analyze.py` içindeki bir uzun `print(...)` satırı `ruff` E501 uyumu için iki satıra bölündü (davranış değişikliği yok).
