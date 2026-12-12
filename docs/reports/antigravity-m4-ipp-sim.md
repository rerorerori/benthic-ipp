# M4 — Bilgi-Güdümlü Yol Planlama (IPP) Benzetimi Raporu (`antigravity/m4-ipp-sim`)

## 1. Özet
- `docs/specs/04-ipp-sim.md` uyarınca sentetik deniz tabanı dünyası (`world.py`), bütçe-kesmeli doğrusal AUV hareketi ve kamera izi geometrisi (`vehicle.py`), `ProbClassifier` protokolüne uyan M4 yer tutucu modeli `BootstrapLogistic` (`reference_model.py`), beş IPP stratejisi (`strategies.py`: `lawnmower`, `random`, `entropy_greedy`, `bald_greedy`, `thesis_hybrid`) ve kaldığı yerden devam edebilen benzetim döngüsü (`loop.py`) tamamen CPU üzerinde geliştirildi.
- Tüm stratejiler ortak `next_waypoint(state, world, belief)` imzası, ortak aday kümesi (`step_m`, `n_candidates`) ve ortak fayda/metre tanımını kullanır; hiçbir strateji gerçek etiketlere (`world.labels`) erişmez (etiket permütasyon testiyle güvenceye alındı).
- Kabul testlerinin tamamı (T4.1–T4.8 + ek doğrulamalar, toplam 36 test) CPU'da **8.42 saniyede** geçti; `ruff` temizdir.
- 128×128 sentetik dünyada 5 strateji × 3 tohum demo koşusu **14.98 saniyede** tamamlandı ve `results/figures/m4_synthetic_demo.png` üretildi (strateji üstünlüğü iddiası yapılmaz; istatistiksel karşılaştırma M5 kapsamındadır).

---

## 2. Değiştirilen / Eklenen Dosyalar

Sadece AG-05 kapsamında izin verilen dosyalar eklendi; `src/benthic/models/*`, `src/benthic/data/*`, `tests/conftest.py` ve `pyproject.toml` değiştirilmedi:

- `src/benthic/ipp/__init__.py`
- `src/benthic/ipp/world.py` — `World` (raster düzeni: `x` sütun, `y` satır aşağı; `from_rasters` `NotImplementedError` yer tutucusu) ve FFT tabanlı `make_synthetic_world`
- `src/benthic/ipp/vehicle.py` — `VehicleState`, `StepResult`, `observed_cells_along_segment`, `step_vehicle`
- `src/benthic/ipp/reference_model.py` — `BootstrapLogistic` (`ProbClassifier` uyumlu M4 yer tutucusu; eksik sınıflarda `K` sütun)
- `src/benthic/ipp/strategies.py` — `Belief`, partili `build_belief_from_model`, 5 strateji ve `make_strategy`
- `src/benthic/ipp/loop.py` — paylaşılan başlangıç transekti, periyodik sıfırdan yeniden eğitim, M0 metrik değerlendirmesi, `curve.csv` / `trajectory.npz` / `config.yaml` kaydı ve kaldığı yerden devam
- `src/benthic/viz/ipp.py` — `plot_ipp_demo` (`"synthetic world"` başlık zorunluluğu)
- `configs/ipp_synthetic.yaml` — tüm benzetim parametreleri (sıfır sihirli sayı)
- `scripts/ipp_synthetic_demo.py` — ince CLI giriş noktası
- `tests/test_ipp_world_vehicle.py` ve `tests/test_ipp_strategies_loop.py` — T4.1–T4.8 + ek testler
- `results/figures/m4_synthetic_demo.png` — 128×128 demo şekli
- `docs/reports/antigravity-m4-ipp-sim.md` — bu rapor

### GRF Kovaryans Tanımı (`world.py`)
Sentetik dünya etiket alanı ve korelasyonlu öznitelik gürültüsü, izotropik kare-üstel (Gauss) kovaryans fonksiyonuyla 2B FFT spektral sentezi kullanılarak (kenar sarmalanmasını engellemek için dolgulu ızgarada üretilip `(H, W)` kesilerek) örneklenir:

$$C(r) = \exp\!\left(-\frac{r^2}{2\,\ell^2}\right), \quad r = \sqrt{\Delta x^2 + \Delta y^2}\;[\text{m}], \quad \ell = \texttt{corr\_len\_m}$$

Buna karşılık gelen analitik 2B güç spektral yoğunluğu:

$$S(k_x, k_y) = 2\pi \ell^2 \exp\!\left(-\frac{\ell^2 (k_x^2 + k_y^2)}{2}\right), \quad k_x = 2\pi f_x,\; k_y = 2\pi f_y\;[\text{rad/m}]$$

---

## 3. Test Tablosu (T4.1–T4.8)

| ID | Durum | Ölçülen | Beklenen | Tolerans |
|---|---|---|---|---|
| **T4.1** Şerit tarama (`lawnmower`) | PASS | 10×10 dünyada 100/100 hücre gözlendi; şerit aralığı `5.0 m`; yol `≤ 550.0 m` | 100/100 hücre; aralık `= lane_spacing_m`; yol `≤ budget_m` | `1e-9` |
| **T4.2** Bütçe kesme (5 strateji) | PASS | 5 stratejide `dist_m ≤ 300.0 m` ve `budget_m - dist_m < 1e-6 < 20.0 m` | `dist_m ≤ budget_m`, fark `< step_m` | `1e-9` |
| **T4.3** Gözlem geometrisi (elle hesap) | PASS | Yatay, dikey, 45°, köşeden eğimli (eğim 1/3) ve kenar üstü parçalarda tam küme eşitliği | Analitik elle hesaplanmış hücre kümeleri | tam küme eşitliği (`1e-12` sınır) |
| **T4.4** Tekrarlanabilirlik & ortak transekt | PASS | Aynı tohumda birebir aynı yol ve `curve.csv`; farklı tohumda farklı `random` yolu; 5 stratejide ilk transekt ve ilk satır özdeş | Aynı tohum = özdeş; farklı tohum ≠ özdeş | `0.0` (aynı tohum) |
| **T4.5** Sentetik dünya | PASS | Sınıf oranları `[0.5000, 0.3000, 0.2000]`; lojistik doğruluk `0.8269`; ort. yama `22.5` (10 m) vs `372.4` (50 m) hücre | Oranlar `[0.5, 0.3, 0.2]`; `0.533 < acc < 0.99`; `patch(50m) > patch(10m)` | `±0.01` (oranlar) |
| **T4.6** Fayda yönelimi (sahte belief) | PASS | Doğu yarısında belirsizlikte `entropy_greedy`, `bald_greedy` ve `thesis_hybrid` doğuya gitti (`x > 50 m`); `thesis_hybrid` global hedefi doğuda | İlk adım `x > W_m / 2`; global hedef `x > W_m / 2` | — |
| **T4.7** Sınırlar & `valid` maskesi | PASS | 5 stratejide tüm waypoint'ler `[0, W_m] × [0, H_m]` içinde; tüm gözlenen hücreler `world.valid` içinde | 0 sınır ihlali, 0 geçersiz gözlem | `0.0` |
| **T4.8** Uçtan uca (64×64, 5×2 tohum + devam) | PASS | Süre `1.66 s` (`< 60 s`); `curve.csv` şeması tam, `dist_m` kesin artan, `n_obs` monoton artan; 2. koşuda `skipped=True` | `< 60 s`; geçerli `curve.csv` / `trajectory.npz` / `config.yaml` | `< 60 s` |
| **Ek-1** Gerçek etiket sızıntı testi | PASS | `world.labels` permüte edildiğinde 5 stratejinin tamamında seçilen waypoint birebir aynı | `wp_orig == wp_shuffled` | `0.0` |
| **Ek-2** `BootstrapLogistic` & `viz/ipp.py` | PASS | `ProbClassifier` protokolü `True`; tek/eksik sınıfta `K` sütun; `plot_ipp_demo` `"synthetic world"` kontrolü geçti | Protokol & şekil doğrulaması | `1e-6` (olasılık toplamı) |

---

## 4. Demo Özeti (`scripts/ipp_synthetic_demo.py`)

- **Demo şekli:** `results/figures/m4_synthetic_demo.png` (başlık: *"M4 IPP Demo — synthetic world (128x128, cell=5 m, budget=2400 m, 3 seeds)"*)
- **Demo toplam süresi (ilk koşu, 15 koşu, CPU):** `14.98 s` (kaldığı yerden devam / tekrar çalıştırma: `0.71 s`)
- **Strateji başına ortalama süre ve yeniden eğitim sayısı (yalnızca betimsel; M4'te strateji üstünlüğü çıkarımı yapılmaz):**

| Strateji | Ort. koşu süresi (s) | Ort. yeniden eğitim sayısı | Son `acc_unobs` (ort ± std, 3 tohum) | Son `nll_unobs` (ort ± std, 3 tohum) |
|---|---:|---:|---:|---:|
| `lawnmower` | `0.929` | `16.3` | `0.812 ± 0.015` | `0.472 ± 0.040` |
| `random` | `0.959` | `17.0` | `0.783 ± 0.017` | `0.561 ± 0.045` |
| `entropy_greedy` | `0.970` | `17.0` | `0.818 ± 0.005` | `0.454 ± 0.008` |
| `bald_greedy` | `0.919` | `16.3` | `0.816 ± 0.012` | `0.458 ± 0.029` |
| `thesis_hybrid` | `1.027` | `17.0` | `0.825 ± 0.005` | `0.440 ± 0.011` |

### Kullanılan Config Değerleri (`configs/ipp_synthetic.yaml`)
- **Dünya:** `H=128`, `W=128`, `K=3`, `D=6`, `cell_m=5.0`, `corr_len_m=45.0`, `class_props=[0.55, 0.25, 0.20]`, `feature_noise=0.9`, `world_seed=42`
- **Araç:** `budget_m=2400.0`, `init_transect_m=120.0`, `obs_radius_m=2.5`, `obs_flip_prob=0.0`
- **Planlayıcı:** `step_m=25.0`, `n_candidates=16`, `lane_spacing_m=40.0`, `replan_m=150.0`, `goal_block_m=80.0`, `goal_len_m=200.0`, `thesis_progress_weight=0.85`, `thesis_entropy_weight=0.15`
- **Model & Döngü:** `BootstrapLogistic` (`n_members=8`, `c_reg=1.0`, `max_iter=200`, `n_samples=8`, `batch_size=4096`), `refit_every_m=150.0`, `ece_bins=15`, `seeds=[0, 1, 2]`

### Bilinen Sınırlılıklar
- **Araç dinamiği:** Nokta-kütle doğrusal parçalar; dönüş yarıçapı (Dubins), hızlanma, derinlik/irtifa ve deniz akıntısı modellenmemiştir (Spec §3, §9).
- **Gözlem modeli:** Varsayılan etiket gürültüsü `obs_flip_prob = 0.0`; AUV'nin geçtiği hücrelerde doğrudan dünya etiketi açığa çıkar (gerçek kamera sınıflandırmasının vekili).
- **Yer tutucu sınıflandırıcı:** `BootstrapLogistic` yalnızca M4 test/demo içindir; M5'te M3 modelleri (`SVGP`, `DeepEnsemble`) bağlanacaktır.
- **Demo kapsamı:** Yalnızca 3 tohumlu sentetik dünya görselleştirmesidir; stratejiler arası istatistiksel karşılaştırma (≥10 tohum, Wilcoxon) M5'te yapılacaktır.

---

## 5. Komut Çıktıları (AG-00 #4)

```text
> uv run ruff check .
All checks passed!

> uv run pytest -q
....................................                                     [100%]
36 passed in 8.42s

> uv run python scripts/ipp_synthetic_demo.py --config configs/ipp_synthetic.yaml --set loop.overwrite=true
Saved demo figure to results\figures\m4_synthetic_demo.png (total wall time: 14.98s)
Per-strategy summary (descriptive only; no statistical claims in M4):
  lawnmower       | mean_time=0.929s | mean_refits=16.3 | final_acc_unobs=0.812±0.015 | final_nll_unobs=0.472±0.040
  random          | mean_time=0.959s | mean_refits=17.0 | final_acc_unobs=0.783±0.017 | final_nll_unobs=0.561±0.045
  entropy_greedy  | mean_time=0.970s | mean_refits=17.0 | final_acc_unobs=0.818±0.005 | final_nll_unobs=0.454±0.008
  bald_greedy     | mean_time=0.919s | mean_refits=16.3 | final_acc_unobs=0.816±0.012 | final_nll_unobs=0.458±0.029
  thesis_hybrid   | mean_time=1.027s | mean_refits=17.0 | final_acc_unobs=0.825±0.005 | final_nll_unobs=0.440±0.011
```

---

## 6. AÇIK SORULAR / Varsayımlar
1. **`thesis_hybrid` hedefe varışta yeniden planlama ve ziyaret edilen bloklar:** İlk demo koşusunda `thesis_hybrid` hedef kare merkezine ulaştığında (`dist <= step_m`) aynı kareyi `exp(0)=1` nedeniyle tekrar seçip merkez etrafında salınıyordu. Bu nedenle: (a) kare entropisi yalnızca gözlenmemiş geçerli hücreler üzerinden hesaplandı (`sum(H[unobs]) / n_valid`), (b) araç hedef merkeze `≤ step_m` mesafeye ulaştığında o kare `_visited_blocks` kümesine eklenip hemen yeni global hedef seçildi (tüm geçerli kareler gezilirse küme sıfırlanır). Spec §4'teki formül (`mean_entropy(kare) * exp(-dist / goal_len_m)`) korunmuştur; bu hedef-varış kuralının M5 için de uygun olduğu teyit edilmelidir.
2. **`lawnmower` adım bölme:** Şerit taramanın geometrik izini bozmadan diğer stratejilerle aynı `refit_every_m` sıklığında değerlendirilebilmesi için `LawnmowerStrategy` boustrophedon köşe noktaları boyunca `step_m` adımlarıyla ilerler. (Geometrik şerit aralığı ve toplam mesafe değişmez.)
3. **Eşit faydalı adaylarda bağ kırma:** Tamamen gözlenmiş yerel bölgelerde tüm adayların faydası `0.0` olduğunda duvara takılmamak için `TIE_ATOL = 1e-12` içindeki eşit en iyi adaylar arasından tohumlu rastgele seçim yapılır.
4. **Sınır üzerindeki hücreler (`dist == obs_radius_m`):** Hücre merkezi parçaya tam `obs_radius_m` uzaklıktaysa (`dist <= obs_radius_m + 1e-12`, ör. paylaşılan ızgara kenarı boyunca hareket) hücre gözlenmiş sayılır.

---

## 7. Bir Sonraki Adım Önerisi
1. Claude Code'un `antigravity/m4-ipp-sim` dalını denetleyip `main`'e birleştirmesi (AG-03 ve AG-04 birleştirilmeleriyle uyumlu sırada).
2. M5'te `World.from_rasters(...)` fonksiyonunun M1b/M2 çıktılarına bağlanması, `BootstrapLogistic` yerine M3 (`SVGP`, `DeepEnsemble`) sınıflandırıcılarının takılması ve iki gerçek coğrafi bölgede ≥10 tohum + Wilcoxon karşılaştırmalarının koşulması.
