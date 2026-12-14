# AG-17 — M9: seyir hatası altında görev içi öğrenme (sentetik kayma)

Ortak kurallar: `AG-00-ortak.md`.

**Çalışma alanı:** yeni worktree `C:/Users/reror/Desktop/benthic-ipp-m9`, dal `antigravity/m9-drift`, `main`'den açılır:
`git -C C:/Users/reror/Desktop/benthic-ipp-m5spec worktree add -b antigravity/m9-drift C:/Users/reror/Desktop/benthic-ipp-m9 main`.

**Sıra:** M7 ve M8 koşuları sürerken yalnızca kodlama ve **birim** testleri yapılır. Gerçek veri testi (T9.1), pilot ve tam koşu
**M8 tam koşusu bittikten sonra** başlar; CPU paylaşılmaz. M7 ve M8 worktree'lerine dokunma; diğer sonuç klasörleri yalnızca okunur.
HoloOcean kullanılmaz.

## Oku
1. `docs/specs/09-nav-drift.md`: **ön kayıt, KESİN.** §2 kayma modeli, §3 iki çerçeve, §4 koşu sayısı ve pilot, §5 testler, §6 analiz.
   Spec'ten sapmak gerekirse durup **AÇIK SORU** yaz; kendi başına değiştirme.
2. `src/benthic/ipp/loop.py` (`run_mission`: hareket adımı, gözlem ekleme, `observed_mask` ve `observed_labels`, refit) ve
   `src/benthic/ipp/vehicle.py` (`observed_cells_along_segment`, `VehicleState`).
3. `src/benthic/ipp/strategies.py`: lawnmower ve thesis_hybrid; planlayıcının hangi durum alanlarını okuduğu.
4. M5 runner'ı ve `configs/m5.yaml`; M6/M7 runner kalıbı (`src/benthic/experiments/m7/runner.py`).

## Yap
1. **`src/benthic/ipp/drift.py`:** `DriftModel(kappa, sigma_theta_deg_per_sqrt_km=10.0, seed)`.
   - e(0) = 0; θ(0) ~ U[0, 2π); her hareket adımında Δθ ~ N(0, σ_θ²·Δs) ve e += κ·Δs·[cos θ, sin θ] (§2).
   - Ayrı RNG: tohum + 20 000. Planlayıcı ve model RNG'sine dokunmaz (T9.5).
   - κ = 0 iken hiçbir RNG çekmez ve e her zaman 0'dır.
2. **Döngüde iki çerçeve (§3)**, `loop.py` içinde en küçük değişiklikle:
   - `VehicleState`'teki konum **tahmini** konumdur; planlayıcı, bütçe, gözlem maskesi ve ziyaret edilen bloklar onu kullanır.
   - Gerçek konum p = p̂ − e. Etiket, gerçek yol parçası boyunca `observed_cells_along_segment` ile bulunan hücrelerden gelir.
   - Her gerçek hücre (r, c) için tahmini hücre = (r, c) + e'nin en yakın hücre karşılığı. Model `features[r̂, ĉ]` ile `labels[r, c]`
     çiftini görür; `observed_mask` ve `observed_labels` tahmini hücreye yazılır. Çakışmada son gözlem geçerli.
   - Gerçek hücre geçersiz ya da pencere dışındaysa etiket yok; tahmini hücre geçersiz ya da pencere dışındaysa gözlem yazılmaz.
     İkisini ayrı sayaçlarla say.
   - e, adım sonunda güncellenir; adım içindeki gerçek yol, başlangıç ve bitiş hataları arasında doğrusal ara değerlemeyle bulunur.
   - Değerlendirme (`nll`, `acc`, `ece`) değişmez.
   - **κ = 0 iken davranış M5 ile bit-özdeş olmalı** (T9.1).
3. **Kayıtlar:** curve.csv'ye `drift_m` (|e|), `n_lost_true`, `n_lost_est`, `frac_mislabeled` (gerçek ve tahmini hücrenin referans
   sınıfı farklı olan gözlemlerin birikimli payı). `trajectory.npz`'ye gerçek yol noktaları da eklenir.
4. **Runner ve betik:** `src/benthic/experiments/m9/runner.py`, `scripts/m9_run.py`, `configs/m9.yaml` (κ seviyeleri, σ_θ).
   - Çıktı: `results/m9/runs/gp/k<κ>/<blok>/<pencere>/<strateji>/b<B>/s<tohum>/`.
   - İşçi 9, `torch_threads` 2, GPU yok.
5. **Testler** `tests/test_m9_unit.py`, `tests/test_m9_data.py`: T9.1–T9.5 (spec §5).
   - Tüm repo testleri geçmeli.
   - `ruff check` ve yalnızca **değiştirdiğin dosyalarda** `ruff format`.

## Koş (M8 bittikten sonra)
1. **Önce testler.** T9.1 başarısızsa DUR.
2. **Pilot (§4):** hmb_p00 ve hmb_p01, tohum 0, κ = 0.005; lawnmower B = 8000 ve thesis_hybrid (4 koşu).
   - Tam koşu tahmini > 8 saat ise DUR.
   - Gözlem kaybı oranı (iki sayaç toplamı / denenen gözlem) > %20 ise DUR.
   - Sonuçlar `results/m9/pilot_summary.json`.
3. **Tam koşu:** 2 κ × 20 değerlendirme penceresi × 3 tohum × (lawnmower 3 bütçe + thesis_hybrid) = 480 koşu.
   - Arka planda; ilerleme `results/m9/run.log`.
   - Başlarken `git diff main` → `results/m9/code_at_launch.patch`.
   - **Koşu sürerken kaynak kodu değiştirme.**

## Raporla (`docs/reports/antigravity-m9-drift.md`)
- Test sonuçları (sayılarla), pilot süreleri, SAPMA listesi.
- Aile N (12 test) ve Aile N' (6 test) tabloları: medyan fark, medyanın bootstrap %95 GA'sı (10 000, tohum 42), n_neg, Holm p,
  eşdeğerlik (±0.01 nat). κ = 0 karşılaştırma koşuları M5'ten.
- Betimleyiciler: bölge medyanları, acc, ece, görev sonu |e| dağılımı, gözlem kaybı, yanlış hücreye düşme oranı.
- Bir şekil: κ ∈ {0, 0.001, 0.005} için lawnmower ve thesis_hybrid NLL–mesafe eğrileri (pencere medyanı).
- **Yorum yapma;** Claude bağımsız olarak yeniden hesaplayacak.
- Dalına commit et, **main'e birleştirme**, push etme.
