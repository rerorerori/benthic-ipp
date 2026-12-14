# AG-16 — M8: görev içi öğrenmede öğrenilmiş temsiller (Z, HZ)

Ortak kurallar: `AG-00-ortak.md`.

**Çalışma alanı:** yeni worktree `C:/Users/reror/Desktop/benthic-ipp-m8`, dal `antigravity/m8-learned`, `main`'den açılır:
`git -C C:/Users/reror/Desktop/benthic-ipp-m5spec worktree add -b antigravity/m8-learned C:/Users/reror/Desktop/benthic-ipp-m8 main`.

**Sıra:** M7 tam koşusu sürerken yalnızca kodlama ve **birim** testleri yapılır. Gerçek veri testleri (T8.3), pilot ve tam koşu
**M7 koşusu bittikten sonra** başlar; CPU paylaşılmaz. M7 worktree'sine dokunma; M5, M5c, M6 ve M7 sonuç klasörleri yalnızca okunur.

## Oku
1. `docs/specs/08-learned-features.md`: **ön kayıt, KESİN.** §2 öznitelik setleri, §4 koşu sayısı ve pilot, §5 testler, §6 analiz.
   Spec'ten sapmak gerekirse durup **AÇIK SORU** yaz; kendi başına değiştirme.
2. `src/benthic/ipp/world.py`: `features.tif` ve `feat_valid.tif` nasıl yükleniyor; öznitelik seti seçimi buraya eklenecek.
3. M5 runner'ı ve `configs/m5.yaml`: GP ayarları, lawnmower bütçe eşleme, stratejiler. M8 bunlarla aynı olacak.
4. `src/benthic/experiments/m6/runner.py`, `scripts/m6_run.py`: koşu düzeni, paralellik, `config.yaml` anlık görüntüsü.
5. Veri: `C:/Users/reror/Desktop/benthic-ipp/data/processed/<blok>/ssl_depth_bs.tif` ve `ssl_depth_bs_meta.json` (32 bant,
   M2b CAE). Kodlayıcı **yeniden eğitilmez**; raster olduğu gibi kullanılır.

## Yap
1. **Öznitelik seti seçimi** (`world.py` ya da yeni `src/benthic/ipp/feature_sets.py`): `feature_set ∈ {H, Z, HZ}`.
   - `H`: mevcut `features.tif`. Varsayılan; mevcut davranış bit düzeyinde değişmemeli (T8.3).
   - `Z`: `ssl_depth_bs.tif`, 32 bant.
   - `HZ`: H'nin 17 bandı + Z'nin 32 bandı, bu sırayla (T8.2). Standartlaştırma model içinde, M5 ile aynı yöntemle.
   - Geçerli hücre maskesi: H geçerli maskesi ∩ Z'de NaN olmayan hücreler. Atılan hücre oranını pencere başına kaydet (T8.1).
2. **Metrik hücre kümesi (T8.4):** Z ve HZ koşularında hem model hem metrik bu kesişim kümesinde.
   - Pencere başına kesişimin H geçerli kümesinden farkını önce raporla.
   - Fark sıfırsa M5 H koşuları olduğu gibi karşılaştırılır.
   - Fark sıfır değilse, H koşularının NLL'ini kesişim üzerinde yeniden hesaplamak gerekir. M5 koşularında hücre bazında tahmin
     kaydı yoksa **AÇIK SORU** yaz; kendi başına M5'i yeniden koşma.
3. **Sızıntı raporu (§2):** HMB değerlendirme pencereleri ile M2b'nin train/val karoları (`tiles_offshore_half_moon_bay.csv`) arasındaki
   kesişim oranı, pencere başına.
4. **Runner ve betik:** `src/benthic/experiments/m8/runner.py`, `scripts/m8_run.py`, `configs/m8.yaml`.
   - Çıktı: `results/m8/runs/gp/<set>/<blok>/<pencere>/<strateji>/b<B>/s<tohum>/` (`curve.csv`, `config.yaml`, `trajectory.npz`).
   - curve.csv'ye `t_refit_mean_s` sütunu ekle.
   - İşçi 9, `torch_threads` 2, GPU yok.
5. **Testler** `tests/test_m8_unit.py`, `tests/test_m8_data.py`: T8.1–T8.4 (spec §5).
   - Tüm repo testleri geçmeli.
   - `ruff check` ve yalnızca **değiştirdiğin dosyalarda** `ruff format`.

## Koş (M7 bittikten sonra)
1. **Önce testler.** T8.3 başarısızsa DUR.
2. **Pilot (§4):** hmb_p00 ve hmb_p01, tohum 0, Z ve HZ; lawnmower B = 8000 ve thesis_hybrid (8 koşu).
   - Yakınsama: son NLL sonlu ve hiçbir refit başarısız değil; aksi halde DUR.
   - Tam koşu tahmini > 10 saat ise önce entropy_greedy çıkarılır, sonra tohum sayısı 3 → 2. Her adım SAPMA olarak yazılır.
   - Sonuçlar `results/m8/pilot_summary.json`.
3. **Tam koşu:** 2 set × 20 değerlendirme penceresi × 3 tohum × (lawnmower 3 bütçe + thesis_hybrid + entropy_greedy) = 600 koşu.
   - Arka planda; ilerleme `results/m8/run.log`.
   - Başlarken `git diff main` → `results/m8/code_at_launch.patch`.
   - **Koşu sürerken kaynak kodu değiştirme.**

## Raporla (`docs/reports/antigravity-m8-learned.md`)
- Test sonuçları (sayılarla), pilot süreleri, SAPMA listesi, T8.1/T8.4 hücre farkları, sızıntı kesişim oranları.
- Aile L (6 test) ve Aile L' (12 test) tabloları: medyan fark, medyanın bootstrap %95 GA'sı (10 000, tohum 42), n_neg, Holm p,
  eşdeğerlik (±0.01 nat). H karşılaştırma koşuları M5'ten.
- Betimleyiciler: bölge bazında (Bodega ayrı), acc, ece, refit süresi.
- Bir şekil: H, Z, HZ için lawnmower ve thesis_hybrid NLL–mesafe eğrileri (pencere medyanı).
- **Yorum yapma;** Claude bağımsız olarak yeniden hesaplayacak.
- Dalına commit et, **main'e birleştirme**, push etme.
