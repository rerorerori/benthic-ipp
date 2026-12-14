# AG-15 — M7: öznitelik uzayında kapsama (`fcover_hybrid`)

Ortak kurallar: `AG-00-ortak.md`.

**Çalışma alanı:** yeni worktree `C:/Users/reror/Desktop/benthic-ipp-m7`, dal `antigravity/m7-fcover`, `main`'den açılır:
`git -C C:/Users/reror/Desktop/benthic-ipp-m5spec worktree add -b antigravity/m7-fcover C:/Users/reror/Desktop/benthic-ipp-m7 main`.
`main` M5, M5b, M5c ve M6'nın hepsini içerir.

**Başka hiçbir worktree'ye dokunma.** M5, M5c ve M6 sonuç klasörleri yalnızca okunur.

## Oku
1. `docs/specs/07-feature-cover.md`: **ön kayıt, KESİN.** §2 stratejiler, §4 koşu sayısı ve pilot, §5 testler, §6 analiz,
   §8 taslaktan sonraki değişiklikler. Spec'ten sapmak gerekirse durup **AÇIK SORU** yaz; kendi başına değiştirme.
2. `src/benthic/ipp/strategies.py`: `ThesisHybridStrategy`, özellikle `_score_all_blocks` (M6'da yan etkisiz hale getirildi),
   hücre faydasının (entropi) nerede hesaplandığı, RNG kullanımı ve `TIE_ATOL`.
3. `src/benthic/ipp/rollout.py` ve `src/benthic/experiments/m6/runner.py`, `scripts/m6_run.py`: alt sınıf kalıbı, koşu düzeni,
   paralellik, `config.yaml` anlık görüntüsü. M7 runner'ını bunlara benzet.
4. `src/benthic/analysis/spread.py`: yayılım metrikleri aynen kullanılacak.
5. `configs/m5.yaml`: görev ve planlayıcı parametreleri aynen; lawnmower şerit aralığı kuralı.

## Yap
1. **Hücre faydasını parametreleştir** (`strategies.py`):
   - `ThesisHybridStrategy`'ye bir `utility` kancası ekle. Varsayılan entropidir ve mevcut davranış bit düzeyinde değişmemelidir.
   - En küçük değişikliği yap. T7.1 ve T7.6 bunu kanıtlar.
2. **`src/benthic/ipp/fcover.py`:**
   - `fit_feature_clusters(feats, valid, K=32, seed=0, n_init=4)`: k-means++ (scikit-learn). Yalnızca öznitelik ve valid maskesini
     kullan; `label.tif` açılmayacak (T7.2).
   - Küme başına gözlem sayacı `n_obs,k`: gözlem maskesinden artımlı güncellenir. Aynı hücre iki kez sayılmaz.
   - δ(c) = 1 / (1 + n_obs,k(c) / m), m = 10.
   - `FCoverHybridStrategy` (u = δ) ve `FCoverEntHybridStrategy` (u = H / log K_sınıf · δ).
   - Boş küme (n_k = 0) çıkarsa hata ver; pilotta DUR kuralı bu.
3. **`cover_then_adapt`:**
   - İlk ρB = 0.5·B metre lawnmower. Şerit aralığı, desen tam ρB kullanacak şekilde M5 kuralıyla seçilir.
   - Sonra thesis_hybrid, lawnmower'ın bittiği noktadan ve o ana kadarki gözlem maskesiyle başlar.
   - Bütçeye bağlı: B ∈ {4000, 5500, 8000} ayrı koşulur, çıktı `b<B>` klasörlerine.
4. **`make_strategy`:** `fcover_hybrid`, `fcover_ent_hybrid`, `cover_then_adapt` adları. Parametreler `configs/m7.yaml`'dan
   (K, m, ρ, k-means tohumu, n_init).
5. **Runner ve betik:** `src/benthic/experiments/m7/runner.py`, `scripts/m7_run.py`.
   - Çıktı: `results/m7/runs/gp/<blok>/<pencere>/<strateji>/b<B>/s<tohum>/` (`curve.csv`, `config.yaml`, `trajectory.npz`).
   - curve.csv'ye ek sütunlar: `n_clusters_obs` (en az bir gözlem içeren küme, 32 üzerinden) ve `pi_cover` (π-ağırlıklı kaplama).
   - İşçi 9, `torch_threads` 2, GPU yok.
6. **Testler** `tests/test_m7_unit.py` ve `tests/test_m7_data.py`: T7.1–T7.6 (spec §5).
   - Tüm repo testleri geçmeli.
   - `ruff check` ve yalnızca **değiştirdiğin dosyalarda** `ruff format`.

## Koş
1. **Önce testler.** T7.1 ya da T7.6 başarısızsa DUR: M5 karşılaştırma koşuları yeniden kullanılamaz.
2. **Pilot (§4):** hmb_p00 ve hmb_p01, tohum 0, üç strateji, B = 8000 (6 koşu).
   - Tam koşu tahmini > 8 saat ise DUR.
   - Boş küme varsa DUR.
   - Sonuçlar `results/m7/pilot_summary.json`.
   - K ∈ {16, 64} duyarlılığını yalnızca bu iki pilot pencerede, `fcover_hybrid` için koş (betimleyici).
3. **Tam koşu:**
   - `fcover_hybrid` ve `fcover_ent_hybrid`: 20 değerlendirme penceresi × 3 tohum, B = 8000 (120 koşu).
   - `cover_then_adapt`: 20 × 3 × 3 bütçe (180 koşu).
   - Toplam 300 koşu. Arka planda çalıştır; ilerleme `results/m7/run.log`'a yazılsın.
   - Koşu başlarken `git diff main` çıktısını `results/m7/code_at_launch.patch`'e kaydet.
   - **Koşu sürerken kaynak kodu değiştirme.**

## Raporla (`docs/reports/antigravity-m7-fcover.md`)
- Test sonuçları (sayılarla), pilot süreleri ve SAPMA listesi.
- Aile F (6 test) ve Aile F' (9 test) tabloları: medyan fark, medyanın bootstrap %95 GA'sı (10 000, tohum 42), n_neg, Holm p,
  eşdeğerlik (±0.01 nat). Karşılaştırma koşuları M5'ten (lawnmower ve thesis_hybrid, GP, T = 1), yeniden koşulmaz.
- Betimleyiciler: bölge medyanları, acc, ece, yayılım metrikleri (`spread.py`), küme kaplaması, K duyarlılığı.
- Bir şekil: stratejilere göre NLL–mesafe eğrileri (pencere medyanı); M5 lawnmower ve thesis_hybrid de çizilsin.
- **Yorum yapma;** Claude bağımsız olarak yeniden hesaplayacak.
- Dalına commit et, **main'e birleştirme**, push etme.
