# AG-14 — M6: miyopik olmayan planlayıcı (`rollout_hybrid`)

Ortak kurallar: `AG-00-ortak.md`.

**Çalışma alanı:** yeni worktree `C:/Users/reror/Desktop/benthic-ipp-m6`, dal `antigravity/m6-rollout`, `main`'den açılır:
`git -C C:/Users/reror/Desktop/benthic-ipp-m5spec worktree add -b antigravity/m6-rollout C:/Users/reror/Desktop/benthic-ipp-m6 main`.
`main` M5, M5b ve M5c'nin hepsini içerir.

**Başka hiçbir worktree'ye dokunma.** M5, M5b ve M5c sonuç klasörleri yalnızca okunur.

## Oku
1. `docs/specs/06-rollout.md`: **ön kayıt, KESİN.** §2 algoritma, §6 analiz, §7 testler, §9 taslaktan sonraki değişiklikler.
   Spec'ten sapmak gerekirse durup **AÇIK SORU** yaz; kendi başına değiştirme.
2. `src/benthic/ipp/strategies.py`: `ThesisHybridStrategy` (özellikle `select_global_goal`, `_visited_blocks`, RNG kullanımı ve
   `TIE_ATOL`).
3. `src/benthic/ipp/sensing.py` (ya da `observed_cells_along_segment` hangi dosyadaysa orası), `src/benthic/ipp/loop.py`.
4. `src/benthic/experiments/m5c/runner.py` ve `scripts/m5c_run.py`: koşu düzeni, paralellik, `config.yaml` anlık görüntüsü,
   `--wait` kalıbı. M6 runner'ını bunlara benzet.
5. M5 konfigürasyonu: `configs/m5.yaml`. Görev ve planlayıcı parametreleri aynen kullanılacak.

## Yap
1. **`src/benthic/ipp/rollout.py`:**
   - `RolloutHybridStrategy(ThesisHybridStrategy)`. Parametreler: `n_goal_candidates` (G), `depth` (D), `gamma`, `n_label_samples`
     (L, 0 = etiketsiz).
   - Yalnızca küresel hedef seçimini override et; yerel adım ve tetikleyici miras alınsın.
   - Taban politikanın sanal hedef seçimi için `select_global_goal`'un skor kısmını **yan etkisiz** bir yardımcı fonksiyona çıkar:
     RNG kullanmayacak, `_visited_blocks`'a yazmayacak.
   - `ThesisHybridStrategy`'nin davranışı bit düzeyinde değişmemeli; bunu T5r.5 kanıtlar. Yeniden düzenleme gerekiyorsa en küçük
     değişikliği yap.
   - `G = 1` iken §2.5'e uy: kod yolu ve RNG tüketimi thesis_hybrid ile aynı olmalı.
   - Eşit ufuk (§2.2), eşitlik bozma (§2.4) ve `_lab` için ayrı RNG (tohum + 10 000).
   - Sanal maske ve sanal ziyaret kümesi kopya olmalı.
2. **Ucuz güncelleme (§3):** `cheap_belief_update(probs, feats, observed_idx, sampled_labels, lengthscale, eta_max=0.5)`.
   - ℓ = son refit'in ARD uzunluk ölçeklerinin geometrik ortalaması (standartlaştırılmış öznitelik uzayında). Bu değeri
     belief/extras'tan nasıl alacağını belgeleyerek ekle.
   - Bellek: pencere 200 × 200 hücre × gözlenen ~100 hücre için parçalara böl.
3. **`make_strategy`:** üç strateji ekle. `rollout_hybrid` (G = 12, D = 3, L = 0), `rollout_hybrid_d1` (G = 12, D = 1, L = 0),
   `rollout_hybrid_lab` (G = 12, D = 3, L = 4). Parametreler `configs/m6.yaml`'dan okunsun.
4. **Runner ve betik:**
   - Kod `src/benthic/experiments/m6/runner.py` ve `scripts/m6_run.py`. Çıktı düzeni `results/m6/runs/gp/<blok>/<pencere>/<strateji>/b8000/s<tohum>/`
     (`curve.csv`, `config.yaml`, `trajectory`).
   - curve.csv'ye `t_plan_mean_s` sütunu ekle: o ana kadarki yeniden planlama süresi ortalaması.
   - İşçi sayısı 9, `torch_threads` 2, GPU yok.
5. **Yayılım metrikleri (§6 betimleyici):** `src/benthic/analysis/spread.py`.
   - Her bütçe mesafesinde gözlem içeren 200 m blok sayısı (25 üzerinden).
   - Gözlenen hücrelerin sınırlayıcı kutu alanı / pencere alanı.
   - Yol tekrarı oranı.
   - Girdi: koşunun kaydedilmiş yörüngesi ve gözlem maskesi.
   - Bu kodu M5 (thesis_hybrid, lawnmower, entropy_greedy, bald_greedy) ve M5c (ibv_greedy, ibv_v2, bv_greedy) koşularına da uygula.
     M5 ve M5c koşularında gereken veri yoksa yörüngeden yeniden hesapla; o da yoksa AÇIK SORU yaz.
6. **Testler `tests/test_m6_unit.py` ve `tests/test_m6_data.py`:** T5r.1–T5r.6 (spec §7).
   - Tüm repo testleri geçmeli.
   - `ruff check` ve yalnızca **değiştirdiğin dosyalarda** `ruff format`. Repo genelinde format çalıştırma.

## Koş
1. **Önce testler.** T5r.5 başarısızsa DUR: M5 karşılaştırma koşuları yeniden kullanılamaz.
2. **Pilot (§4):** hmb_p00 ve hmb_p01, tohum 0, üç strateji, B = 8000.
   - DUR kuralı (a): `_lab` ortalaması > 10 s/yeniden planlama ise `_lab`'ı çıkar ve SAPMA yaz.
   - DUR kuralı (b): tam koşu tahmini > 8 saat ise DUR.
   - Sonuçları `results/m6/pilot_summary.json`'a yaz.
3. **Tam koşu:** 3 strateji × 20 değerlendirme penceresi × 3 tohum, B = 8000 (180 koşu).
   - Arka planda çalıştır; ilerleme `results/m6/run.log`'a yazılsın.
   - Koşu başlarken `git diff main` çıktısını `results/m6/code_at_launch.patch`'e kaydet.
   - **Koşu sürerken kaynak kodu değiştirme.**

## Raporla (`docs/reports/antigravity-m6-rollout.md`)
- Test sonuçları (sayılarla), pilot süreleri ve SAPMA listesi.
- Aile R (6 test) ve Aile R' (6 test) tabloları: medyan fark, medyanın bootstrap %95 GA'sı, n_neg, Holm p, eşdeğerlik.
- Betimleyiciler: `_lab`, acc, ece, yayılım ve tekrar metrikleri. Yayılım için M5 ve M5c stratejileri de aynı tabloda olsun.
- Bir şekil: stratejilere göre NLL–mesafe eğrileri (pencere medyanı).
- **Yorum yapma;** Claude bağımsız olarak yeniden hesaplayacak.
- Dalına commit et, **main'e birleştirme**, push etme.
