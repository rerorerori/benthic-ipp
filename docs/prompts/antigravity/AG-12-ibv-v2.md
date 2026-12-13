# AG-12 — M5c SAPMA-1: `ibv_v2` ve `bv_greedy` (M5b bittikten sonra, M5c koşusundan ÖNCE)

Çalışma alanı: `benthic-ipp-m5c` (dal `antigravity/m5c-ibv`). Önce `main`'i bu dala birleştir (spec 05c §11 main'de).
**M5b koşusuna dokunma; M5b bitmeden ağır iş başlatma.** Kod ve birim testleri M5b sürerken yazılabilir (CPU hafif).

## Oku
1. `docs/specs/05c-ibv.md` — özellikle **§11 SAPMA-1** (yeni). §1–§10 değişmedi.
2. Mevcut kodun: `src/benthic/ipp/ibv.py`, `src/benthic/ipp/strategies.py`, `src/benthic/experiments/m5c/runner.py`, `configs/m5c.yaml`.

## Yap
1. `ibv.py`: `compute_ibv_utility_from_moments`'e dokunmadan yeni `compute_ibv_v2_utility_from_moments(p_ref, var_ref, var_cand, cov, p_cand)`
   ekle (§11.1 formülü: sınıflar arası ağırlık, 1/(1+λ²Var_l(j)) sönümleme, λ²=π/8, τ²_cl = min(1/(p_cl(1−p_cl)), 1e4),
   referans hücre başına Σ_k p_jk(1−p_jk) üst sınırı). Var_l(j) için `extract_svgp_var_and_cov`'u R üzerinde kullan.
   `compute_ibv_map`'e `version: Literal["v1","v2"] = "v1"` parametresi; varsayılan v1 ile çıktı bit düzeyinde aynı kalmalı.
2. `strategies.py`: `make_strategy("ibv_v2", ...)` ve `make_strategy("bv_greedy", ...)`. `bv_greedy` hücre faydası Σ_k p_ck(1−p_ck),
   `entropy_greedy` ile aynı döngü/aday/eşitlik bozma.
3. curve.csv'ye `ibv_realised` ve `mcp` sütunları (§11.3), **tüm** M5c koşularında. M5 ve M5b çıktılarını etkileme.
4. Testler (`tests/test_m5c_unit.py`): T5c.7–T5c.10 (§11.6). T5c.7 için scipy `multivariate_normal(...).cdf` ve
   `numpy.polynomial.hermite_e.hermegauss(80)` kullan. Mevcut T5c.1–T5c.6 ve tüm repo testleri geçmeli; `ruff check` ve `ruff format` temiz.
5. `configs/m5c.yaml` ve runner: strateji listesi {ibv_greedy, ibv_v2, bv_greedy}; ibv_v2 için τ² ızgarası yok.

## Koş (M5b bittikten sonra)
- Önce §5 pilotu (ibv_greedy τ² seçimi, değişmedi) + `ibv_v2` süre pilotu (2 pilot penceresi × 3 tohum, B=8000).
- DUR koşulları: T5c.9 başarısız (ibv_greedy değişti) → DUR. ibv_v2 tahmini süre > 8 saat → DUR, AÇIK SORU yaz.
- Sonra tam koşu: 3 strateji × 20 pencere × 3 tohum, B=8000. Arka planda, ilerleme günlüğüyle.

## Raporla (`docs/reports/antigravity-m5c-ibv.md` güncelle)
- Test sonuçları (sayı ile), pilot τ² seçimi, süreler, SAPMA listesi.
- Aile C (9 test) ve Aile C' (6 test) tabloları: medyan fark, bootstrap GA, Holm p. `bv_greedy` betimleyici.
- `ibv_realised` ve `mcp` eğrileri (strateji ortalaması). Yorum yapma; Claude bağımsız yeniden hesaplayacak.
- Commit et ama main'e birleştirme.
