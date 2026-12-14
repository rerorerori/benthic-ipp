# AG-13 — M5c kodunun bağımsız incelemesi (Claude'un yazdığı ibv_v2, bv_greedy ve testler)

Bu turda AG-12'yi Claude uyguladı (`benthic-ipp-m5c`, dal `antigravity/m5c-ibv`, **commit edilmemiş** değişiklikler).
Spec, kod ve testleri aynı kişi yazdığı için bağımsız bir göz gerekiyor. Görevin **incelemek ve raporlamak**, düzeltmek değil.

## KESİN KURALLAR
- **`benthic-ipp-m5c` içindeki hiçbir dosyayı değiştirme, commit etme, dal değiştirme.** M5c koşusu bu kodla arka planda çalışıyor
  (`scripts/m5c_run.py`; günlük `results/m5c/run.log`). Kaynak dosya değişirse ProcessPool'un sonraki aşaması farklı kodla koşar.
- Koşuyu durdurma, `results/m5c/` altına yazma.
- Deneme gerekiyorsa kodu ayrı bir klasöre kopyala (ör. `C:/Users/reror/Desktop/m5c_review/`) ve orada çalıştır. Ağır iş yapma:
  9 işçi CPU'yu kullanıyor. Gerçek veri testi (madde 3) için en fazla 2 iş parçacığı kullan.
- Çıktın tek bir dosya: `C:/Users/reror/Desktop/benthic-ipp-m5spec/docs/reports/antigravity-m5c-review.md`.

## Değişiklikleri gör
```
cd C:/Users/reror/Desktop/benthic-ipp-m5c
git diff            # ya da results/m5c/code_at_launch.patch
git status --short  # yeni dosyalar: scripts/m5c_run.py, tests/data/t5c9_ref.npz
```
Referans: `C:/Users/reror/Desktop/benthic-ipp-m5spec/docs/specs/05c-ibv.md` §5, §11 ve `docs/prompts/antigravity/AG-12-ibv-v2.md`.

## İncelenecekler (öncelik sırasıyla)
1. **`ibv_v2` formülü** — `src/benthic/ipp/ibv.py::compute_ibv_v2_utility_from_moments` ve `compute_ibv_map(version="v2")`.
   §11.1 ile terim terim karşılaştır: w_jl (sınıflar arası terim, 1/(1+λ²Var_l(j)), λ²=π/8), τ²_cl = min(1/(p_cl(1−p_cl)), 1e4)
   (p_cl adayın ortalama olasılığı), referans başına Σ_k p_jk(1−p_jk) kırpması, j üzerinden toplam. Ayrıca:
   - einsum indeksleri ve eksen sırası (K, N_c, M) doğru mu?
   - Var_l(j) `extract_svgp_var_and_cov(gp, x_ref, x_ref[:1])` ile alınıyor; bu R'nin değişimsel sonsal köşegeni mi?
   - p_cand ve p_ref aynı `belief.probs` (T=1) mi? Geçersiz hücreler karışıyor mu?
   - Elle küçük bir örnek (K=3, 2 aday, 2 referans) hesaplayıp fonksiyonla karşılaştır.
2. **T5c.7 kahin testi** (`tests/test_m5c_unit.py::test_t5c_7_binary_oracle`). Spec'teki [0.7, 1.25] bandı σ²=4, p=0.1'de tutmadı
   (0.68). Claude, sonucu gördükten sonra bandı σ² ≤ 2 ile, "u₀'dan daha yakın" koşulunu da σ² ≥ 4 veya 0.3 ≤ p ≤ 0.7 ile sınırladı.
   Değerlendir: (a) Kahin doğru mu (Anyosa Denk. 16, α=0.58)? (b) K=2'de "2·Δ_exact" karşılaştırması ve tek gizli fonksiyonun
   bilgilendirici kabul edilmesi doğru kurulum mu? (c) Daraltma meşru mu, yoksa formülde bir sorunu mu gizliyor?
3. **T5c.9 gerçek veri sürümü eksik.** Spec "T5c.4 ile aynı yöntem, 2 koşu" diyor; Claude yalnızca sentetik dünyada, değişiklik
   öncesi koddan (`git show 3183b67:src/benthic/ipp/ibv.py`) üretilmiş referansla karşılaştırdı. Kopya klasörde: değişiklik öncesi
   ve sonrası kodla aynı gerçek pencerede (`hmb_p00`, tohum 0) kısa bütçeli (örn. 1500 m) `ibv_greedy` görevini iki kez koş,
   `curve.csv`'nin ortak sütunları ve yörünge bit düzeyinde aynı mı?
4. **T5c.10 zayıf.** "Aynı aday kümesi" yalnızca `next_waypoint`'in paylaşıldığı kontrol edilerek test ediliyor. Gerçek bir
   kontrol öner ya da kopya klasörde dene (aynı durumda `generate_candidates` çıktısı iki strateji için aynı, seçim farklı olabilir).
5. **Koşu betiği** (`scripts/m5c_run.py`, `src/benthic/experiments/m5c/runner.py`):
   - τ² seçimi §5'e uygun mu (ortalama son NLL'i en düşük, eşitlikte 1)?
   - Süre tahmini, 6 saat (n_ref 512) ve 8 saat (DUR) kuralları doğru mu?
   - `M5cMetricsHook`: `ibv_realised` ve `mcp` §11.3 tanımıyla aynı mı? Satırlar curve satırlarıyla hizalı mı?
   - Tam koşu ızgarası 3 × 20 × 3 = 180, yol düzeni `runs/gp/<blok>/<pencere>/<strateji>/b8000/s<tohum>/` mi?
   - `bv_greedy` geçersiz hücrelerde (probs = 1/3) fayda alıyor mu? (`segment_utility` yalnızca geçerli hücreleri toplamalı.)

## Rapor biçimi
Her madde için: **SORUN YOK / KÜÇÜK / HATA**, kanıt (dosya:satır, sayı), önerilen düzeltme (kod parçası olarak, dosyaya yazmadan).
HATA varsa hangi koşuların yeniden koşulması gerektiğini yaz (`ibv_greedy`, `ibv_v2`, `bv_greedy`, pilot).
Sonda tek satır karar: "Koşu olduğu gibi devam edebilir" ya da "Şu koşular yeniden koşulmalı: …".
Düzeltmeleri Claude uygulayacak.
