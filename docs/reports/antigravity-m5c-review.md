# AG-13: M5c Kodunun Bağımsız İnceleme Raporu

**İncelenen çalışma alanı:** `C:\Users\reror\Desktop\benthic-ipp-m5c` (`antigravity/m5c-ibv`, commit edilmemiş AG-12 değişiklikleri; inceleme sırasında hiçbir dosya değiştirilmedi, koşuya dokunulmadı).
**Referanslar:** `benthic-ipp-m5spec/docs/specs/05c-ibv.md` (§5, §11) ve `benthic-ipp-m5spec/docs/prompts/antigravity/AG-12-ibv-v2.md`.
**Bağımsız doğrulama ortamı:** Yalnızca ayrı scratch kopyası (`torch_threads=2`, tek süreç; ana klasör ve `benthic-ipp-m5c` salt-okunur).

---

## Özet Tablo

| # | İncelenen Başlık | Sınıf | Çalışan Koşuya Etki |
|---|---|---|---|
| 1 | `ibv_v2` formülü (`src/benthic/ipp/ibv.py`) | **SORUN YOK** | Yok (savunmacı `clip` iyileştirmesi opsiyonel) |
| 2 | T5c.7 ikili kahin testi (`tests/test_m5c_unit.py`) | **KÜÇÜK** | Yok (`ibv_v2` doğru; spec §11.6/§11.8 ile test hizalanmalı) |
| 3 | T5c.9 gerçek veri sürümü (`tests/test_m5c_data.py`) | **KÜÇÜK** | Yok (gerçek `hmb_p00` koşusu bit-düzeyinde özdeş doğrulandı) |
| 4 | T5c.10 zayıf aday kontrolü (`tests/test_m5c_unit.py`) | **KÜÇÜK** | Yok (aynı aday kümesi + farklı seçim davranışsal olarak doğrulandı) |
| 5 | Koşu betiği, `runner.py`, `M5cMetricsHook`, `bv_greedy` | **SORUN YOK** | Yok (3 küçük temizlik/gözlem notu; `bv_greedy` geçersiz hücreleri toplamıyor) |

---

## Madde 1 — `ibv_v2` Formülü

- **Sınıf:** **SORUN YOK**
- **Kanıt:**
  - `src/benthic/ipp/ibv.py:34-35`: `IBV_V2_LAMBDA_SQ = math.pi / 8.0` (`0.3926990817`), `IBV_V2_TAU_SQ_MAX = 1e4` — §11.1 ile birebir aynı.
  - `src/benthic/ipp/ibv.py:160-164` (`w_jl`): `p_sq = np.square(pr)` `(M, K)`, `sum_sq - p_sq` = $\sum_{k \neq l} p_{jk}^2$, `sens = p_sq * ((1 - pr)^2 + (sum_sq - p_sq))`, `damp = 1 + lambda_sq * max(vr.T, 0)` (burada `vr` `(K, M)` olduğundan `vr.T` `(M, K)` = $\mathrm{Var}_l(j)$), `w = (sens / damp).T` `(K, M)`. Terim terim §11.1 ile özdeş.
  - `src/benthic/ipp/ibv.py:166-169` ($\tau^2_{cl}$): `pq_c = pc * (1 - pc)` `(N_c, K)`, `tau_c = min(1 / pq_c, 1e4)`, `denom = max(vc, 0) + tau_c.T` `(K, N_c)`. `p_cand` adayların ortalama olasılığıdır.
  - `src/benthic/ipp/ibv.py:171-173` (`einsum`, eksen sırası ve kırpma): `w` `(K, M)`, `cm` `(K, N_c, M)`, `denom[:, :, None]` `(K, N_c, 1)` → `np.einsum("km,knm->nm", w, np.square(cm) / denom[:, :, None])` eksen `k` ($l$) üzerinde toplar ve `(N_c, M)` üretir; `cap = sum_k p_jk (1 - p_jk)` `(M,)` ile hücre başına kırpılır ve `axis=1` ($j$) üzerinde toplanır. Eksen sırası tam doğrudur.
  - `src/benthic/ipp/ibv.py:277-301` (`Var_l(j)` ve geçersiz hücreler):
    - `valid_rows, valid_cols = np.nonzero(world.valid)` üzerinden yalnızca geçerli hücreler seçilir; `ref_probs` (`:290`) ve `p_valid` (`:301`) aynı `belief.probs`'tan (`T_plan = 1.0`, `runner.py:160`) alınır; geçersiz hücreler hiçbir aşamada karışmaz ve `ibv_grid` içinde `0.0` kalır.
    - `var_ref, _ = extract_svgp_var_and_cov(gp, x_ref, x_ref[:1], chunk_size=chunk_size)` (`:300`) çağrısı `base_vs(cat([x_ref_chunk, x_ref[:1]]))` kovaryans matrisinin üst-sol köşegenini (`:n_b, :n_b`) alır. Bağımsız doğrulamada (eğitilmiş `SparseGPClassifier`, `M=30, K=3`): `base_vs(x_ref).covariance_matrix` köşegeniyle `max_diff = 5.960e-08`, `base_vs(x_ref).variance` ile `max_diff = 8.941e-08` (float32 GPyTorch hassasiyeti içinde birebir aynı).
  - **Bağımsız el hesabı ($K = 3$, 2 aday, 2 referans, asimetrik matrisler):**
    - `p_ref = [[0.5, 0.3, 0.2], [0.1, 0.7, 0.2]]`, `var_ref = [[0.8, 1.2], [0.5, 2.0], [1.5, 0.3]]`, `var_cand = [[0.4, 1.1], [0.9, 0.6], [1.3, 0.7]]`, `p_cand = [[0.6, 0.25, 0.15], [0.2, 0.5, 0.3]]`, `cov = [[[0.5, -0.2], [0.1, 0.7]], [[-0.3, 0.4], [0.6, -0.5]], [[0.2, 0.8], [-0.4, 0.3]]]`.
    - Skaler döngülü el hesabı: `u_hand = [0.00883414, 0.00878082]`, `compute_ibv_v2_utility_from_moments`: `u_code = [0.00883414, 0.00878082]`, **`max_abs_diff = 1.735e-18`**.
  - *Küçük savunma notu (`ibv.py:166-168`):* `pc` teorik olarak `1.0 + 1e-15` veya `-1e-15` gibi sayısal taşma alırsa `pq_c < 0` olup `1.0 / pq_c` büyük negatif sayı üretir ve `np.minimum(..., 1e4)` negatif değeri korur (mevcut GP softmax çıktısı `[0, 1]` içinde olduğundan gerçek koşuda tetiklenmez).
- **Önerilen düzeltme (opsiyonel savunma, acil değil):**
  ```python
  # src/benthic/ipp/ibv.py:166-168
  pc_clip = np.clip(pc, 0.0, 1.0)
  pq_c = pc_clip * (1.0 - pc_clip)  # (N_c, K), garantili >= 0
  with np.errstate(divide="ignore"):
      tau_c = np.minimum(1.0 / pq_c, float(tau_sq_max))
  ```

---

## Madde 2 — T5c.7 İkili Kahin Testi

- **Sınıf:** **KÜÇÜK** *(formülde hata yok; spec §11.6/§11.8 ile test arasındaki sonradan daraltma uyumsuzluğu düzeltilmeli)*
- **Kanıt:**
  - **(a) Kahin doğruluğu (`tests/test_m5c_unit.py:327-348`):** İkili probit/Anyosa ($\alpha = 0.58$) modelinde $f \sim \mathcal{N}(\mu, \sigma^2)$ ve güncelleme sonrası $\hat{\mu} \sim \mathcal{N}(\mu, \xi^2)$, kalan varyans $\sigma^2 - \xi^2$ için $m = \alpha\mu/\sqrt{1+\alpha^2\sigma^2}$ ve $\rho = -\alpha^2\xi^2/(1+\alpha^2\sigma^2)$ ile $\Delta_{\text{exact}} = \Phi(m)\Phi(-m) - \Phi_2(m, -m; \rho)$ kapalı formu ve 80 noktalı Gauss–Hermite integrali **matematiksel olarak tam doğrudur**.
  - **(b) $K=2$ kurulumu (`tests/test_m5c_unit.py:351-365, 383-384`):** 2-sınıflı softmax'ta $p_0 = \sigma(f_0 - f_1)$ ve $f_1 \equiv 0$ ($\mathrm{Cov}_1 = 0$) indirgemesinde toplam Bernoulli varyansı $\sum_{k=0}^1 p_k(1-p_k) = 2 p(1-p)$ olup sınıflar arası terim $w_{j,0} = 2 p^2(1-p)^2 / (1+\lambda^2\sigma^2)$ verir; dolayısıyla `u1 / (2 * d_ex)` kıyası **doğru bir kurulumdur**. (`ratio_u0 = (p(1-p))^2 * x2 / d_ex` ise `u0`'ın eksik 2 çarpanını affederek `u0`'a olabilecek en cömert ölçeği vermektedir.)
  - **(c) Daraltma neden gerekti ve formülde hata gizliyor mu?**
    - Plackett özdeşliğiyle $\xi^2 \to 0$ limitinde $\Delta_{\text{exact}} = \phi(m)^2 \cdot \frac{\alpha^2 \xi^2}{1 + \alpha^2 \sigma^2} + O(\xi^4)$ olur. Dolayısıyla tam analitik oran iki çarpana ayrışır:
      $$\frac{u_1 / 2}{\Delta_{\text{exact}}} \xrightarrow{\xi^2 \to 0} \underbrace{\left(\frac{p(1-p)}{\alpha\,\phi(\Phi^{-1}(p))}\right)^2}_{R_p(p)} \times \underbrace{\frac{1 + \alpha^2 \sigma^2}{1 + \lambda^2 \sigma^2}}_{R_\sigma(\sigma^2)}$$
    - Bağımsız sayısal tablo ($\xi^2 = 0.1\,\sigma^2$, `alpha = 0.58`, `lambda^2 = pi/8 = 0.3927`, karşılaştırma `old_lam = 0.58^2 = 0.3364`):

      | $p$ | $R_p(p)$ | $\sigma^2=0.5$ (`u1` / `old_lam` / `u0`) | $\sigma^2=1.0$ (`u1` / `old_lam` / `u0`) | $\sigma^2=2.0$ (`u1` / `old_lam` / `u0`) | $\sigma^2=4.0$ (`u1` / `old_lam` / `u0`) |
      |---|---|---|---|---|---|
      | `0.1 / 0.9` | `0.782` | `0.754` / `0.773` / `0.903` | `0.735` / `0.766` / `1.024` | `0.709` / `0.757` / `1.266` | **`0.681`** / `0.746` / `1.751` |
      | `0.3 / 0.7` | `1.084` | `1.057` / `1.082` / `1.264` | `1.037` / `1.081` / `1.444` | `1.010` / `1.078` / `1.804` | `0.981` / `1.076` / `2.523` |
      | `0.5` | `1.167` | `1.140` / `1.167` / `1.364` | `1.120` / `1.167` / `1.560` | `1.093` / `1.167` / `1.952` | `1.065` / `1.167` / `2.737` |

    - **Yargı:** `p=0.1, s2=4` noktasındaki **`0.681`** formülde bir hatayı gizlemiyor. Eski $\lambda^2 = 0.58^2 = 0.3364$ sabitinde **tüm** tablo `[0.746, 1.167] ⊂ [0.7, 1.25]` içindeydi. §11.8'de kodun sabiti $\lambda^2 = \pi/8 = 0.3927$'ye yükseltilip kahin $\alpha = 0.58$'de bırakılınca $\sigma^2 = 4$'te $R_\sigma(4) = 2.3456/2.5708 = 0.9124$ çarpanı geldi ve `0.746 × 0.9124 = 0.681` ile `0.70` alt sınırının `0.019` altına indi.
    - Benzer şekilde `p ∈ {0.1, 0.9}, s2 = 2.0` noktasında `u0`'ın `1.266` (`|log|=0.236`) ile `u1`'in `0.709` (`|log|=0.344`) değerini geçmesi, `u0`'ın eksik sönümlemesinin (`1 + 0.3364·2 = 1.67`) lojistik-probit kuyruk hatasını (`0.782`) rastlantısal olarak götürmesindendir (**hata sönümlemesi**); $\sigma^2 = 4$'te `u0 = 1.751` (`|log|=0.560`) iken `u1 = 0.681` (`|log|=0.384`) açıkça üstündür.
    - **Sorun nerededir?** `docs/specs/05c-ibv.md:170` "tolerans `[0.7, 1.25]` değişmez" derken `tests/test_m5c_unit.py:385-390` testin geçmesi için sonucu gördükten sonra `if s2 <= 2.0:` ve `if s2 >= 4.0 or (s2 >= 2.0 and 0.3 <= p_t <= 0.7):` eklemiştir (`AGENTS.md §8` ile biçimsel çelişki).
- **Önerilen düzeltme (spec + test hizalaması):**
  - Spec §11.6 ve §11.8'e yukarıdaki $R_p(p)\cdot R_\sigma(\sigma^2)$ analitik açıklaması yazılmalı ve test ya tüm $\sigma^2 \le 4$ ızgarasında analitik alt sınır `[0.65, 1.25]` (veya kahin $\alpha = \sqrt{\pi/8}$ eşleşmesiyle) ile koşturulmalıdır:
  ```python
  # tests/test_m5c_unit.py:387-395 (spec §11.8 güncellendikten sonra)
  # Analitik alt sınır: R_p(0.1) * R_sigma(4) ≈ 0.713, sonlu xi^2 ile ~0.68
  assert 0.65 <= ratio_u1 <= 1.25, (p_t, s2, frac, ratio_u1)
  if s2 >= 4.0 or (s2 >= 2.0 and 0.3 <= p_t <= 0.7):
      assert abs(np.log(ratio_u1)) < abs(np.log(ratio_u0))
  ```

---

## Madde 3 — T5c.9 Gerçek Veri Sürümü Eksik

- **Sınıf:** **KÜÇÜK** *(kod bit-düzeyinde tamamen uyumlu; yalnızca `@pytest.mark.data` gerçek veri testi eksik)*
- **Kanıt:**
  - `docs/specs/05c-ibv.md:161`: *"T5c.9: `ibv_greedy` çıktısı bu değişiklikten sonra bit düzeyinde aynı (T5c.4 ile aynı yöntem, 2 koşu)."*
  - `tests/test_m5c_unit.py:495-549`: Yalnızca 20×20 sentetik dünyada `tests/data/t5c9_ref.npz` ile karşılaştırıyor; `tests/test_m5c_data.py`'ye gerçek veri T5c.9 eklenmemiş.
  - **Bağımsız gerçek veri doğrulaması (ayrı scratch kopyasında, `hmb_p00`, `seed=0`, `B = 1500 m`, `torch_threads=2`, tek süreç):**
    - Eski kod (`git show 3183b67:src/benthic/ipp/{ibv,strategies,loop}.py`): `rows=4`, `final_nll=0.743365`, `waypoints=54`, `elapsed=53.3s`.
    - Güncel kod (`benthic-ipp-m5c` çalışma kopyası + `M5cMetricsHook`): `rows=4`, `final_nll=0.743365`, `waypoints=54`, `elapsed=54.6s`.
    - **Sonuç:** 30 ortak `curve.csv` sütununun **tamamı** (`dist_m` .. `edl_bald_obs`), `waypoints`, `observed_mask` ve `observed_labels` **bit düzeyinde %100 eşit (`np.array_equal == True`)**; yeni kod yalnızca 2 ek sütun (`ibv_realised`, `mcp`) ekliyor.
- **Önerilen düzeltme (M5c koşusu bitince `tests/test_m5c_data.py`'ye eklenebilir):**
  ```python
  # tests/test_m5c_data.py içine @pytest.mark.data olarak T5c.9:
  # İki gerçek pencerede (ör. hmb_p00, hmb_p01, B=1500 m, seed=0) 3183b67 referansı veya
  # kayıtlı M5c ibv_greedy curve.csv'si ile 30 ortak sütun + trajectory bit-düzeyinde karşılaştırılır.
  ```

---

## Madde 4 — T5c.10 Zayıf

- **Sınıf:** **KÜÇÜK**
- **Kanıt:**
  - `tests/test_m5c_unit.py:552-583`: `generate_candidates` satır 554'te import edilip satır 583'te `del generate_candidates` ile hiç çağrılmadan siliniyor; test yalnızca `assert BVGreedyStrategy.next_waypoint is EntropyGreedyStrategy.next_waypoint` kontrolü yapıyor. `bv_greedy` ve `entropy_greedy`'nin aynı durumda aynı aday listesini alıp gerçekten farklı hedef seçebildiğini hiç sınamıyor.
  - **Bağımsız davranışsal doğrulama (ayrı scratch kopyasında):**
    - 3-sınıflı profil çifti: $a = (0.5, 0.5, 0.0) \Rightarrow H = 0.6931,\; \mathrm{BV} = 0.5000$ ve $b = (0.70, 0.15, 0.15) \Rightarrow H = 0.8188 > 0.6931,\; \mathrm{BV} = 0.4650 < 0.5000$.
    - Aynı `VehicleState` (`(30.0, 60.0)`) üzerinde: `generate_candidates(state, world, bv.step_m, bv.n_candidates) == generate_candidates(state, world, ent.step_m, ent.n_candidates)` → **`True` (`n=8`)**; buna karşın `wp_bv = (40.61, 49.39)` (y < 60, yüksek BV) ve `wp_ent = (19.39, 70.61)` (y > 60, yüksek H) → **seçimler farklı (`wp_bv != wp_ent`)**.
- **Önerilen düzeltme:**
  ```python
  # tests/test_m5c_unit.py::test_t5c_10_bv_greedy_field_and_candidates sonuna:
  probs = np.full((24, 24, 3), 1.0 / 3.0, dtype=np.float64)
  probs[:12, :12] = [0.5, 0.5, 0.0]     # yüksek BV (0.500), düşük H (0.693)
  probs[12:, :12] = [0.70, 0.15, 0.15]  # düşük BV (0.465), yüksek H (0.819)
  b_diff = build_belief_from_probs(probs, valid_mask)
  ent = make_strategy("entropy_greedy", step_m=15.0, n_candidates=8, obs_radius_m=5.0,
                      lane_spacing_m=40.0, replan_m=60.0, goal_block_m=40.0, goal_len_m=80.0, seed=0)
  bv2 = make_strategy("bv_greedy", step_m=15.0, n_candidates=8, obs_radius_m=5.0,
                      lane_spacing_m=40.0, replan_m=60.0, goal_block_m=40.0, goal_len_m=80.0, seed=0)
  st = make_initial_state((30.0, 60.0), budget_m=200.0, world=w24)
  assert generate_candidates(st, w24, bv2.step_m, bv2.n_candidates) == generate_candidates(
      st, w24, ent.step_m, ent.n_candidates
  )
  assert bv2.next_waypoint(st, w24, b_diff) != ent.next_waypoint(st, w24, b_diff)
  ```

---

## Madde 5 — Koşu Betiği, `runner.py`, `M5cMetricsHook` ve `bv_greedy`

- **Sınıf:** **SORUN YOK** *(çalışan koşuyu etkilemeyen 3 küçük gözlem notuyla)*
- **Kanıt:**
  1. **$\tau^2$ seçimi (`scripts/m5c_run.py:93-97`):** `ibv_greedy` pilot koşularında (`2 pilot pencere × 3 tohum = 6` koşu / $\tau^2$) ortalama `final_nll` en düşük olanı seçer, `1e-12` eşitlik toleransında `1.0`'i tercih eder; devam ettirme (`skipped=True`) durumunda da `execute_m5c_job` `final_nll`'i `curve.csv`'den okuduğu için (`runner.py:102`) doğrudur. §5 ile birebir uyumlu.
  2. **Süre kuralları (`scripts/m5c_run.py:100-136`):**
     - `_elapsed("ibv_greedy", "pilot")` yalnızca `strategy == "ibv_greedy"` olan 18 pilot `config.yaml`'ını okur; `_elapsed("ibv_v2", "pilot/v2")` 6 `ibv_v2` pilotunu okur (devam ettirmede de doğru).
     - `est_v1_h = e_v1 * 60 / n_workers / 3600 > 6.0` → `n_ref = 512` ve `summary["sapma"]` kaydı (§5'e uygun).
     - `est_v2_h = e_v2 * 60 / n_workers / 3600 > 8.0` → `STOP` (AG-12'ye uygun).
     - *Küçük gözlem:* `est_v1_h > 6.0` ile `n_ref = 512` yapılırsa `est_v2_h` `n_ref = 512` için yeniden ölçeklenmeden `> 8.0` kontrolüne girer (muhafazakâr — fazladan durabilir ama 8 saati aşmaz); ayrıca `stop` yalnızca `ibv_v2` süresine bakar, 3 stratejinin toplamı (`est_total_h`) yalnız bilgi olarak loglanır.
  3. **`M5cMetricsHook` (`src/benthic/experiments/m5c/runner.py:37-67, 165-169`):**
     - `mask = world.valid & (world.labels != IGNORE_LABEL)` (`:55`) — `loop.py:322` `_evaluate_beliefs` maskesiyle birebir aynı.
     - `ibv_realised = np.mean(1.0 - np.sum(probs * probs, axis=1))` (`:62`) — $\sum_k p_{jk} = 1$ olduğundan $\frac{1}{N_{\text{valid}}}\sum_j \sum_k p_{jk}(1-p_{jk})$ (§11.3) ile özdeş.
     - `mcp = np.mean(1.0 - probs[np.arange(y.size), y])` (`:63`) — §11.3 ile özdeş.
     - `loop.py:689-695` her `_do_refit()` çağrısında `belief_hook`'u tam bir kez çağırıp hemen ardından bir `records` satırı ekler (`output_dir=None` olduğu için iç skip yok); `runner.py:166-167` de `len(hook.mcp) != len(curve)` kontrolü yapar. Satır hizalaması **%100 doğrudur**.
  4. **Tam koşu ızgarası ve yol düzeni (`scripts/m5c_run.py:140-146`, `runner.py:224-277`):**
     - `windows.csv` doğrulandı: `eval = 20` (10 HMB + 10 Bodega), `pilot = 2`.
     - `3 strateji (ibv_greedy, ibv_v2, bv_greedy) × 20 pencere × 3 tohum = 180` koşu, `B = 8000`.
     - Yol düzeni (`runner.py:260`): `results/m5c/runs/gp/<blok>/<pencere>/<strateji>/b8000/s<tohum>/` — birebir doğru.
  5. **`bv_greedy` ve geçersiz hücreler (`src/benthic/ipp/strategies.py:586-594`):**
     - `BVGreedyStrategy._select_field(belief)` geçersiz hücrelerde `probs = (1/3, 1/3, 1/3)` nedeniyle **`0.6667`** (maksimum BV) döndürür (oysa `belief.entropy`, `belief.mutual_info` ve `ibv` haritaları geçersiz hücrelerde `0.0`'dır).
     - **Planlamaya etkisi SIFIR:** `BVGreedyStrategy` `_UtilityGreedyBase.next_waypoint` → `segment_utility` (`strategies.py:212`) → `observed_cells_along_segment` (`vehicle.py:133-136`) hattını kullanır ve `observed_cells_along_segment` yalnızca `world.valid == True` olan hücrelerin indislerini döndürür. Bağımsız testimizde tamamen geçersiz bölgedeki bir segment için `segment_utility = 0.000000` doğrulandı.
  6. *Kapsam dışı yan gözlem (`git diff --stat`):* `ruff format` tüm `src/` üzerinde çalıştırıldığı için AG-12 izin listesi dışındaki 17 dosyada (ör. `src/benthic/models/gp.py`, `src/benthic/data/*.py`, `src/benthic/experiments/m5/runner.py`) salt satır-sarımı biçim değişiklikleri oluşmuş (işlevsel değişiklik yok). Commit atılmadan önce bu 17 dosyadaki biçimlendirme farklarının geri alınması (`git checkout -- ...`, yalnızca koşu bittikten sonra) önerilir.
- **Önerilen düzeltme (yalnızca temizlik/tutarlılık, acil değil):**
  ```python
  # src/benthic/ipp/strategies.py:591-594 — görselleştirme/harici kullanım için geçersiz hücre tutarlılığı
  # (segment_utility zaten world.valid ile filtrelediği için bv_greedy yörüngesini değiştirmez):
  def _select_field(self, belief: Belief) -> np.ndarray:
      probs = np.asarray(belief.probs, dtype=np.float64)
      bv = np.sum(probs * (1.0 - probs), axis=-1)
      return np.where(belief.entropy > 0.0, bv, 0.0)  # veya world.valid maskesiyle sıfırlama
  ```
  *(Not: `belief.entropy == 0.0` kesin deterministik geçerli hücrede de `bv == 0.0` olduğundan bu maske geçerli hücrelerde birebir özdeştir, geçersiz hücrelerde `0.0` verir.)*

---

## Yeniden Koşulması Gereken Koşular

Yok (`0 HATA`).

---

## Karar

Koşu olduğu gibi devam edebilir.
