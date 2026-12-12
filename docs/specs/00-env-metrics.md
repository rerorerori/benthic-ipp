# M0 — Ortam, iskelet ve kalibrasyon metrikleri

## 1. Ortam
- `pyproject.toml` (uv). `requires-python = ">=3.11,<3.12"`.
- PyTorch CUDA 12.8 tekerleği: `[tool.uv.sources]` + `[[tool.uv.index]] name="pytorch-cu128" url="https://download.pytorch.org/whl/cu128" explicit=true`.
- Bağımlılıklar: numpy, scipy, pandas, rasterio, pyproj, shapely, scikit-learn, torch, gpytorch, matplotlib, pyyaml, tqdm. Geliştirme: pytest, ruff.
- `.gitignore`: `.venv/ data/ results/ !results/figures/ __pycache__/ *.ckpt`.
- `scripts/check_env.py`: Python, torch sürümü, `torch.cuda.is_available()`, GPU adı, gpytorch ve rasterio sürümlerini yazar.

## 2. Ortak altyapı (`src/benthic/common/`)
- `config.py`: `load_config(path) -> dict` (YAML). `--set a.b=3` biçiminde komut satırı geçersiz kılma.
- `seed.py`: `make_rng(seed) -> np.random.Generator`, `seed_everything(seed)` (numpy, torch, python random).
- `io.py`: `results_dir(exp_name, seed) -> Path` (results/<exp>/<seed>/), config'in kopyasını oraya yazar.

## 3. Metrikler (`src/benthic/models/metrics.py`)
Girdi: `probs (N, K)` (satır toplamı 1), `y (N,)` tamsayı etiket. Hepsi saf numpy.

| Fonksiyon | Tanım |
|---|---|
| `accuracy(probs, y)` | argmax doğruluğu |
| `macro_f1(probs, y, K)` | sınıf başına F1'in ortalaması; örneği olmayan sınıf dışlanır |
| `nll(probs, y, eps=1e-12)` | `-mean(log(clip(p_y, eps, 1)))` |
| `brier(probs, y)` | `mean(sum_k (p_k - 1[y=k])^2)` |
| `ece(probs, y, n_bins=15)` | eşit genişlikli güven kutuları, `sum_b (n_b/N) |acc_b - conf_b|` (Guo et al. 2017) |
| `reliability_curve(probs, y, n_bins=15)` | kutu başına (conf, acc, count) |
| `predictive_entropy(probs)` | `-sum p log p` (doğal log) |
| `mutual_information(probs_samples)` | `probs_samples (S, N, K)`: `H[mean_s p] - mean_s H[p_s]` (BALD; epistemik) |

`src/benthic/viz/reliability.py`: güvenilirlik diyagramı (kutu doğruluğu çubukları + köşegen + ECE başlıkta).

## 4. Kabul testleri (`tests/test_metrics.py`, CPU, < 10 s)
- T0.1 Mükemmel tahmin (one-hot doğru): acc=1, NLL≈0 (<1e-9), Brier=0, ECE=0.
- T0.2 Düzgün dağılım K sınıf: NLL = log K (rtol 1e-12), entropi = log K.
- T0.3 ECE elle hesap: 4 örnekli, 2 kutulu küçük örnekte elle hesaplanan değere eşit (tol 1e-12).
- T0.4 Kalibre sentetik veri: `p ~ U(0,1)`, `y ~ Bernoulli(p)` (ikili, N=200 000, tohum sabit) → ECE < 0.01.
  Aşırı güvenli sürüm `p' = sigmoid(3·logit(p))` → ECE > 0.05.
- T0.5 MI: tüm örnekler aynı → MI = 0 (<1e-12); iki örnek [1,0] ve [0,1] → MI = log 2.
- T0.6 Tohum: `make_rng(7)` iki kez → aynı dizi.
- T0.7 `macro_f1` sklearn'ün `f1_score(average="macro")` sonucuna eşit (rastgele 1000 örnek, K=5).
