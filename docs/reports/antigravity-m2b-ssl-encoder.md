# M2b Raporu — Öz-Denetimli Kodlayıcı ve Öznitelik Değerlendirmesi (`antigravity/m2b-ssl-encoder`)

## Emre İçin 5 Satırlık Özet (Holm Sonrası)

1. **Bölge içi (HMB test):** Hem `LogisticBaseline` (`n ∈ {50, 200, 1000}`) hem `DeepEnsemble` (`n ∈ {50, 200, 1000, tümü}`) için el yapımı öznitelikler (`H` ve `Hb`), SSL temsillerinden (`Z` ve `Zd`) hem birincil metrik **NLL** hem ikincil metrik **ACC** bakımından anlamlı biçimde daha iyidir (`p_holm ≤ 0.0313`).
2. **Bölge dışı (Bodega Head) — Lojistik:** `Z vs H` karşılaştırmasında `n = 50` ve `n = 200` için NLL ve ACC'de **fark gösterilemedi** (`p_holm ≥ 0.1465`); `n = 1000`'de `H` NLL'de anlamlı biçimde daha iyidir (`p_holm = 0.0293`), ACC'de **fark gösterilemedi** (`p_holm = 0.1465`). `Zd vs Hb` karşılaştırmasında `Hb` tüm `n`'lerde hem NLL hem ACC'de anlamlı biçimde daha iyidir (`p_holm = 0.0234`).
3. **Bölge dışı (Bodega Head) — DeepEnsemble:** `n = 50`'de hem `Z vs H` hem `Zd vs Hb` için **fark gösterilemedi** (`p_holm ≥ 0.75`); `n = 200` ve `n = 1000`'de `H` ve `Hb` anlamlı biçimde daha iyidir (`p_holm = 0.0313`). Buna karşın **`n = tümü` (`8,824`)** rejiminde hem **`Z`, `H`'den** (`ΔNLL = −0.1149`, `ΔACC = +0.0316`, `p_holm = 0.0313`) hem **`Zd`, `Hb`'den** (`ΔNLL = −0.8693`, `ΔACC = +0.3045`, `p_holm = 0.0313`) anlamlı biçimde daha iyidir.
4. **Mekanizma:** `n = tümü`'de doğrusal olmayan `DeepEnsemble` mutlak derinlik (`depth`) bandına HMB'de aşırı uyum sağlamaktadır (`Hb` Bodega NLL `1.3492`, `Zd+d` NLL `2.0478`); yalnızca yerel kabartma kullanan `Zd` bu derinlik kaymasından etkilenmeyerek Bodega'da `0.4798` NLL ve `0.8025` ACC korumuştur.
5. **Sınırlılıklar:** `Z`/`Zd` `160 m` (32×32 px) bağlam görürken `H`/`Hb` en çok `45 m` yarıçaplı pencere görür; ayrıca SeafloorCharacter etiketleri akustik girdilerden türetilmiştir (bağımsız video kontrolünde HMB'de `Z`/`Zd` `n = 1000, tümü`'de `H`/`Hb`'ye yaklaşır veya geçer, Bodega'da ise `H`/`Hb` kaya doğruluğunda öndedir).

---

## 1. Özet

M2b kapsamında `src/benthic/features/ssl/` alt paketi, `configs/ssl.yaml`, `configs/eval_features.yaml`, ince CLI betikleri (`scripts/train_ssl.py`, `scripts/extract_ssl.py`, `scripts/eval_features.py`) ve birim/veri testleri (`T2b.1–T2b.10` + istatistik/video testleri) geliştirildi. İki CAE varyantı (`depth_bs` ve `depth`) RTX 5060 GPU üzerinde yalnızca HMB `train`/`val` karo izlerinden eğitildi, HMB ve Bodega Head blokları için 32 bantlı `ssl_<varyant>.tif` rasterleri çıkarıldı. M2a yeniden üretim kontrolü 4 ondalıkta birebir doğrulandıktan sonra, 7 öznitelik seti × 2 sınıflandırıcı × 4 etiket sayısı × 10 tohum değerlendirmesi **hiçbir kapsam kesintisi yapılmadan** tamamlandı; Wilcoxon + Holm-Bonferroni istatistikleri, video kontrolü ve 3 şekil üretildi.

---

## 2. Değiştirilen / Eklenen Dosyalar

Git-izlenen yeni dosyalar (commit sonrası `git diff --stat main...HEAD` ile doğrulanır):
- `configs/ssl.yaml`, `configs/eval_features.yaml`
- `src/benthic/features/ssl/__init__.py`
- `src/benthic/features/ssl/patches.py`
- `src/benthic/features/ssl/augment.py`
- `src/benthic/features/ssl/model.py`
- `src/benthic/features/ssl/train.py`
- `src/benthic/features/ssl/extract.py`
- `src/benthic/features/ssl/evaluate.py`
- `src/benthic/features/ssl/plots.py`
- `scripts/train_ssl.py`, `scripts/extract_ssl.py`, `scripts/eval_features.py`
- `tests/test_ssl_encoder.py`, `tests/test_ssl_eval.py`, `tests/test_ssl_data.py`
- `results/figures/m2b_latent_pca.png` (320.1 KB), `results/figures/m2b_label_curve_nll.png` (386.1 KB), `results/figures/m2b_recon_examples.png` (87.7 KB)
- `docs/reports/antigravity-m2b-ssl-encoder.md`

Dokunulmayan dosyalar: `src/benthic/models/*`, `src/benthic/ipp/*`, `src/benthic/data/*`, mevcut `src/benthic/features/*.py`, `configs/features.yaml`, `configs/models.yaml`, `docs/specs/*`, `tests/conftest.py`, `pyproject.toml`, `uv.lock`.

---

## 3. Test Tablosu (`T2b.1–T2b.10`)

| ID | Durum | Ölçülen | Beklenen | Tolerans |
|---|---|---|---|---|
| `T2b.1` | PASS | `L = 3.000000000000` (maskeli), geçersiz piksel değişiminde değişmedi, tam maskede düz MSE'ye eşit | Analitik `18/6 = 3.0` (float64) | `atol = 1e-12` |
| `T2b.2` | PASS | 8/8 D4 dönüşümünde tüm `(i, j) -> (i', j')` eşleşti, maske birlikte taşındı, 8 farklı çıktı, ters dönüşüm birebir | Analitik D4 koordinat eşlemesi | Birebir (tam eşitlik) |
| `T2b.3` | PASS | 102 geçersiz → tutuldu, 103 → atıldı; `c=13`/`w-13`/`r=13`/`h-13` tutuldu, `c=12`/`w-12`/`r=12`/`h-12` atıldı; geçersiz merkez atıldı; kabartma ortalaması `0.0` | `≤ 102` tut, `≥ 103` at; geçerli piksel kabartma ort. `= 0` | `atol = 1e-6` |
| `T2b.4` | PASS | `train` ve `val` aday parça pikselleri ilgili karo izleri içinde, pikselce ayrık, `test` bloğunda `0` piksel | Test bloğunda `0` piksel, `train ∩ val = ∅` | Kesin (0 piksel) |
| `T2b.5` | PASS | CPU'da aynı tohum (`42`) → tüm ağırlık tensörleri `torch.equal`; farklı tohum (`99`) → farklı | Birebir eşit / farklı | Birebir (`0.0`) |
| `T2b.6` | PASS | 64 sabit sentetik parçada `80` adım sonrası kayıp ≤ `0.5 × başlangıç kaybı` | `final_loss ≤ 0.5 * init_loss` | `0.5` oran eşiği |
| `T2b.7` | PASS | Partili (`batch_size=7`) vs partisiz (`batch_size=35`) gizil vektörler eşleşti | Eşit gizil vektörler | `atol = 1e-5` |
| `T2b.8` | PASS | Sentetik `ssl_depth_bs.tif` şekil/CRS/transform `features.tif` ile aynı, 8 bant (`z00..z07`), atılan hücreler `NaN` | Şekil/CRS/transform özdeş, maskeye uygun `NaN`/sonlu | Kesin |
| `T2b.9` | PASS | Epoch `2`'de kesilip `4`'e devam edilen ağırlıklar kesintisiz `4` epoch ile eşleşti (CPU) | Aynı ağırlıklar | `atol = 1e-6` |
| `T2b.10` | PASS | 2 blok × 2 varyant `ssl_<varyant>.tif` + meta tutarlı; HMB test karo merkezlerinde sonlu oran `100.00%` (`3065/3065`); HMB train/val aday piksellerinden test bloklarına düşen `0` | `features.tif` ile aynı ızgara, sıfır test sızıntısı | Kesin |
| Ek (`test_ssl_eval.py`) | PASS | 4/4 test: analitik Holm-Bonferroni, NaN/1.0 sınırı, analitik video metrikleri, tüm-sıfır farkta Wilcoxon `NaN` | Analitik beklenen değerler | `atol = 1e-12` |

---

## 4. Eğitim ve Çıkarım Özeti

- **Donanım & HoloOcean kontrolü:** Eğitim öncesi `nvidia-smi` ile doğrulandı: `NVIDIA GeForce RTX 5060 Laptop GPU` (8151 MiB, başlangıç kullanımı 5 MiB, %0 GPU kullanımı; HoloOcean çalışmıyor).
- **Determinizm notu:** CPU'da aynı tohum ve devamlılık birebir/tol `1e-6` içindedir (`T2b.5`, `T2b.9`). Gerçek eğitim GPU (`cuda`) üzerinde yapıldığı için cuDNN çekirdekleri küçük kayan nokta farkları üretebilir.
- **Mimari:** `ConvolutionalAutoencoder`, `conv_channels = [32, 64, 128]` (3 adım-2 evrişim bloğu, 32→16→8→4, ReLU), doğrusal `latent_dim = 32`, ayna çözücü.
- **`max_epochs = 60` seçimi:** `patches_per_epoch = 65,536`, `batch_size = 256` ile epoch başına ~2.6–3.6 sn sürdü; 60 epoch ≈ 3.93M parça görünümü ve varyant başına 2.7–3.9 dk ile ≤ 1 saat GPU hedefinin çok altında kalarak doğrulama kaybında plato bölgesine ulaştı.
- **D4 artırma sınırlılığı:** 90° döndürme ve yansıma deniz tabanı dokusunun izotropik olduğu varsayımına dayanır; kum dalgaları gibi yönlü yapılar ve M2a'daki `aspect_*` bilgisi bu varsayımla çelişebilir. Artırma gizil uzayı tam dönme-değişmez yapmaz, yalnızca eğitim dağılımını genişletir.

### 4.1 Eğitim Sonuçları (`results/m2b/ssl_<varyant>/meta.json`)

| Varyant | Cihaz | Parametre | `relief_scale_m` | Aday (train / val) | `n_val_patches` | Epoch | En İyi Val Kaybı @ Epoch | Süre (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `depth_bs` | `cuda` | 463,202 | `0.794628` | 2,047,854 / 652,499 | 8,192 | 60 | `0.138973` @ 54 | 234.7 |
| `depth` | `cuda` | 462,177 | `0.794628` | 2,047,854 / 652,499 | 8,192 | 60 | `0.185920` @ 60 | 162.8 |

### 4.2 Çıkarım Sonuçları (`data/processed/<blok>/ssl_<varyant>_meta.json`)

| Blok | Varyant | Geçerli Hücre / Toplam Hücre | Süre (s) | Cihaz |
|---|---|---:|---:|---|
| `offshore_half_moon_bay` | `depth_bs` | 4,919,639 / 11,362,920 | 133.24 | `cuda` |
| `offshore_bodega_head` | `depth_bs` | 5,407,135 / 12,538,681 | 139.21 | `cuda` |
| `offshore_half_moon_bay` | `depth` | 4,919,639 / 11,362,920 | 93.44 | `cuda` |
| `offshore_bodega_head` | `depth` | 5,407,135 / 12,538,681 | 104.87 | `cuda` |

---

## 5. Yeniden Üretim Kontrolü (§M2b.7.6) ve Ortak Hücre Kümesi

### 5.1 Ortak Hücre Kümesinden Düşen Karolar
| Küme | Toplam Karo | `features.tif` Sonlu | `ssl_*.tif` Sonlu | Ortak Küme (Tutulan) | Dışlanan |
|---|---:|---:|---:|---:|---:|
| HMB `train` | 8,834 | 8,824 | 8,834 | **8,824** | 10 (tümü M2a `features.tif` kaynaklı) |
| HMB `val` | 3,009 | 3,009 | 3,009 | **3,009** | 0 |
| HMB `test` | 3,065 | 3,061 | 3,065 | **3,061** | 4 (tümü M2a `features.tif` kaynaklı) |
| Bodega `test` | 21,052 | 21,052 | 21,052 | **21,052** | 0 |

SSL rasterleri hiçbir karoyu dışlamamıştır; dışlanan 10 HMB `train` ve 4 HMB `test` karosu M2a `features.tif` kenar `NaN` piksellerinden gelmektedir (M2a doğrusal sondasıyla özdeş küme).

### 5.2 M2a Yeniden Üretim Kontrolü (Eski `C` Izgarası `{0.001..100}`, `seed = 42`, Tüm HMB `val`)

| Set | Bölge | Seçilen `C` (Ref) | `n` (Ref) | ACC (Ref) | Makro F1 (Ref) | NLL (Ref) | Brier | ECE (Ref) | Eşleşme |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `H` | HMB `test` | `100.0` (`100.0`) | 3,061 (3,061) | `0.8406` (`0.8406`) | `0.7662` (`0.7662`) | `0.3408` (`0.3408`) | `0.2056` | `0.0362` (`0.0362`) | **PASS** |
| `H` | Bodega `test` | `100.0` (`100.0`) | 21,052 (21,052) | `0.7804` (`0.7804`) | `0.6864` (`0.6864`) | `0.5406` (`0.5406`) | `0.3057` | `0.0438` (`0.0438`) | **PASS** |
| `Hb` | HMB `test` | `1.0` (`1.0`) | 3,061 (3,061) | `0.8314` (`0.8314`) | `0.7288` (`0.7288`) | `0.4401` (`0.4401`) | `0.2544` | `0.0220` (`0.0220`) | **PASS** |
| `Hb` | Bodega `test` | `1.0` (`1.0`) | 21,052 (21,052) | `0.8124` (`0.8124`) | `0.7098` (`0.7098`) | `0.5229` (`0.5229`) | `0.2869` | `0.0686` (`0.0686`) | **PASS** |

---

## 6. Ana Değerlendirme Tablosu (10 Tohum, Ortalama ± Std)

- **Eksik sınıflı alt örnek sayısı:** Tüm `n ∈ {50, 200, 1000, all}` ve 10 tohumda **`0`**.
- **`DeepEnsemble` `weight_decay` ızgarası gerekçesi:** `DeepEnsemble` MAP Gaussian öncülü `(weight_decay / N) * Σ ||W||²` kullanır (`configs/models.yaml` varsayılanı `0.5`). Logaritmik ölçekte varsayılanı ortalayan 3 değerli ızgara **`[0.05, 0.5, 5.0]`** (zayıf, varsayılan, güçlü düzenlileştirme) seçildi; her `(set, n)` için tohum 0'ın `min(n, |val|)` HMB `val` alt kümesinde NLL ile seçildi (`HMB test` ve `Bodega` hiçbir seçimde kullanılmadı).
- **Yuvarlama notu:** Tablo değerleri `results/m2b/eval/metrics.csv`'den 4 ondalığa yuvarlanmıştır; `logistic` `n = all` deterministik olduğundan tek değerle verilmiştir.

### 6.1 LogisticBaseline — HMB Test (Bölge İçi, `n_test = 3,061`)

| `n` | Set | ACC | Makro F1 | NLL | Brier | ECE |
|---|---|---:|---:|---:|---:|---:|
| `50` | `H` | `0.7834±0.0182` | `0.6693±0.0266` | `0.5386±0.0716` | `0.2990±0.0339` | `0.0730±0.0294` |
| `50` | `Hb` | `0.7600±0.0448` | `0.5981±0.0472` | `0.5987±0.0712` | `0.3480±0.0501` | `0.0579±0.0194` |
| `50` | `Z` | `0.7202±0.0258` | `0.4864±0.0802` | `0.7043±0.0671` | `0.3923±0.0519` | `0.1199±0.0472` |
| `50` | `Zd` | `0.6346±0.1592` | `0.2735±0.0645` | `0.9042±0.0450` | `0.5250±0.0366` | `0.1923±0.0443` |
| `50` | `H+Z` | `0.7684±0.0170` | `0.6324±0.0304` | `0.5484±0.0531` | `0.3100±0.0310` | `0.0590±0.0128` |
| `50` | `Z+d` | `0.7300±0.0231` | `0.5128±0.0865` | `0.6616±0.0810` | `0.3713±0.0560` | `0.0932±0.0631` |
| `50` | `Zd+d` | `0.6381±0.1608` | `0.2918±0.0805` | `0.8834±0.0526` | `0.5096±0.0429` | `0.1562±0.0510` |
| `200` | `H` | `0.8130±0.0129` | `0.7267±0.0245` | `0.4116±0.0203` | `0.2454±0.0143` | `0.0483±0.0092` |
| `200` | `Hb` | `0.8012±0.0151` | `0.6639±0.0452` | `0.5005±0.0285` | `0.2894±0.0173` | `0.0460±0.0147` |
| `200` | `Z` | `0.7588±0.0118` | `0.6038±0.0351` | `0.6473±0.0274` | `0.3541±0.0198` | `0.1113±0.0400` |
| `200` | `Zd` | `0.6944±0.0073` | `0.3387±0.0362` | `0.8655±0.0241` | `0.4946±0.0193` | `0.1985±0.0278` |
| `200` | `H+Z` | `0.7857±0.0086` | `0.6753±0.0235` | `0.4910±0.0245` | `0.2811±0.0096` | `0.0529±0.0113` |
| `200` | `Z+d` | `0.7633±0.0064` | `0.6320±0.0152` | `0.5870±0.0261` | `0.3258±0.0106` | `0.0638±0.0329` |
| `200` | `Zd+d` | `0.6992±0.0094` | `0.3763±0.0163` | `0.8208±0.0188` | `0.4673±0.0138` | `0.1253±0.0392` |
| `1000` | `H` | `0.8350±0.0084` | `0.7545±0.0170` | `0.3550±0.0087` | `0.2147±0.0063` | `0.0397±0.0055` |
| `1000` | `Hb` | `0.8244±0.0058` | `0.7106±0.0168` | `0.4498±0.0067` | `0.2596±0.0042` | `0.0308±0.0102` |
| `1000` | `Z` | `0.7835±0.0072` | `0.6608±0.0152` | `0.5907±0.0129` | `0.3197±0.0086` | `0.0866±0.0196` |
| `1000` | `Zd` | `0.7068±0.0047` | `0.3918±0.0151` | `0.8343±0.0105` | `0.4705±0.0078` | `0.1674±0.0135` |
| `1000` | `H+Z` | `0.8234±0.0123` | `0.7342±0.0192` | `0.3912±0.0184` | `0.2325±0.0115` | `0.0458±0.0056` |
| `1000` | `Z+d` | `0.7770±0.0034` | `0.6666±0.0060` | `0.5245±0.0084` | `0.2962±0.0040` | `0.0485±0.0055` |
| `1000` | `Zd+d` | `0.6871±0.0133` | `0.3946±0.0098` | `0.7731±0.0052` | `0.4441±0.0032` | `0.0735±0.0121` |
| `all` | `H` | `0.8406` | `0.7662` | `0.3408` | `0.2056` | `0.0362` |
| `all` | `Hb` | `0.8314` | `0.7288` | `0.4401` | `0.2544` | `0.0220` |
| `all` | `Z` | `0.7922` | `0.6777` | `0.5695` | `0.3075` | `0.0763` |
| `all` | `Zd` | `0.7076` | `0.3898` | `0.8286` | `0.4691` | `0.1678` |
| `all` | `H+Z` | `0.8468` | `0.7754` | `0.3378` | `0.2039` | `0.0333` |
| `all` | `Z+d` | `0.7808` | `0.6731` | `0.5049` | `0.2887` | `0.0487` |
| `all` | `Zd+d` | `0.6746` | `0.4013` | `0.7560` | `0.4406` | `0.0677` |

### 6.2 LogisticBaseline — Bodega Head (Bölge Dışı, `n_test = 21,052`)

| `n` | Set | ACC | Makro F1 | NLL | Brier | ECE |
|---|---|---:|---:|---:|---:|---:|
| `50` | `H` | `0.7308±0.0737` | `0.5863±0.0466` | `0.7748±0.2123` | `0.3906±0.0934` | `0.0944±0.0678` |
| `50` | `Hb` | `0.7897±0.0433` | `0.6219±0.0495` | `0.5804±0.0756` | `0.3209±0.0576` | `0.0788±0.0377` |
| `50` | `Z` | `0.7338±0.0710` | `0.4809±0.1005` | `0.6484±0.1016` | `0.3612±0.0721` | `0.1049±0.0726` |
| `50` | `Zd` | `0.6483±0.1768` | `0.2840±0.0844` | `0.8921±0.0567` | `0.5174±0.0450` | `0.2295±0.0548` |
| `50` | `H+Z` | `0.7435±0.0795` | `0.5898±0.0570` | `0.6119±0.1298` | `0.3509±0.0920` | `0.0532±0.0355` |
| `50` | `Z+d` | `0.7334±0.0593` | `0.4953±0.0962` | `0.6404±0.0898` | `0.3608±0.0638` | `0.0750±0.0611` |
| `50` | `Zd+d` | `0.6496±0.1778` | `0.3004±0.0971` | `0.8669±0.0615` | `0.4977±0.0498` | `0.1813±0.0578` |
| `200` | `H` | `0.7528±0.0329` | `0.6296±0.0351` | `0.6411±0.1089` | `0.3488±0.0479` | `0.0731±0.0409` |
| `200` | `Hb` | `0.8204±0.0267` | `0.6841±0.0326` | `0.5181±0.0528` | `0.2822±0.0344` | `0.0740±0.0402` |
| `200` | `Z` | `0.7788±0.0254` | `0.5983±0.0135` | `0.5988±0.0378` | `0.3368±0.0289` | `0.1076±0.0461` |
| `200` | `Zd` | `0.7270±0.0183` | `0.4002±0.0736` | `0.8657±0.0276` | `0.4951±0.0222` | `0.2534±0.0273` |
| `200` | `H+Z` | `0.7470±0.0298` | `0.6240±0.0211` | `0.5981±0.0427` | `0.3481±0.0285` | `0.0568±0.0202` |
| `200` | `Z+d` | `0.7361±0.0513` | `0.5852±0.0275` | `0.6405±0.0588` | `0.3679±0.0439` | `0.0727±0.0283` |
| `200` | `Zd+d` | `0.7192±0.0166` | `0.4153±0.0542` | `0.8005±0.0266` | `0.4547±0.0186` | `0.1516±0.0486` |
| `1000` | `H` | `0.7780±0.0215` | `0.6777±0.0211` | `0.5449±0.0424` | `0.3088±0.0245` | `0.0446±0.0191` |
| `1000` | `Hb` | `0.8308±0.0189` | `0.7190±0.0174` | `0.5000±0.0298` | `0.2709±0.0184` | `0.0821±0.0210` |
| `1000` | `Z` | `0.7548±0.0276` | `0.6108±0.0097` | `0.5928±0.0400` | `0.3462±0.0291` | `0.0523±0.0247` |
| `1000` | `Zd` | `0.7328±0.0076` | `0.4665±0.0147` | `0.8599±0.0103` | `0.4883±0.0086` | `0.2359±0.0111` |
| `1000` | `H+Z` | `0.7719±0.0227` | `0.6750±0.0253` | `0.5572±0.0414` | `0.3189±0.0262` | `0.0523±0.0168` |
| `1000` | `Z+d` | `0.7148±0.0328` | `0.5810±0.0188` | `0.6676±0.0493` | `0.3884±0.0327` | `0.0656±0.0221` |
| `1000` | `Zd+d` | `0.7032±0.0131` | `0.4333±0.0243` | `0.7734±0.0086` | `0.4430±0.0066` | `0.0988±0.0104` |
| `all` | `H` | `0.7804` | `0.6864` | `0.5406` | `0.3057` | `0.0438` |
| `all` | `Hb` | `0.8124` | `0.7098` | `0.5229` | `0.2869` | `0.0686` |
| `all` | `Z` | `0.7547` | `0.6144` | `0.5729` | `0.3378` | `0.0271` |
| `all` | `Zd` | `0.7315` | `0.4564` | `0.8557` | `0.4882` | `0.2365` |
| `all` | `H+Z` | `0.7814` | `0.6979` | `0.5246` | `0.3002` | `0.0470` |
| `all` | `Z+d` | `0.7275` | `0.5825` | `0.6756` | `0.3840` | `0.0590` |
| `all` | `Zd+d` | `0.6796` | `0.4278` | `0.7901` | `0.4547` | `0.0871` |

### 6.3 DeepEnsemble — HMB Test (Bölge İçi, `n_test = 3,061`)

| `n` | Set | ACC | Makro F1 | NLL | Brier | ECE |
|---|---|---:|---:|---:|---:|---:|
| `50` | `H` | `0.7589±0.0186` | `0.5503±0.0605` | `0.5582±0.0480` | `0.3134±0.0295` | `0.0898±0.0295` |
| `50` | `Hb` | `0.7713±0.0359` | `0.6544±0.0359` | `0.6903±0.1079` | `0.3587±0.0540` | `0.1067±0.0367` |
| `50` | `Z` | `0.7140±0.0265` | `0.4710±0.0391` | `0.7028±0.0552` | `0.3946±0.0439` | `0.1114±0.0195` |
| `50` | `Zd` | `0.6481±0.1602` | `0.3363±0.0673` | `0.8531±0.0644` | `0.4924±0.0499` | `0.1525±0.0678` |
| `50` | `H+Z` | `0.7608±0.0138` | `0.5652±0.0566` | `0.5490±0.0469` | `0.3125±0.0270` | `0.0737±0.0180` |
| `50` | `Z+d` | `0.7253±0.0190` | `0.4906±0.0386` | `0.6578±0.0538` | `0.3717±0.0396` | `0.0824±0.0239` |
| `50` | `Zd+d` | `0.6497±0.1639` | `0.3507±0.0719` | `0.8353±0.0668` | `0.4823±0.0512` | `0.1298±0.0735` |
| `200` | `H` | `0.8117±0.0113` | `0.7185±0.0304` | `0.4099±0.0154` | `0.2411±0.0116` | `0.0436±0.0098` |
| `200` | `Hb` | `0.7914±0.0127` | `0.6234±0.0467` | `0.5209±0.0202` | `0.2994±0.0136` | `0.0635±0.0233` |
| `200` | `Z` | `0.7761±0.0089` | `0.6501±0.0181` | `0.5612±0.0199` | `0.3087±0.0115` | `0.0488±0.0087` |
| `200` | `Zd` | `0.7417±0.0080` | `0.5281±0.0334` | `0.6582±0.0162` | `0.3624±0.0062` | `0.0892±0.0211` |
| `200` | `H+Z` | `0.8004±0.0109` | `0.7010±0.0227` | `0.4532±0.0192` | `0.2660±0.0119` | `0.0547±0.0098` |
| `200` | `Z+d` | `0.7750±0.0086` | `0.6573±0.0151` | `0.5382±0.0184` | `0.3047±0.0109` | `0.0499±0.0106` |
| `200` | `Zd+d` | `0.7403±0.0072` | `0.5273±0.0303` | `0.6582±0.0180` | `0.3655±0.0074` | `0.0639±0.0259` |
| `1000` | `H` | `0.8727±0.0108` | `0.8140±0.0160` | `0.2850±0.0149` | `0.1719±0.0103` | `0.0237±0.0048` |
| `1000` | `Hb` | `0.8437±0.0040` | `0.7542±0.0112` | `0.3951±0.0056` | `0.2301±0.0038` | `0.0269±0.0091` |
| `1000` | `Z` | `0.7984±0.0075` | `0.6928±0.0175` | `0.5238±0.0248` | `0.2812±0.0086` | `0.0562±0.0078` |
| `1000` | `Zd` | `0.7684±0.0056` | `0.6270±0.0142` | `0.6268±0.0132` | `0.3298±0.0076` | `0.0777±0.0122` |
| `1000` | `H+Z` | `0.8447±0.0123` | `0.7724±0.0212` | `0.3702±0.0375` | `0.2152±0.0180` | `0.0480±0.0108` |
| `1000` | `Z+d` | `0.8072±0.0090` | `0.7059±0.0189` | `0.4932±0.0328` | `0.2685±0.0121` | `0.0565±0.0077` |
| `1000` | `Zd+d` | `0.7770±0.0066` | `0.6479±0.0152` | `0.6239±0.0235` | `0.3220±0.0097` | `0.0797±0.0113` |
| `all` | `H` | `0.9003±0.0019` | `0.8520±0.0030` | `0.2251±0.0025` | `0.1373±0.0015` | `0.0173±0.0026` |
| `all` | `Hb` | `0.8658±0.0011` | `0.8013±0.0025` | `0.3565±0.0025` | `0.2069±0.0009` | `0.0180±0.0021` |
| `all` | `Z` | `0.8176±0.0039` | `0.7272±0.0078` | `0.4076±0.0047` | `0.2380±0.0026` | `0.0310±0.0034` |
| `all` | `Zd` | `0.7882±0.0037` | `0.6739±0.0062` | `0.4873±0.0049` | `0.2806±0.0018` | `0.0523±0.0026` |
| `all` | `H+Z` | `0.8854±0.0026` | `0.8325±0.0030` | `0.2596±0.0046` | `0.1585±0.0026` | `0.0182±0.0030` |
| `all` | `Z+d` | `0.8298±0.0031` | `0.7423±0.0058` | `0.3839±0.0055` | `0.2227±0.0025` | `0.0283±0.0046` |
| `all` | `Zd+d` | `0.7994±0.0037` | `0.6985±0.0060` | `0.4715±0.0054` | `0.2682±0.0021` | `0.0546±0.0033` |

### 6.4 DeepEnsemble — Bodega Head (Bölge Dışı, `n_test = 21,052`)

| `n` | Set | ACC | Makro F1 | NLL | Brier | ECE |
|---|---|---:|---:|---:|---:|---:|
| `50` | `H` | `0.7496±0.0398` | `0.5096±0.0614` | `0.6062±0.0665` | `0.3449±0.0440` | `0.0598±0.0311` |
| `50` | `Hb` | `0.7055±0.1660` | `0.6066±0.0880` | `0.9399±0.4379` | `0.4673±0.2591` | `0.1712±0.1466` |
| `50` | `Z` | `0.7642±0.0411` | `0.4959±0.0466` | `0.6028±0.0731` | `0.3323±0.0520` | `0.0915±0.0328` |
| `50` | `Zd` | `0.6613±0.1792` | `0.3466±0.0822` | `0.8484±0.0813` | `0.4855±0.0615` | `0.1996±0.0654` |
| `50` | `H+Z` | `0.7772±0.0404` | `0.5580±0.0565` | `0.5356±0.0747` | `0.3017±0.0480` | `0.0560±0.0236` |
| `50` | `Z+d` | `0.7536±0.0359` | `0.4837±0.0463` | `0.6001±0.0651` | `0.3357±0.0430` | `0.0561±0.0388` |
| `50` | `Zd+d` | `0.6684±0.1589` | `0.3620±0.0754` | `0.8290±0.0811` | `0.4735±0.0606` | `0.1400±0.0726` |
| `200` | `H` | `0.7623±0.0218` | `0.6171±0.0330` | `0.5584±0.0469` | `0.3188±0.0254` | `0.0408±0.0177` |
| `200` | `Hb` | `0.8307±0.0210` | `0.6513±0.0579` | `0.4762±0.0308` | `0.2618±0.0200` | `0.0938±0.0394` |
| `200` | `Z` | `0.6697±0.0681` | `0.5711±0.0315` | `0.7671±0.1506` | `0.4481±0.0863` | `0.0749±0.0473` |
| `200` | `Zd` | `0.7272±0.0475` | `0.5550±0.0255` | `0.7277±0.1012` | `0.3963±0.0548` | `0.1070±0.0269` |
| `200` | `H+Z` | `0.7556±0.0356` | `0.6513±0.0342` | `0.5854±0.0812` | `0.3405±0.0495` | `0.0578±0.0300` |
| `200` | `Z+d` | `0.6940±0.0419` | `0.5799±0.0237` | `0.7095±0.0719` | `0.4157±0.0491` | `0.0736±0.0253` |
| `200` | `Zd+d` | `0.7309±0.0416` | `0.5557±0.0209` | `0.7077±0.1042` | `0.3887±0.0580` | `0.0861±0.0381` |
| `1000` | `H` | `0.7345±0.0357` | `0.6782±0.0239` | `0.6064±0.0725` | `0.3701±0.0488` | `0.0785±0.0330` |
| `1000` | `Hb` | `0.8428±0.0107` | `0.7420±0.0139` | `0.4579±0.0267` | `0.2523±0.0181` | `0.0719±0.0188` |
| `1000` | `Z` | `0.6628±0.0448` | `0.5768±0.0253` | `0.8755±0.1143` | `0.4812±0.0602` | `0.1324±0.0350` |
| `1000` | `Zd` | `0.7774±0.0344` | `0.6359±0.0195` | `0.6635±0.0691` | `0.3326±0.0408` | `0.0401±0.0112` |
| `1000` | `H+Z` | `0.7146±0.0437` | `0.6614±0.0264` | `0.7567±0.1428` | `0.4220±0.0717` | `0.1303±0.0454` |
| `1000` | `Z+d` | `0.6329±0.0620` | `0.5715±0.0389` | `0.9632±0.1934` | `0.5313±0.0962` | `0.1636±0.0538` |
| `1000` | `Zd+d` | `0.5386±0.0983` | `0.5211±0.0536` | `1.1756±0.2052` | `0.6502±0.1312` | `0.2476±0.1060` |
| `all` | `H` | `0.7231±0.0189` | `0.6846±0.0123` | `0.6901±0.0490` | `0.4100±0.0296` | `0.1317±0.0183` |
| `all` | `Hb` | `0.4980±0.0048` | `0.5469±0.0033` | `1.3492±0.0642` | `0.8099±0.0186` | `0.3643±0.0073` |
| `all` | `Z` | `0.7547±0.0153` | `0.6430±0.0070` | `0.5752±0.0202` | `0.3375±0.0154` | `0.0240±0.0117` |
| `all` | `Zd` | `0.8025±0.0106` | `0.6596±0.0088` | `0.4798±0.0175` | `0.2728±0.0114` | `0.0251±0.0031` |
| `all` | `H+Z` | `0.7216±0.0189` | `0.6754±0.0108` | `0.7064±0.0525` | `0.4038±0.0300` | `0.1283±0.0140` |
| `all` | `Z+d` | `0.7067±0.0343` | `0.6413±0.0200` | `0.7370±0.0650` | `0.4141±0.0426` | `0.0648±0.0257` |
| `all` | `Zd+d` | `0.4379±0.0158` | `0.4778±0.0100` | `2.0478±0.2305` | `0.9326±0.0340` | `0.4000±0.0240` |

---

## 7. İstatistik Tablosu (`results/m2b/eval/stats.csv` Özeti — NLL ve ACC)

Fark tanımı: `Z_vs_H = Z − H`, `Zd_vs_Hb = Zd − Hb` (`n_pairs = 10` her satırda). NLL'de negatif fark, ACC'de pozitif fark SSL lehinedir.

| Model | Metrik | Karşılaştırma | `n` | Bölge | `mean_diff` | `median_diff` | `p_raw` | `p_holm` | Yorum (§M2b.7.9) |
|---|---|---|---|---|---:|---:|---:|---:|---|
| `logistic` | `nll` | `Z_vs_H` | `50` | `hmb_test` | `+0.1657` | `+0.1693` | `0.0020` | `0.0234` | `H` anlamlı biçimde iyi |
| `logistic` | `nll` | `Z_vs_H` | `200` | `hmb_test` | `+0.2357` | `+0.2250` | `0.0020` | `0.0234` | `H` anlamlı biçimde iyi |
| `logistic` | `nll` | `Z_vs_H` | `1000` | `hmb_test` | `+0.2357` | `+0.2354` | `0.0020` | `0.0234` | `H` anlamlı biçimde iyi |
| `logistic` | `nll` | `Z_vs_H` | `50` | `bodega_test` | `-0.1264` | `-0.0563` | `0.1309` | `0.2617` | Fark gösterilemedi |
| `logistic` | `nll` | `Z_vs_H` | `200` | `bodega_test` | `-0.0423` | `-0.0145` | `0.4922` | `0.4922` | Fark gösterilemedi |
| `logistic` | `nll` | `Z_vs_H` | `1000` | `bodega_test` | `+0.0479` | `+0.0446` | `0.0098` | `0.0293` | `H` anlamlı biçimde iyi |
| `logistic` | `nll` | `Zd_vs_Hb` | `50` | `hmb_test` | `+0.3055` | `+0.3139` | `0.0020` | `0.0234` | `Hb` anlamlı biçimde iyi |
| `logistic` | `nll` | `Zd_vs_Hb` | `200` | `hmb_test` | `+0.3650` | `+0.3676` | `0.0020` | `0.0234` | `Hb` anlamlı biçimde iyi |
| `logistic` | `nll` | `Zd_vs_Hb` | `1000` | `hmb_test` | `+0.3845` | `+0.3847` | `0.0020` | `0.0234` | `Hb` anlamlı biçimde iyi |
| `logistic` | `nll` | `Zd_vs_Hb` | `50` | `bodega_test` | `+0.3117` | `+0.3221` | `0.0020` | `0.0234` | `Hb` anlamlı biçimde iyi |
| `logistic` | `nll` | `Zd_vs_Hb` | `200` | `bodega_test` | `+0.3477` | `+0.3359` | `0.0020` | `0.0234` | `Hb` anlamlı biçimde iyi |
| `logistic` | `nll` | `Zd_vs_Hb` | `1000` | `bodega_test` | `+0.3599` | `+0.3655` | `0.0020` | `0.0234` | `Hb` anlamlı biçimde iyi |
| `logistic` | `acc` | `Z_vs_H` | `50` | `hmb_test` | `-0.0632` | `-0.0640` | `0.0020` | `0.0234` | `H` anlamlı biçimde iyi |
| `logistic` | `acc` | `Z_vs_H` | `200` | `hmb_test` | `-0.0542` | `-0.0523` | `0.0020` | `0.0234` | `H` anlamlı biçimde iyi |
| `logistic` | `acc` | `Z_vs_H` | `1000` | `hmb_test` | `-0.0515` | `-0.0526` | `0.0020` | `0.0234` | `H` anlamlı biçimde iyi |
| `logistic` | `acc` | `Z_vs_H` | `50` | `bodega_test` | `+0.0030` | `-0.0008` | `1.0000` | `1.0000` | Fark gösterilemedi |
| `logistic` | `acc` | `Z_vs_H` | `200` | `bodega_test` | `+0.0260` | `+0.0206` | `0.0488` | `0.1465` | Fark gösterilemedi |
| `logistic` | `acc` | `Z_vs_H` | `1000` | `bodega_test` | `-0.0232` | `-0.0304` | `0.0645` | `0.1465` | Fark gösterilemedi |
| `logistic` | `acc` | `Zd_vs_Hb` | `50` | `hmb_test` | `-0.1255` | `-0.0911` | `0.0020` | `0.0234` | `Hb` anlamlı biçimde iyi |
| `logistic` | `acc` | `Zd_vs_Hb` | `200` | `hmb_test` | `-0.1068` | `-0.1073` | `0.0020` | `0.0234` | `Hb` anlamlı biçimde iyi |
| `logistic` | `acc` | `Zd_vs_Hb` | `1000` | `hmb_test` | `-0.1176` | `-0.1173` | `0.0020` | `0.0234` | `Hb` anlamlı biçimde iyi |
| `logistic` | `acc` | `Zd_vs_Hb` | `50` | `bodega_test` | `-0.1414` | `-0.1063` | `0.0020` | `0.0234` | `Hb` anlamlı biçimde iyi |
| `logistic` | `acc` | `Zd_vs_Hb` | `200` | `bodega_test` | `-0.0934` | `-0.0996` | `0.0020` | `0.0234` | `Hb` anlamlı biçimde iyi |
| `logistic` | `acc` | `Zd_vs_Hb` | `1000` | `bodega_test` | `-0.0980` | `-0.1017` | `0.0020` | `0.0234` | `Hb` anlamlı biçimde iyi |
| `ensemble` | `nll` | `Z_vs_H` | `50` | `hmb_test` | `+0.1446` | `+0.1421` | `0.0020` | `0.0313` | `H` anlamlı biçimde iyi |
| `ensemble` | `nll` | `Z_vs_H` | `200` | `hmb_test` | `+0.1513` | `+0.1502` | `0.0020` | `0.0313` | `H` anlamlı biçimde iyi |
| `ensemble` | `nll` | `Z_vs_H` | `1000` | `hmb_test` | `+0.2388` | `+0.2308` | `0.0020` | `0.0313` | `H` anlamlı biçimde iyi |
| `ensemble` | `nll` | `Z_vs_H` | `all` | `hmb_test` | `+0.1825` | `+0.1833` | `0.0020` | `0.0313` | `H` anlamlı biçimde iyi |
| `ensemble` | `nll` | `Z_vs_H` | `50` | `bodega_test` | `-0.0033` | `-0.0303` | `0.8457` | `1.0000` | Fark gösterilemedi |
| `ensemble` | `nll` | `Z_vs_H` | `200` | `bodega_test` | `+0.2086` | `+0.2115` | `0.0059` | `0.0313` | `H` anlamlı biçimde iyi |
| `ensemble` | `nll` | `Z_vs_H` | `1000` | `bodega_test` | `+0.2691` | `+0.2751` | `0.0020` | `0.0313` | `H` anlamlı biçimde iyi |
| `ensemble` | `nll` | `Z_vs_H` | `all` | `bodega_test` | `-0.1149` | `-0.1297` | `0.0020` | `0.0313` | **`Z` anlamlı biçimde iyi** |
| `ensemble` | `nll` | `Zd_vs_Hb` | `50` | `hmb_test` | `+0.1628` | `+0.1745` | `0.0020` | `0.0313` | `Hb` anlamlı biçimde iyi |
| `ensemble` | `nll` | `Zd_vs_Hb` | `200` | `hmb_test` | `+0.1372` | `+0.1318` | `0.0020` | `0.0313` | `Hb` anlamlı biçimde iyi |
| `ensemble` | `nll` | `Zd_vs_Hb` | `1000` | `hmb_test` | `+0.2317` | `+0.2313` | `0.0020` | `0.0313` | `Hb` anlamlı biçimde iyi |
| `ensemble` | `nll` | `Zd_vs_Hb` | `all` | `hmb_test` | `+0.1308` | `+0.1322` | `0.0020` | `0.0313` | `Hb` anlamlı biçimde iyi |
| `ensemble` | `nll` | `Zd_vs_Hb` | `50` | `bodega_test` | `-0.0916` | `+0.0562` | `0.8457` | `1.0000` | Fark gösterilemedi |
| `ensemble` | `nll` | `Zd_vs_Hb` | `200` | `bodega_test` | `+0.2515` | `+0.2403` | `0.0020` | `0.0313` | `Hb` anlamlı biçimde iyi |
| `ensemble` | `nll` | `Zd_vs_Hb` | `1000` | `bodega_test` | `+0.2056` | `+0.1921` | `0.0020` | `0.0313` | `Hb` anlamlı biçimde iyi |
| `ensemble` | `nll` | `Zd_vs_Hb` | `all` | `bodega_test` | `-0.8693` | `-0.8637` | `0.0020` | `0.0313` | **`Zd` anlamlı biçimde iyi** |
| `ensemble` | `acc` | `Z_vs_H` | `50` | `hmb_test` | `-0.0449` | `-0.0359` | `0.0020` | `0.0313` | `H` anlamlı biçimde iyi |
| `ensemble` | `acc` | `Z_vs_H` | `200` | `hmb_test` | `-0.0356` | `-0.0368` | `0.0020` | `0.0313` | `H` anlamlı biçimde iyi |
| `ensemble` | `acc` | `Z_vs_H` | `1000` | `hmb_test` | `-0.0743` | `-0.0746` | `0.0020` | `0.0313` | `H` anlamlı biçimde iyi |
| `ensemble` | `acc` | `Z_vs_H` | `all` | `hmb_test` | `-0.0827` | `-0.0818` | `0.0020` | `0.0313` | `H` anlamlı biçimde iyi |
| `ensemble` | `acc` | `Z_vs_H` | `50` | `bodega_test` | `+0.0146` | `+0.0103` | `0.3750` | `0.7500` | Fark gösterilemedi |
| `ensemble` | `acc` | `Z_vs_H` | `200` | `bodega_test` | `-0.0926` | `-0.0974` | `0.0039` | `0.0313` | `H` anlamlı biçimde iyi |
| `ensemble` | `acc` | `Z_vs_H` | `1000` | `bodega_test` | `-0.0717` | `-0.0922` | `0.0020` | `0.0313` | `H` anlamlı biçimde iyi |
| `ensemble` | `acc` | `Z_vs_H` | `all` | `bodega_test` | `+0.0316` | `+0.0395` | `0.0098` | `0.0313` | **`Z` anlamlı biçimde iyi** |
| `ensemble` | `acc` | `Zd_vs_Hb` | `50` | `hmb_test` | `-0.1232` | `-0.0858` | `0.0020` | `0.0313` | `Hb` anlamlı biçimde iyi |
| `ensemble` | `acc` | `Zd_vs_Hb` | `200` | `hmb_test` | `-0.0497` | `-0.0521` | `0.0020` | `0.0313` | `Hb` anlamlı biçimde iyi |
| `ensemble` | `acc` | `Zd_vs_Hb` | `1000` | `hmb_test` | `-0.0753` | `-0.0751` | `0.0020` | `0.0313` | `Hb` anlamlı biçimde iyi |
| `ensemble` | `acc` | `Zd_vs_Hb` | `all` | `hmb_test` | `-0.0776` | `-0.0778` | `0.0020` | `0.0313` | `Hb` anlamlı biçimde iyi |
| `ensemble` | `acc` | `Zd_vs_Hb` | `50` | `bodega_test` | `-0.0442` | `-0.0731` | `0.3750` | `0.7500` | Fark gösterilemedi |
| `ensemble` | `acc` | `Zd_vs_Hb` | `200` | `bodega_test` | `-0.1035` | `-0.0996` | `0.0020` | `0.0313` | `Hb` anlamlı biçimde iyi |
| `ensemble` | `acc` | `Zd_vs_Hb` | `1000` | `bodega_test` | `-0.0655` | `-0.0511` | `0.0020` | `0.0313` | `Hb` anlamlı biçimde iyi |
| `ensemble` | `acc` | `Zd_vs_Hb` | `all` | `bodega_test` | `+0.3045` | `+0.3050` | `0.0020` | `0.0313` | **`Zd` anlamlı biçimde iyi** |

---

## 8. Video Kontrolü (`results/m2b/eval/video.csv`)

- **Nokta sayıları:** HMB test blokları `n = 257`, Bodega Head `n = 272` (Bodega'da video sınıfı 1 yoktur).
- Biçim: `3-sınıflı ACC / kaya-vs-değil ACC` (ortalama ± std; Wilcoxon uygulanmaz).

| Model | Bölge | `n` | `H` | `Hb` | `Z` | `Zd` | `H+Z` | `Z+d` | `Zd+d` |
|---|---|---|---|---|---|---|---|---|---|
| `logistic` | HMB (257) | `200` | `0.536±0.043 / 0.650±0.024` | `0.547±0.049 / 0.647±0.021` | `0.556±0.069 / 0.649±0.040` | `0.511±0.023 / 0.575±0.022` | `0.535±0.040 / 0.641±0.034` | `0.572±0.060 / 0.655±0.046` | `0.505±0.020 / 0.570±0.020` |
| `logistic` | HMB (257) | `all` | `0.521 / 0.650` | `0.541 / 0.650` | `0.603 / 0.716` | `0.545 / 0.607` | `0.514 / 0.661` | `0.533 / 0.611` | `0.521 / 0.584` |
| `logistic` | Bodega (272) | `200` | `0.676±0.044 / 0.767±0.023` | `0.686±0.052 / 0.790±0.027` | `0.638±0.040 / 0.682±0.025` | `0.550±0.052 / 0.560±0.054` | `0.638±0.035 / 0.718±0.020` | `0.640±0.052 / 0.700±0.028` | `0.564±0.033 / 0.581±0.033` |
| `logistic` | Bodega (272) | `all` | `0.669 / 0.798` | `0.658 / 0.816` | `0.699 / 0.757` | `0.699 / 0.699` | `0.651 / 0.790` | `0.669 / 0.761` | `0.673 / 0.688` |
| `ensemble` | HMB (257) | `200` | `0.535±0.044 / 0.631±0.022` | `0.597±0.032 / 0.655±0.016` | `0.518±0.054 / 0.636±0.042` | `0.609±0.048 / 0.668±0.042` | `0.511±0.050 / 0.644±0.040` | `0.525±0.048 / 0.631±0.040` | `0.604±0.051 / 0.661±0.043` |
| `ensemble` | HMB (257) | `all` | `0.475±0.016 / 0.685±0.007` | `0.514±0.008 / 0.679±0.008` | `0.547±0.022 / 0.687±0.008` | `0.580±0.030 / 0.713±0.016` | `0.515±0.020 / 0.705±0.013` | `0.522±0.026 / 0.684±0.016` | `0.551±0.019 / 0.682±0.013` |
| `ensemble` | Bodega (272) | `200` | `0.714±0.029 / 0.776±0.020` | `0.753±0.036 / 0.803±0.018` | `0.557±0.058 / 0.692±0.029` | `0.592±0.056 / 0.690±0.024` | `0.629±0.025 / 0.732±0.031` | `0.607±0.029 / 0.697±0.032` | `0.603±0.066 / 0.688±0.020` |
| `ensemble` | Bodega (272) | `all` | `0.629±0.018 / 0.830±0.006` | `0.494±0.004 / 0.814±0.004` | `0.553±0.035 / 0.756±0.015` | `0.557±0.028 / 0.762±0.024` | `0.588±0.027 / 0.790±0.009` | `0.487±0.023 / 0.705±0.015` | `0.389±0.023 / 0.724±0.019` |

*(Tam `n ∈ {50, 200, 1000, all}` satırları `results/m2b/eval/video.csv` içindedir.)*

---

## 9. Şekiller, Kesilen İşler ve §M2b.10 Kararlarına Uyum

- **Şekiller (tümü < 1 MB):**
  - `results/figures/m2b_latent_pca.png` (320.1 KB)
  - `results/figures/m2b_label_curve_nll.png` (386.1 KB)
  - `results/figures/m2b_recon_examples.png` (87.7 KB)
- **Kesilen işler:** **YOK.** Tüm 7 öznitelik seti, hem `LogisticBaseline` hem `DeepEnsemble`, tüm `n ∈ {50, 200, 1000, all}` ve 10 tohum eksiksiz çalıştırıldı.
- **§M2b.10 Kararlarına Uyum:** (1) Girdi maskesi `isfinite(bathy) & isfinite(bs)`; (2) SSL eğitim = HMB `train` izleri, checkpoint seçimi = HMB `val` izleri; (3) NLL birincil, ACC ikincil; (4) Yeni `C` ızgarası `{0.001..1000}`, M2a yeniden üretim kontrolü eski `{0.001..100}` ile; (5) Doğrulama etiket bütçesi `min(n, |val|)` (tohumlu); (6) Geçersiz pikseller `0.0` ile dolduruldu, ek maske kanalı yok; (7) `DeepEnsemble` `wd_grid = [0.05, 0.5, 5.0]` HMB `val` alt kümesiyle seçildi ve gerekçelendirildi.

---

## 10. Komut Çıktıları (Kopyala-Yapıştır)

```text
> uv run ruff check .
All checks passed!

> uv run pytest -q
99 passed, 5 deselected, 16 warnings in 47.30s

> uv run pytest -m data -q
5 passed, 99 deselected, 2 warnings in 34.10s
```

---

## 11. AÇIK SORULAR / Varsayımlar

1. **`DeepEnsemble` `n = all` Bodega Head derinlik kayması:** `Hb` ve `Zd+d` setlerinde `DeepEnsemble` (`n = 8,824`) HMB'nin mutlak derinlik aralığına aşırı uyum gösterip Bodega'da belirgin NLL/ACC çöküşü yaşarken, `LogisticBaseline` ve mutlak derinlik içermeyen `Zd` bu çöküşü yaşamamıştır. **Soru (M5 için):** M5'teki bölge-dışı IPP deneylerinde el yapımı özelliklerden mutlak `depth` bandının çıkarılması veya sıcaklık ölçekleme / daha güçlü düzenlileştirme test edilmeli mi?
2. **`DeepEnsemble` `wd_select_per_seed: false`:** Spec §M2b.7.2'de izin verildiği üzere, her `(set, n)` için `weight_decay` tohum `0`'ın `min(n, |val|)` HMB `val` alt kümesinden seçildi. Çoğu hücrede `wd = 5.0` (ızgaranın üst ucu) seçildi; M5'te daha geniş bir `wd` aralığı veya erken durdurma değerlendirilebilir.

---

## 12. Bir Sonraki Adım Önerisi

Claude Code denetimi ve Emre onayı sonrası `antigravity/m2b-ssl-encoder` branch'i `main`'e birleştirilerek M2 tamamlanabilir; ardından **M5 (Deneyler)** aşamasında M2a (`H`/`Hb`) ve M2b (`Z`/`Zd`) temsilleriyle M3 (GP + DeepEnsemble + sıcaklık ölçekleme) ve M4 (IPP stratejileri) gerçek HMB ve Bodega Head verisinde birleştirilip karşılaştırılabilir.
