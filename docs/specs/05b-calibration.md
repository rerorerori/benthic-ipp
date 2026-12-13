# M5b — Kalibrasyonun bilgi-güdümlü planlamaya etkisi

Durum: Claude Code tarafından yazıldı (2026-12-12). Kod: Antigravity (AG-10). Deney tasarımı ve istatistik: Claude Code.
Bu belge M5b sonuçlarından **önce** yazılmıştır. Birincil hipotezler, metrikler ve testler §8'de sabitlenir. Pilot dışında
sonuçlara bakılarak yapılan her değişiklik raporda "SAPMA" olarak yazılır.
Ön koşul: M5 (spec 05) tam koşusu bitmiş ve `results/m5/` altındaki GP koşuları mevcut olmalı (T=1 koşularının yeniden kullanımı, §6).

## 1. Soru ve gerekçe
M5, belirsizlik-güdümlü stratejileri bütçesi eşlenmiş şerit taramayla karşılaştırdı; ancak belirsizliğin **ne kadar doğru**
olduğunu (kalibrasyon) değişken olarak ele almadı. Literatürde kalibrasyonun aktif örnekleme/IPP'ye etkisi hep **farklı modeller**
karşılaştırılarak ölçülmüş (ensemble vs MC dropout vs GP vs EDL); kalibrasyonla model sınıfı karışık kalmış. Aynı modelin
yalnızca kalibrasyonunu değiştirip planlama üzerindeki etkisini ölçen bir çalışma bulunamadı
(bkz. `reports/Kalibrasyon ve bentik IPP literatürü.md`; Casado-Pérez ve ark. 2026 regresyonda, kontrollü müdahale yok).

Sorular:
- **S1 (müdahale):** Aynı GP'nin olasılıklarını sıcaklıkla bilerek aşırı güvenli (T=0.5) veya aşırı temkinli (T=2) yapmak,
  uyarlanabilir planlayıcının **topladığı verinin kalitesini** değiştirir mi?
- **S2 (görev içi yeniden kalibrasyon):** Ayrı doğrulama etiketi olmadan, yalnızca görevde gözlenen hücrelerle (blok çapraz doğrulama)
  sıcaklık ayarlamak (a) raporlanan haritanın kalibrasyonunu, (b) toplanan verinin kalitesini iyileştirir mi?
- **S3 (ikincil):** Tek geçişli EDL sınıflandırıcı (Sensoy ve ark. 2018) ve etiket gürültüsü bu tabloyu nasıl değiştirir?

Kuramsal not (yöntem bölümü için; T5b.4 ile sınanır): 2 sınıfta sıcaklık, entropi/en-az-güven/marj sıralamasını değiştiremez.
**Düzeltme (2026-12-13, sonuçlardan bağımsız):** bu yalnızca **tek bir logit vektörü** için doğrudur. Planlayıcının kullandığı, örnekler üzerinden ortalanmış olasılığın entropisinde K=2'de de sıralama değişebilir (gizli fark N(1, 0.1²) ve N(1.6, 1.5²): T=1'de 0.583 > 0.552, T=0.5'te 0.369 < 0.470 nat; Claude sayısal olarak doğruladı). T5b.4'ün 2 sınıflı kısmı tek örnekle yazıldığı için geçiyor; ön kayıtlı test değişmez, makale metni düzeltildi.
3 sınıfta değiştirebilir (örnek: logit a=(2,2,−3), b=(1.2,0,0); entropiye göre T=0.5'te a, T=1'de b önde). BALD ve yol boyunca
entropi **toplayan** planlayıcılar (thesis_hybrid) ise sıralama değişmese bile belirsizliğin mutlak ölçeğine duyarlıdır. Yani
etkinin büyüklüğü ampirik bir sorudur.

## 2. Temel ayrım: yönlendirme ve yeniden yapılandırma
Her yeniden eğitimde (refit) model **bir kez** eğitilir ve ızgara üzerinde **bir kez** olasılık örnekleri çekilir
(`samples`, şekil (S, N_valid, K)). Bu örneklerden iki inanç (Belief) türetilir:
- **Planlama inancı** `belief_plan`: koşulun sıcaklığı T_plan uygulanmış örneklerden. **Yalnızca planlayıcı** bunu görür.
- **Yeniden yapılandırma inancı** `belief_recon`: T=1, yani modelin kendi çıktısı.

Metrikler bu iki inanç üzerinden ayrı ayrı hesaplanır (§5). Böylece:
- `nll_recon` farkı = kalibrasyonun **yönlendirme** (hangi veriyi topladığımız) üzerindeki etkisi;
- `nll_plan` / `nll_cal` farkı = kalibrasyonun **raporlanan haritaya** doğrudan etkisi.

Şerit tarama ve rastgele stratejinin yörüngesi inançtan bağımsızdır. Bu yüzden onların `nll_recon` değeri T'den bağımsız olmalıdır
(kontrol; T5b.3).

### 2.1 Sıcaklığın örneklere uygulanması (model-bağımsız)
Her örnek için `p_s(T) = softmax(log(clip(p_s, 1e-12, 1)) / T)`. GP'de bu, gizli değişken örneklerini `f/T` ile ölçeklemeye eşittir
(ortalama ve varyans birlikte); ensemble'da her üyenin logitini T'ye bölmeye eşittir. **T == 1 ise dönüşüm hiç uygulanmaz** (bit düzeyinde
özdeşlik; M5 koşularının yeniden kullanımı buna dayanır). Ortalama olasılık, entropi ve BALD, dönüştürülmüş örneklerden M0 fonksiyonlarıyla
hesaplanır.

## 3. Dünya, modeller ve görev (M5'ten aynen)
- Pencereler: `results/m5/windows.csv` (HMB 10 + Bodega Head 10 değerlendirme penceresi). Yeni pencere seçilmez.
- Öznitelik seti H (17 bant), `configs/m5.yaml`'daki görev parametreleri, tohumlar {0, 1, 2}, bütçeler {4000, 5500, 8000} m,
  `exact_refit: true`, uyarlanabilir stratejiler B_max = 8000'de bir kez koşar.
- Birincil model: M5 pilotunda seçilen SparseGP (n_inducing 128). İkincil: DeepEnsemble (wd 5).
- Stratejiler: `entropy_greedy`, `bald_greedy`, `thesis_hybrid` (uyarlanabilir) ve `lawnmower` (kontrol + referans).
  `random` M5b'de koşulmaz.

## 4. Koşullar
| Kod | Planlama sıcaklığı | Açıklama | Model | Öncelik |
|---|---|---|---|---|
| `T1` | 1 | M5 koşusu (yeniden kullanılır, §6) | GP | — |
| `T05` | 0.5 | aşırı güvenli | GP | P1 |
| `T2` | 2 | aşırı temkinli | GP | P1 |
| `CV` | T_cv (görev içi, §4.1) | ayrı etiket yok | GP | P1 |
| `OR` | T_or (kahin, §4.2) | üst sınır referansı, uygulanabilir değil | GP | P2 |
| `NZ10`, `NZ20` | 1 | gözlem etiketi gürültüsü `obs_flip_prob` 0.1 / 0.2 | GP | P3 |
| `EDL` | 1 | EDL sınıflandırıcı (§4.3) | EDL | P4 |
| `ENS-T05`, `ENS-T2` | 0.5 / 2 | ensemble ile müdahale | Ensemble | P5 |

Şerit tarama, T05/T2/CV/OR koşullarında da koşulur (her bütçe için; yörüngesi değişmez ama `nll_plan` ve `nll_cal` değişir).
NZ koşullarında yalnızca `bald_greedy`, `thesis_hybrid`, `lawnmower`.

### 4.1 Görev içi yeniden kalibrasyon (CV)
- Her `recal_every_m = 1000` m'de (1000, 2000, …; ilk 1000 m'ye kadar T=1) şu yapılır:
  1. Gözlenen hücreler, yörünge üzerindeki **ilk gözlenme mesafesine** göre 250 m'lik bölütlere ayrılır; bölütler sırayla
     K=3 katmana dağıtılır (0,1,2,0,1,2,…). Başlangıç transekti de bölütlere dahildir.
  2. Her katman için modelin **aynı hiperparametre ve tohumla** yeni bir kopyası diğer iki katmanla eğitilir; tutulan katmanda
     S örnek çekilir.
  3. Tüm tutulan tahminler birleştirilir ve T, `t_grid = 2^linspace(-2, 2, 41)` (0.25 … 4) üzerinde **ortalama olasılığın NLL'ini**
     en aza indiren değer olarak seçilir (eşitlikte 1'e en yakın olan).
  4. Bulunan T_cv bir sonraki yeniden kalibrasyona kadar her refit'te planlama inancına uygulanır.
- Bir katmanda < 20 gözlem varsa ya da herhangi bir sınıf eğitim katmanlarında hiç yoksa o noktada T değişmez (önceki değer kalır)
  ve `recal_skipped` sayılır.
- Bilinen yanlılık: planlayıcının seçtiği hücreler haritanın rastgele örneği değildir. Bu yüzden T_cv'nin T_or'dan sapması
  (|log T_cv − log T_or|) her yeniden kalibrasyonda kaydedilir ve raporlanır.

### 4.2 Kahin sıcaklık (OR) ve her koşulda T_or kaydı
- T_or: o anki T=1 örneklerinden, pencerenin **tüm geçerli hücrelerinin gerçek etiketleriyle**, aynı `t_grid` üzerinde seçilen sıcaklık.
  Uygulanabilir değildir; yeniden kalibrasyonun ulaşabileceği üst sınırı gösterir.
- **Her koşulda ve her refit'te** T_or hesaplanıp `t_oracle` sütununa yazılır (ucuz; ek eğitim gerektirmez). OR koşulunda bu değer
  ayrıca planlama inancına uygulanır.

### 4.3 EDL sınıflandırıcı (`src/benthic/models/edl.py`, `ProbClassifier`)
- Ağ: ensemble üyesiyle aynı MLP (gizli [64, 64], ReLU, standardizasyon), çıkış `evidence = softplus(z)`, `alpha = evidence + 1`.
- Kayıp: Sensoy ve ark. 2018 Denk. 5 (beklenen kare hata) + `λ_t · KL(Dir(α̃) ‖ Dir(1))`, `λ_t = min(1, epoch / 10)`,
  `α̃ = y + (1 − y) ⊙ α`.
- `predict_proba` = α / Σα. `predict_proba_samples(X, S)` = tohumlu Dirichlet(α) örnekleri (BALD bu örneklerden hesaplanır).
- Hiperparametre: yalnızca weight_decay ∈ {5, 20, 50}, M5 pilotu ile aynı yöntemle (HMB 2 pilot penceresi, lawnmower, B=8000,
  ortalama NLL). epochs, lr, batch ensemble ile aynı.
- Eleştiri kontrolü (Shen ve ark. 2024, Jürgens ve ark. 2024): her refit'te gözlenen hücrelerde ortalama `K / Σα` ve BALD kaydedilir.
  Veri arttıkça azalması beklenir; azalmıyorsa raporda açıkça yazılır.

## 5. Metrikler (her refit satırında; `curve.csv` M5 sütunlarına ek)
- `nll_recon`, `ece_recon`, `acc_recon`: belief_recon (T=1) ile tüm geçerli hücrelerde. **Birincil metrik `nll_recon`.**
- `nll_plan`, `ece_plan`: planlama inancıyla (T_plan uygulanmış).
- `nll_cal`, `ece_cal`: T_cv uygulanmış harita. Yalnızca CV koşulunda; diğer koşullarda NaN.
- `nll_recon_unobs`: gözlenmemiş hücrelerde nll_recon.
- `t_plan`, `t_oracle`, `t_cv` (yoksa NaN), `recal_skipped`.
- `rho_ent_err`: gözlenmemiş hücrelerde planlama inancının entropisi ile hücre başına log kaybı arasındaki Spearman korelasyonu
  ("belirsizlik hatayı gösteriyor mu?"). En fazla 5000 hücrelik tohumlu alt örnek kullanılır.
- Yörünge ayrışması (sonradan, `trajectory.npz`'den): aynı pencere ve tohumdaki T1 koşusuyla gözlenen hücre kümelerinin Jaccard
  benzerliği; dist = 4000 ve 8000'de.
- Video uyumu (betimleyici, yalnızca B=8000 son haritası): MAJOR_GEO noktalarında 0, 10 ve 20 m tamponla (tamponda en olası sınıfın
  çoğunluğu) doğruluk. M5'teki video eşleme kodu yeniden kullanılır.
- Terim: haritaya göre hesaplanan doğruluk raporda **"USGS haritasıyla uyum"** olarak adlandırılır (etiketler aynı akustik girdilerden
  türetilmiştir; Radoux ve Bogaert 2020).

## 6. M5 koşularının yeniden kullanımı (T1)
- `loop.py`'deki değişiklikten sonra M5'in GP koşularından **6 tanesi** (her uyarlanabilir strateji için HMB ve Bodega'dan birer
  pencere, tohum 0) yeni kodla T=1'de yeniden koşulur. M5 `curve.csv` sütunları (`nll`, `ece`, `acc`, …) bit düzeyinde eşit olmalıdır
  (T5b.1). Eşitse T1 için M5 koşuları kullanılır ve eksik yeni sütunlar (`t_oracle`, `rho_ent_err`, …) yalnızca bu 6 koşuda vardır;
  analizde T1'in `nll_recon` değeri M5 `nll` sütunudur.
- Eşit değilse DUR ve AÇIK SORU yaz. (Muhtemel çözüm: T1'i de yeni kodla baştan koşmak; ek ~1.5 saat.)

## 7. Pilot (HMB'nin 2 pilot penceresi, tohum {0, 1, 2})
- EDL weight_decay seçimi (§4.3).
- Süre ölçümü: T05, CV ve EDL için `bald_greedy`, B=8000. Bu sürelerle tam deneyin toplam süresini tahmin et.
- Pilot sırasında CV'nin kaç noktada atlandığı (`recal_skipped`) raporlanır. Atlanma oranı > %30 ise DUR ve AÇIK SORU yaz.
- Pilot pencereleri analizde kullanılmaz.

## 8. Önceden kayıtlı hipotezler ve istatistik
Analiz birimi pencere: her pencere için önce 3 tohumun ortalaması alınır. M5'ten farklı olarak birincil testlerde **iki bölge birlikte**
kullanılır (n = 20 pencere). Gerekçe: bölge başına n = 10'da kesin Wilcoxon'un en küçük iki yönlü p değeri 0.00195'tir ve 18 testlik
Holm ailesinde hiçbir sonuç anlamlı olamaz. Bölge bazında sonuçlar betimleyici olarak ayrıca verilir.
Testler: eşleştirilmiş kesin iki yönlü Wilcoxon işaretli sıra testi (sıfır farklar `zsplit`); etki büyüklüğü = farkların medyanı;
pencere düzeyinde bootstrap %95 GA (10 000 yeniden örnekleme, tohum 42).

**Aile A (birincil, S1, 18 test):** `nll_recon` için T05 − T1 ve T2 − T1; 3 uyarlanabilir strateji × 3 bütçe × 2 karşıtlık. Holm, α = 0.05.
**Aile B (S2, 18 test):** CV − T1; (a) `nll_cal` (CV) vs `nll_recon` (T1), raporlanan harita; (b) `nll_recon`, yönlendirme;
3 uyarlanabilir strateji × 3 bütçe × 2 metrik. Holm. (Şerit tarama için (a) ayrıca betimleyici verilir.)
**İkincil (betimleyici + kendi Holm aileleri):** OR − T1, NZ (NZ − T1, strateji × bütçe), EDL (EDL vs GP, strateji × bütçe),
ENS-T. Bu sonuçlar "keşifsel" diye etiketlenir.

**Pratik eşdeğerlik:** |Δ nll_recon| < 0.01 nat önemsiz kabul edilir. Bir karşıtlığın %95 GA'sı tamamen (−0.01, +0.01) içindeyse
"pratikte eşdeğer" denir (TOST yorumu). Böylece anlamlı fark bulunmazsa sonuç, "yetersiz güç" ile "gerçekten küçük etki" ayrılarak raporlanır.

**Yorum kuralları (önceden):**
- Aile A'da anlamlı fark yoksa ve GA'lar eşdeğerlik bandındaysa: "uyarlanabilir planlama, iki kat kalibrasyon hatasına karşı sağlam"
  (Casado-Pérez ve ark.'ın "planlayıcı hatanın ~%1'ini açıklar" bulgusuyla tutarlı).
- Etki stratejiye bağlıysa (ör. thesis_hybrid'de var, entropy_greedy'de yok), §1'deki ölçek duyarlılığı açıklaması öne sürülür ama
  kanıtlanmış sayılmaz.
- Şerit taramanın `nll_recon` değeri koşullar arasında değişirse bu bir hatadır; analiz durdurulur.
- `rho_ent_err` ve Jaccard yalnızca mekanizma açıklaması içindir; hipotez testi yapılmaz.

## 9. Kabul ölçütleri (`tests/test_m5b_*.py`; birim testleri CPU, toplam < 2 dk; gerçek veri testleri `@pytest.mark.data`)
- **T5b.1** (data): §6'daki 6 koşu M5 `curve.csv` ile bit düzeyinde eşit.
- **T5b.2**: Sıcaklık dönüşümü: T=1'de girdiyle özdeş nesne değerleri (np.array_equal); T→0'da ortalama olasılık argmax'a yakınsar;
  T=2'de entropi artar, T=0.5'te azalır (rastgele sentetik örnekler).
- **T5b.3**: Sentetik dünyada lawnmower (ve random) yörüngesi ile `nll_recon` T ∈ {0.5, 1, 2} için özdeş.
- **T5b.4**: §1'deki 3 sınıflı karşı örnek: entropi sıralaması T=0.5 ve T=1 arasında yer değiştirir; 2 sınıflı rastgele 1000 çiftte hiç değişmez.
- **T5b.5**: CV katman ataması: 250 m bölütler, round-robin, deterministik; hiçbir hücre iki katmanda değil; tüm gözlenen hücreler bir katmanda.
- **T5b.6**: `t_grid` arama: bilinen sıcaklıkla (T*=2) üretilmiş sentetik veride seçilen T, ızgaranın T*'a en yakın noktası.
- **T5b.7**: EDL: `predict_proba` satırları 1'e toplanır; Dirichlet örnekleri tohumla tekrarlanabilir; ayrık iki kümeli sentetik veride
  eğitim sonrası doğruluk > 0.9 ve eğitim verisinden uzak noktalarda `K/Σα` eğitim noktalarından büyük.
- **T5b.8**: `nll_cal` CV dışındaki koşullarda NaN; `t_oracle` her satırda sonlu ve `t_grid` içinde.
- M4 ve M5 testleri değişmeden yeşil kalır (`uv run pytest -q`, `uv run pytest -m data -q`), `uv run ruff check .` temiz.

## 10. Kapsam, öncelik ve kesme sırası
- Tahmini süre (M5 pilot zamanlarına göre, 4 süreç): T05+T2 ~3.5 sa, CV ~3.5 sa, OR ~2 sa, NZ ~3.5 sa, EDL ~1 sa, ENS-T ~1.5 sa;
  toplam ~15 sa. İki gecede koşulabilir. Pilot tahmini > 20 saatse aşağıdaki sırayla kes:
  1. ENS-T kaldır; 2. NZ yalnızca NZ20; 3. EDL kaldır; 4. OR'yi yalnızca `bald_greedy`'ye indir; 5. tohum 3 → 2.
- **Asla kesilmez:** T05, T2, CV (GP, 20 pencere, 3 uyarlanabilir strateji + lawnmower).
- Ek bölgeler (AG-09: Pigeon Point, Santa Cruz) M5b'ye dahil **değildir**. Hazır olurlarsa ayrı bir "tekrar" deneyi olarak
  sonuçlar görülmeden ayrıca kararlaştırılır.

## 11. Çıktılar
- `results/m5b/runs/<koşul>/<model>/<blok>/<pencere>/<strateji>/b<bütçe>/s<tohum>/{curve.csv, trajectory.npz, config.yaml}`
- `results/m5b/summary.csv` (koşu başına satır), `results/m5b/stats_familyA.csv`, `stats_familyB.csv`, `stats_secondary.csv`
- Şekiller:
  - `results/figures/m5b_temperature.png`: strateji başına ΔNLL_recon (T05−T1, T2−T1) pencere noktaları + GA, bütçelere göre;
    eşdeğerlik bandı gölgeli.
  - `results/figures/m5b_recal.png`: (sol) CV vs T1 raporlanan harita NLL'i; (sağ) görev boyunca log T_cv ve log T_or eğrileri.
  - `results/figures/m5b_mechanism.png`: Jaccard (T05/T2 vs T1) ve `rho_ent_err` kutu grafikleri.
  - `results/figures/m5b_edl.png` (koşulduysa): EDL vs GP NLL eğrileri ve gözlenen hücrelerde `K/Σα`.
- `docs/reports/antigravity-m5b-calibration.md`: pilot, süreler, yapılan kesmeler, sapmalar, tüm tablolar.

## 12. Kapsam dışı
- IBV (Anyosa, Eidsvik ve Pizarro 2023 tarzı integrated Bernoulli variance) planlayıcısı: M5b sonrası ayrı bir spec (M5c) olarak
  değerlendirilecek; M5b'ye eklenmez.
- Konformal tahmin, vektör/matris ölçekleme, sıcaklığın öğrenme sırasında (eğitim kaybına) eklenmesi.
- Önceden eğitilmiş model, yeni pencere seçimi, yeni öznitelikler.
