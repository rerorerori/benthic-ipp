# AG-05 — IPP benzetimi ve stratejiler, sentetik dünyayla (M4)

> Önce `AG-00-ortak.md` bloğunu yapıştır.

```text
GÖREV: docs/specs/04-ipp-sim.md. Branch: antigravity/m4-ipp-sim
Taban: main. AG-03 (veri) ve AG-04 (modeller) ile PARALEL çalışır; onların dosyalarına dokunma.
VERİ İNDİRME YOK. Gerçek veri yok; yalnızca sentetik dünya.

AMAÇ
Bir AUV'nin sınırlı yol bütçesiyle hangi hücrelerin etiketini göreceğine karar veren beş strateji ve bunları adil biçimde
karşılaştıracak benzetim döngüsü. Model olarak yalnızca base.ProbClassifier arayüzünü kullan; M3 modelleri M5'te bağlanacak.

DOKUNABİLECEĞİN DOSYALAR
- src/benthic/ipp/__init__.py, world.py, vehicle.py, strategies.py, loop.py, reference_model.py
- src/benthic/viz/ipp.py (demo şekli)
- configs/ipp_synthetic.yaml
- scripts/ipp_synthetic_demo.py
- tests/test_ipp_*.py (fixture'ları bu dosyaların içinde tanımla; tests/conftest.py'ye DOKUNMA)
- docs/reports/antigravity-m4-ipp-sim.md
DOKUNMA: src/benthic/models/* (base.py dahil; arayüz değişikliği gerekiyorsa AÇIK SORU), src/benthic/data/*, pyproject.toml.

ADIMLAR
1) world.py: sentetik dünya (spec §2) + T4.5. Gauss rastgele alanını FFT ile üret; korelasyon uzunluğunun tanımını
   (kovaryans formülü) kodda ve raporda yaz.
2) vehicle.py: hareket, bütçe, gözlem geometrisi (spec §3) + T4.2, T4.3, T4.7. T4.3'ün beklenen hücre kümelerini
   ELLE çiz/hesapla; kodun çıktısını kopyalama.
3) reference_model.py: BootstrapLogistic (spec §6). Eksik sınıfta K sütun.
4) strategies.py: beş strateji (spec §4) + T4.1, T4.6. Ortak aday kümesi ve fayda tanımı herkes için aynı;
   lawnmower dışında hiçbir strateji gerçek etiketi görmez (yalnızca belief). Bunu bir testle güvenceye al
   (ör. gerçek etiketleri karıştırınca entropy_greedy'nin ilk kararı değişmez).
5) loop.py: döngü, değerlendirme ve çıktılar (spec §5) + T4.4, T4.8. Tüm stratejiler aynı tohumla aynı başlangıç
   transektini paylaşır. Kaldığı yerden devam: var olan curve.csv varsa koşuyu atla.
6) scripts/ipp_synthetic_demo.py + viz/ipp.py (spec §8). Şekilde "synthetic world" yazsın.

KISITLAR
- CPU yeterli; GPU kullanma. Tahmin partili (tüm hücreler × S örnek bellekte sorun olmasın).
- Sihirli sayı yok: step_m, n_candidates, budget_m, refit_every_m, replan_m, goal_block_m, goal_len_m, lane_spacing_m,
  init_transect_m, obs_radius_m, S hepsi configs/ipp_synthetic.yaml'da.
- Stratejileri karşılaştırıp "X daha iyi" diye sonuç çıkarma; bu M5'in işi (10+ tohum, Wilcoxon). Demoda yalnızca eğrileri göster.

KABUL
- `uv run ruff check .` temiz, `uv run pytest -q` yeşil ve toplam < 2 dk (süreyi yaz).
- Rapor: T4.1–T4.8 tablosu, demo şekli yolu, demo toplam süresi, strateji başına bir koşunun ortalama süresi ve
  yeniden eğitim sayısı, config değerleri, bilinen sınırlılıklar (dönüş dinamiği yok, gözlem gürültüsü varsayılan 0 vb.).
```
