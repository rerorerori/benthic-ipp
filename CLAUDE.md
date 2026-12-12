# benthic-ipp — Ajan Kuralları

> Bu dosya `AGENTS.md` ile **birebir aynıdır**. Birini değiştiren diğerini de aynı commit'te günceller.

## 1. Proje amacı

Geniş alan akustik verisinden (multibeam batimetri + backscatter) **belirsizliği kalibre edilmiş olasılıksal habitat haritası**
üretmek ve bu belirsizliği kullanarak bir AUV'nin **bir sonraki örneği nereden alacağını planlamak** (informative path planning, IPP).

Zincir: `akustik raster → öznitelik (el yapımı + öz-denetimli) → olasılıksal sınıflandırıcı (GP / ensemble) → belirsizlik haritası → AUV örnekleme planlayıcısı → güncellenen harita`.

Bu, Emre'nin yüksek lisans tezinin (çok AUV'li alan kapsama, entropi güdümlü planlayıcı ile şerit taramanın karşılaştırılması)
öğrenilmiş harita tarafına genişletilmesidir. Hedef: 4 hafta içinde GitHub'a konacak, **küçük ama dürüst ve tekrarlanabilir** bir çalışma.
Esin kaynağı: Shields, Pizarro & Williams, *Towards Adaptive Benthic Habitat Mapping*, ICRA 2020 (arXiv:2006.11453).

Öncelik sırası: **doğruluk ve tekrarlanabilirlik > kapsam > hız > görsellik.** Yarım kalmış büyük iş yerine bitmiş küçük iş.

## 2. Klasör düzeni

```
benthic-ipp/
├── AGENTS.md / CLAUDE.md    ← bu dosya (içerik aynı)
├── README.md                ← İngilizce, GitHub vitrini (M6'da yazılır)
├── pyproject.toml           ← bağımlılıklar (uv)
├── configs/*.yaml           ← her deney bir config; kodda sabit deney parametresi yok
├── src/benthic/
│   ├── data/                ← indirme, hizalama, karo (tile), bölme
│   ├── features/            ← el yapımı terrain öznitelikleri, SSL kodlayıcı
│   ├── models/              ← olasılıksal sınıflandırıcılar, kalibrasyon metrikleri
│   ├── ipp/                 ← AUV benzetimi, örnekleme stratejileri
│   └── viz/                 ← şekiller
├── scripts/                 ← komut satırı giriş noktaları (ince; mantık src/'de)
├── tests/                   ← pytest
├── docs/
│   ├── ROADMAP.md           ← modül sırası, durum, sahip ajan
│   ├── specs/NN-*.md        ← modül spesifikasyonları ve kabul ölçütleri
│   ├── prompts/antigravity/ ← Antigravity görev promptları
│   └── reports/             ← her görevin raporu
├── data/                    ← GIT DIŞI (.gitignore). raw/ (indirilen), processed/ (hizalanmış)
└── results/                 ← GIT DIŞI. Deney çıktıları; yalnızca results/figures/ seçilmiş PNG/PDF'ler git'e girer
```

## 3. Ortam

- Windows 11, Python **3.11** (uv ile proje içi `.venv`). Sistem Python'una paket kurulmaz.
- GPU: RTX 5060 Laptop (8 GB, Blackwell). PyTorch CUDA 12.8 tekerleği (`cu128`) gerekir. Kod **CPU'da da** çalışmalı;
  testler CPU'da ve < 2 dk'da biter.
- Ana kütüphaneler: numpy, scipy, rasterio, pyproj, scikit-learn, torch, gpytorch, matplotlib, pyyaml, pytest.
  Yeni bağımlılık eklemek için önce spec'te gerekçe yazılır.
- Komutlar (repo kökünden):
  ```
  uv sync
  uv run pytest -q
  uv run python scripts/<betik>.py --config configs/<deney>.yaml
  ```

## 4. Veri kuralları

- **İndirme yalnızca Emre onayıyla.** Ajan önce `docs/reports/` altına bir indirme listesi yazar (URL, dosya, boyut, lisans), Emre onaylar, sonra indirilir.
- Ham veri `data/raw/` altında **değiştirilmez**. Her dönüşüm `data/processed/` altına yeni dosya yazar.
- Her veri kaynağının lisansı ve atıf metni `docs/specs/01-data.md` "Kaynaklar" tablosunda tutulur.
- Koordinatlar: ham raster kendi CRS'inde kalır; tüm katmanlar **tek bir hedef ızgaraya** (UTM, metre) hizalanır.
  Hedef CRS ve çözünürlük config'tedir. Açılar rad, uzunluk m.
- **Sızıntı yasağı:** eğitim/test bölmesi **mekânsal bloklarla** yapılır (rastgele piksel bölme yasak).
  Bir bloğun pikselleri yalnızca bir kümede olur. IPP deneyinde test alanı, öznitelik kodlayıcının eğitildiği alanla aynı olabilir
  (SSL etiketsizdir) ama sınıflandırıcı yalnızca AUV'nin topladığı etiketlerle eğitilir.

## 5. Kod stili

- Tip ipuçları zorunlu, `ruff` temiz. Fonksiyonlar mümkün olduğunca saf: girdi → çıktı, global durum yok.
- Her rastgelelik `numpy.random.Generator` / `torch.Generator` ile, tohum config'ten gelir. Aynı tohum = aynı sonuç (test edilir).
- Sihirli sayı yok: sabitler config'te ya da adı konmuş sabit olarak, birimiyle.
- Her yöntemin üstünde kaynak yorumu: `# Shields et al. 2020, Sec. III-B` gibi.
- Uzun işler (SSL eğitimi, IPP koşuları) ara çıktı yazar ve kaldığı yerden devam edebilir.

## 6. Test ve doğrulama

- Her modülün kabul ölçütleri `docs/specs/` altındadır. "Çalışıyor gibi görünüyor" kabul değildir; sayı ve şekille gösterilir.
- Birim testleri sentetik küçük verilerle çalışır (gerçek veri gerektirmez). Gerçek veri gerektiren kontroller `@pytest.mark.data` ile işaretlenir.
- Metrikler: doğruluk, makro F1, **NLL, Brier, ECE** (kalibrasyon), güvenilirlik diyagramı. Belirsizlik iddiası kalibrasyon metriği olmadan yapılmaz.
- Karşılaştırmalar en az **10 tohumla**, ortalama ± std ve eşleştirilmiş test (Wilcoxon) ile raporlanır.

## 7. Çalışma akışı

1. Görev, `docs/ROADMAP.md`'deki **tek bir modüldür**. Birden fazla modüle dokunan iş kabul edilmez.
2. İlgili spec okunur. Spec belirsizse ajan **durur ve raporda sorar**; kendi kafasına göre kapsam genişletmez.
3. Her ajan kendi branch'inde çalışır: `antigravity/<görev>` veya `claude/<görev>`. `main`'e yalnızca Emre onayıyla girilir.
4. İş bitince rapor `docs/reports/<branch-adı>.md`'ye yazılır (format: AG-00).
5. Claude Code (planlayıcı/denetçi) raporu değil **kodu ve çıktıyı** denetler: testleri koşar, sayıları yeniden üretir.

## 8. Yasaklar

- Test verisini eğitimde kullanmak, test sonucuna bakarak hiperparametre seçmek (doğrulama kümesi ayrı).
- Sonuç uydurmak, sentetik veriyi gerçek veri gibi raporlamak, başarısız koşuyu raporlamamak.
- Kodu başka depodan kopyalamak (yöntem ve denklem alınabilir, kaynak gösterilir). Lisans: proje MIT.
- Kullanıcı onayı olmadan veri indirmek, dosya silmek/taşımak, `git push`, `git commit --amend`, `git reset`, `git rebase`.
- Testi geçirmek için toleransı gevşetmek. Gerekirse gerekçesi raporda yazılır, Emre karar verir.
- "Tüm projeyi yaz" türünde geniş iş. Kapsam dışı bir şey gerekiyorsa durulur ve sorulur.
