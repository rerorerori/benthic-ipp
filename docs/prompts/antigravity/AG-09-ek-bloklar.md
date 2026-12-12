# AG-09 — Ek USGS blokları: keşif, onay, indirme ve işleme (M1c)

> Önce `AG-00-ortak.md` bloğunu yapıştır.
> **İki aşamalıdır.** Aşama A veri indirmez ve AG-08 (M5) ile paralel, **ayrı bir worktree'de** çalışabilir.
> Aşama B yalnızca Emre'nin sohbette açık onayından sonra başlar; CPU yoğun olduğu için M5 tam deneyi bittikten sonra çalıştırılması önerilir.

```text
GÖREV: Projeye 2 yeni USGS California State Waters bloğu eklemek (M1c). Branch: antigravity/m1c-extra-blocks
Çalışma yeri: AYRI worktree. Ana klasörde (C:\Users\reror\Desktop\benthic-ipp) başka bir ajan (AG-08) çalışıyor; ona DOKUNMA.
  git -C C:\Users\reror\Desktop\benthic-ipp worktree add ..\benthic-ipp-m1c -b antigravity/m1c-extra-blocks main
  cd C:\Users\reror\Desktop\benthic-ipp-m1c ; uv sync
Önce oku: AGENTS.md, docs/specs/01-data.md, docs/reports/antigravity-m1a-data-survey.md (aday bloklar §2),
docs/reports/antigravity-m1b-*.md, configs/data_manifest.yaml, configs/label_map.yaml, configs/data.yaml, scripts/download.py, scripts/prepare_data.py.

AMAÇ
(1) Bölgeler arası genelleme için daha çok farklı deniz tabanı, (2) M5'te istatistik gücü için daha çok görev penceresi,
(3) bağımsız doğrulama için daha çok video gözlem noktası. Mevcut iki blok (Half Moon Bay, Bodega Head) DEĞİŞMEZ.

=== AŞAMA A — Keşif (VERİ İNDİRME YOK; yalnızca HTML/XML okuma ve HTTP HEAD) ===
Adaylar: Offshore of Santa Cruz, Offshore of Monterey, Offshore of Pigeon Point, Offshore of San Gregorio, Offshore of Scott Creek,
Offshore of Pacifica, Offshore of Point Reyes (katalog: https://pubs.usgs.gov/ds/781/ veya cmgds.marine.usgs.gov/data/csmp/).
UTM Zone 11 blokları (Santa Barbara, Refugio vb.) KAPSAM DIŞI (hedef ızgara EPSG:32610).

Her aday için tabloya yaz (her satırda DOĞRULANDI / DOĞRULANAMADI):
- Katmanlar ve HTTP HEAD boyutları: batimetri, backscatter dosyaları (kaç sensör, değer aralığı), SeafloorCharacter, Habitat.
- SeafloorCharacter SUBSTRATE kodlarının ANLAMI (metadata XML'den aynen). Kodlar HMB ile aynı mı (1 ince sediment, 2 karışık, 3 kaya-pürüzlü,
  4 orta-kaba sediment)? Farklı veya ek kod (ör. 5 insan yapımı) var mı? VALUE çözümlemesi (VALUE % 10) geçerli mi?
- CRS (her katman) ve UTM zonu.
- Sınıf alan oranları (yayın tablosundan; yoksa DOĞRULANAMADI).
- Video gözlemleri: DS 781 video_observations dizininde bu bloğu kapsayan seyir dosyası/dosyaları (dosya adı, URL, boyut) ve tahmini nokta sayısı.
  Mevcut dosyalar: f307nc (HMB), l908nc (Bodega Head) — yeni bloklar bu dosyalar içinde de olabilir; kapsamı bbox ile kontrol et (HEAD + metadata).
- Mevcut iki bloğa coğrafi uzaklık ve örtüşme (HMB ile örtüşen veya bitişik blok, bölge-dışı test için zayıf adaydır; raporda belirt).

Seçim ölçütleri (bu sırayla):
1. SUBSTRATE 1–4 anlamları HMB ile aynı (ek kodlar ignore'a eşlenebilir; anlamı farklı kod 4 → aday elenir).
2. UTM Zone 10, blok başına < 2 GB.
3. Bloğu kapsayan video gözlemi var (≥ 100 nokta tercih).
4. Kaya (kod 3) ve karışık (kod 2) sınıflarının her biri ≥ %5.
5. HMB ve Bodega Head'den coğrafi olarak ayrık; iki yeni blok birbirinden de ayrık.
6. Daha az backscatter sensörü (dikiş riski) tercih.

Aşama A çıktısı: docs/reports/antigravity-m1c-survey.md (aday tablosu + önerilen 2 blok + gerekçe + tam indirme listesi: URL, dosya adı, HEAD boyutu)
ve configs/data_manifest.yaml'a EKLENECEK blok girdilerinin TASLAĞI (dosyaya yazma; rapora YAML bloğu olarak koy).
Sonra DUR. Sohbete kısa özet yaz ve şu soruyu sor: "Şu N dosyayı (toplam X MiB) indirmemi onaylıyor musun?"
Emre açıkça onaylamadan Aşama B'ye GEÇME.

=== AŞAMA B — İndirme ve işleme (yalnızca Emre onayından sonra) ===
1) configs/data_manifest.yaml'a onaylanan blokları ekle (role: "extra"; mevcut iki bloğun girdilerine dokunma).
2) Etiket eşleme: kodlar HMB ile aynıysa label_map değişmez. Ek kod varsa (ör. 5 insan yapımı) label_map.yaml'a
   blok bazlı, MİNİMAL bir geçersiz kılma ekle (ör. `block_overrides: {<blok>: {ignore_substrate: [5]}}`), src/benthic/data/ içinde
   yalnızca bunu okuyan değişikliği yap ve test et. Mevcut blokların çıktısı birebir aynı kalmalı (T1c.3).
3) Mevcut betiklerle: scripts/download.py → scripts/prepare_data.py → scripts/make_features.py (yalnızca yeni bloklar).
   Yeni kod yazma; betikler yeni bloğu desteklemiyorsa önce DUR ve AÇIK SORU yaz.
4) Kontroller ve rapor (docs/reports/antigravity-m1c-extra-blocks.md):
   - Her yeni blok için: alan (km²), sınıf oranları, geçerli hücre oranı, backscatter normalizasyon istatistikleri (medyan ≈ 0, IQR ≈ 1),
     bs_source dağılımı, video noktası sayısı ve video–harita uyumu (3 sınıf ve kaya/değil; M1b'deki gibi karışıklık matrisi).
   - M5 pencere fizibilitesi: 1 km × 1 km, geçerli ≥ 0.90, her sınıf ≥ 0.05 ölçütüyle çakışmayan pencere sayısı (yalnızca say; windows.csv'ye yazma).
   - M2a doğrusal sonda (LogisticBaseline, HMB train ile eğitilmiş, val ile C seçimi; M2a betiğinin aynısı) yeni bloklarda: acc, makro F1, NLL, ECE,
     "tüm öznitelikler" ve "yalnızca batimetri". Yorum yok, tablo ver.

TESTLER (tests/test_m1c_*.py)
- T1c.1 Manifest: yeni girdiler şemaya uygun, URL'ler benzersiz, mevcut blok girdileri değişmemiş (dosya karşılaştırması).
- T1c.2 Etiket geçersiz kılma (varsa): küçük sentetik VALUE rasterinde ignore_substrate kodları 255 olur, diğerleri eski eşlemeyle aynı (elle hesaplanmış beklenti).
- T1c.3 Geriye dönük uyumluluk (@pytest.mark.data): HMB ve Bodega Head label.tif yeniden üretildiğinde mevcut dosyayla piksel piksel aynı.
- T1c.4 (@pytest.mark.data): yeni bloklarda features.tif bant adları meta ile aynı; label.tif değer kümesi ⊆ {0,1,2,255}; ızgara EPSG:32610, 5 m.

DOKUNABİLECEĞİN DOSYALAR
- configs/data_manifest.yaml (yalnızca ekleme), configs/label_map.yaml (yalnızca block_overrides gerekirse)
- src/benthic/data/* içinde yalnızca block_overrides okuması (gerekirse)
- tests/test_m1c_*.py, docs/reports/antigravity-m1c-*.md, docs/specs/01-data.md (sonuna "M1c" bölümü: eklenen bloklar ve kararlar)
DOKUNMA: src/benthic/features/*, models/*, ipp/*, experiments/*, configs/m5.yaml, data/processed altındaki mevcut iki bloğun dosyaları.

KISITLAR
- Onaysız indirme YOK. İndirme yalnızca manifestteki onaylı URL'lerden; boyut HEAD ile doğrulanır.
- Sayı uydurma yok; doğrulanamayanı DOĞRULANAMADI yaz.
- data/ ve results/ git'e girmez (.gitignore). Ağır CPU işi M5 koşusuyla aynı anda yapılacaksa raporda süreleri belirt.

KABUL: ruff temiz; pytest -q yeşil; pytest -m data -q yeşil; iki rapor AG-00 formatında; Aşama A sonunda onay sorusu sorulmuş.
```
