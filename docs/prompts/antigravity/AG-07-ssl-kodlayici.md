# AG-07 — Öz-denetimli kodlayıcı ve öznitelik değerlendirmesi (M2b)

> Önce `AG-00-ortak.md` bloğunu yapıştır.

```text
GÖREV: docs/specs/02-features.md, "M2b — Öz-denetimli kodlayıcı" bölümü (§M2b.1–M2b.10). Branch: antigravity/m2b-ssl-encoder
Taban: main (M2a birleştirilmiş olmalı: `git log --oneline -5` içinde "Merge M2a" görünmeli;
data/processed/<blok>/features.tif iki blokta da mevcut olmalı).
VERİ İNDİRME YOK. Gerekli tüm veri data/processed/ altında hazır.

AMAÇ
Etiketsiz batimetri + backscatter parçalarından evrişimli otokodlayıcı (CAE) ile hücre başına 32 boyutlu temsil öğrenmek
ve bunu M2a el yapımı özniteliklerle, önceden sabitlenmiş protokolle (etiket sayısı eğrisi, iki bölge, ≥10 tohum,
Wilcoxon + Holm) dürüstçe karşılaştırmak. SSL'in kazanması beklenmiyor ve gerekmiyor; sonuç neyse o raporlanır.

DOKUNABİLECEĞİN DOSYALAR
- src/benthic/features/ssl/__init__.py ve src/benthic/features/ssl/*.py (yeni alt paket; ör. patches.py, augment.py,
  model.py, train.py, extract.py, evaluate.py)
- scripts/train_ssl.py, scripts/extract_ssl.py, scripts/eval_features.py (ince; mantık src/'de)
- configs/ssl.yaml, configs/eval_features.yaml
- tests/test_ssl_*.py (fixture'ları bu dosyaların içinde tanımla; tests/conftest.py'ye DOKUNMA)
- results/figures/m2b_*.png
- docs/reports/antigravity-m2b-ssl-encoder.md
DOKUNMA: src/benthic/models/* (M3 sınıflandırıcılarını ve metrics.py'yi yalnızca import et), src/benthic/ipp/*,
src/benthic/data/* (split/tiles fonksiyonlarını yalnızca import et), mevcut src/benthic/features/*.py
(features/__init__.py dahil), configs/features.yaml, configs/models.yaml, docs/specs/*, pyproject.toml / uv.lock
(yeni bağımlılık YOK: torch, scikit-learn, scipy yeterli; UMAP yok).

ADIMLAR
1) Önce testleri yaz (spec §M2b.6, T2b.1–T2b.9), sentetik küçük dizilerle. Beklenen değerleri ELLE/analitik hesapla
   (maskeli kayıp, D4 piksel eşlemesi, 102/103 geçersiz piksel sınırı, c=12/c=13 kenar durumları). Kodun çıktısını
   beklenen değer diye KOPYALAMA.
2) patches.py: merkez kuralı tiles.py ile aynı (half = patch_px // 2). Girdi maskesi isfinite(bathy) & isfinite(bs);
   valid.tif, label.tif, bs_source.tif kodlayıcı tarafında AÇILMAZ (yalnızca değerlendirmede etiket okunur).
   Eğitim adayları: HMB train karo izleri; SSL doğrulama: HMB val karo izleri; HMB test kareleri ve Bodega HİÇ.
   T2b.4 bunu güvenceye alır.
3) model.py + train.py (spec §M2b.3–M2b.4): maskeli kayıp, D4 artırma, tohumlu örnekleme, ckpt_best/ckpt_last,
   kaldığı yerden devam (T2b.9), train_log.csv + meta.json. Varsayılan device: cuda, yoksa CPU (logla).
   Testler CPU'ya zorlanır.
4) Gerçek eğitim: `uv run python scripts/train_ssl.py --config configs/ssl.yaml --set variant=depth_bs`
   ve `--set variant=depth`. HoloOcean ÇALIŞIRKEN BAŞLATMA; Emre'ye sor ya da kontrol et, raporda not et.
   max_epochs seçimini (hedef ≤ 1 saat/varyant GPU) ve en iyi val kaybı/epoch'u rapora yaz.
5) extract.py (spec §M2b.5): iki blok × iki varyant, partili; ssl_<varyant>.tif şekil/CRS/transform features.tif ile aynı.
   Ardından T2b.10'u `uv run pytest -m data -q` ile koş.
6) evaluate.py + eval_features.py (spec §M2b.7): 7 öznitelik seti × {LogisticBaseline, DeepEnsemble} × n ∈ {50, 200,
   1000, tümü} × 10 tohum. Alt örnek tohum başına bir permütasyonun ilk n elemanı ve TÜM SETLERDE AYNI karolar.
   C ızgarası {0.001, 0.01, 0.1, 1, 10, 100, 1000}; ensemble weight_decay için en fazla 3 değer öner ve raporda gerekçelendir.
   Hiperparametre seçimi her n için HMB val'dan tohumlu çekilen min(n, |val|) boyutlu alt kümeyle (n=tümü'de tüm val) yapılır.
   HMB test ve Bodega'yı hiçbir seçimde kullanma. Kaldığı yerden devam.
   Önce §M2b.7.6 yeniden üretim kontrolünü çalıştır (H ve Hb, lojistik, n=tümü, ESKİ C ızgarası {0.001..100} = M2a tablosu);
   tutmazsa DUR ve raporla.
7) Video kontrolü (§M2b.7.4): HMB'de yalnızca test karelerindeki noktalar; 3 sınıflı ve "kaya vs değil" doğruluk.
8) İstatistik (§M2b.7.5): Wilcoxon (scipy) + elle yazılmış Holm; aileler spec'te tanımlı. Şekiller (§M2b.7.7).

KISITLAR
- Spec'teki kesme sırası (§M2b.8) dışında kapsamı daraltma; süre yetmezse kesme sırasına uy ve raporda yaz.
  Kapsamı GENİŞLETME (karşıtsal yöntem, fine-tuning, GP değerlendirmesi, sıcaklık ölçekleme YOK).
- Protokolü sonuçlara bakarak değiştirme (C ızgarası, n değerleri, tohumlar, metrik aileleri sabit).
  Bir şey yanlış görünüyorsa AÇIK SORU yaz, değiştirme.
- Sihirli sayı yok: patch_px, latent_dim, max_invalid_frac, lr, batch_size, max_epochs, patches_per_epoch, n_val_patches,
  infer_batch_size, seeds, n_values, c_grid, wd_grid hepsi config'te.
- data/ ve results/ git'e girmez (results/figures/m2b_*.png hariç, her biri < 1 MB). Checkpoint'ler git'e girmez.
- Sayıları rapora komut çıktısından aynen aktar; yuvarlama yaparsan belirt.

KABUL
- `uv run ruff check .` temiz, `uv run pytest -q` yeşil ve toplam < 2 dk (süreyi yaz), `uv run pytest -m data -q` yeşil.
- Rapor şunları içerir:
  * Raporun başında Emre için 5 satırlık özet: Z vs H ve Zd vs Hb, her bölgede, Holm sonrası ne söylenebilir
    (spec §M2b.7.9 yorum kurallarına harfiyen uy; "fark gösterilemedi" geçerli bir sonuçtur).
  * T2b.1–T2b.10 tablosu (ölçülen / beklenen / tolerans).
  * Eğitim: cihaz, parametre sayısı, relief_scale_m, aday parça sayıları (train/val), epoch sayısı, süre, en iyi val kaybı (iki varyant).
  * Çıkarım: blok × varyant için geçerli hücre sayısı ve süre.
  * Yeniden üretim kontrolü sonucu (§M2b.7.6).
  * Ana tablo: set × model × n × bölge için ACC, makro F1, NLL, Brier, ECE (ortalama ± std); ortak kümeden düşen karo sayıları.
  * İstatistik tablosu (stats.csv özeti: mean_diff, p_raw, p_holm) ve video tablosu (nokta sayılarıyla).
  * Şekil yolları; kesilen işler (varsa); spec §M2b.10 KARARLARINA uyum ve varsa yeni açık sorular.
```
