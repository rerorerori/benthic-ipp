# AG-02 — Veri keşfi ve indirme listesi (M1a) — İNDİRME YOK

> Önce `AG-00-ortak.md` bloğunu yapıştır.

```text
GÖREV: docs/specs/01-data.md §1–2. Branch: antigravity/m1a-data-survey
Taban: main. AG-01 ile paralel çalışabilir (farklı dosyalar).

AMAÇ
Hangi açık veriyi kullanacağımıza karar vermek için kanıta dayalı bir envanter. Kod yazmıyorsun, veri indirmiyorsun;
web sayfalarını ve metadata (XML/HTML) dosyalarını okuyup doğruluyorsun. Bu raporun her satırı sonraki 3 haftanın
temeli; tahmin etme, okuduğun sayfadan aktar ve URL'sini ver.

DOKUNABİLECEĞİN DOSYALAR
- docs/reports/antigravity-m1a-data-survey.md
- configs/label_map.yaml (taslak), configs/data_manifest.yaml (taslak, yalnızca URL/boyut/hash listesi)

ADIMLAR
1) USGS California State Waters Map Series / CSMP: blok sayfalarını bul (ör. "Offshore of Santa Barbara",
   "Offshore of Monterey" vb.). Her aday blok için spec §2.1 tablosunu doldur. Özellikle şunları DOĞRULA:
   - Batimetri ve backscatter GeoTIFF olarak indirilebilir mi? Çözünürlük (m), CRS, boyut.
   - Habitat/substrat etiketi hangi biçimde: raster mi, shapefile mı? Sınıf adları ve kodları (metadata'dan aynen aktar).
   - Lisans/kullanım koşulu ve önerilen atıf metni (metadata'dan aynen).
   En az 4 blok değerlendir. Her bilginin yanında kaynak URL olsun.
2) Spec §2.2 ölçütlerine göre 2 blok öner (geliştirme + test). Sınıf alan oranlarını metadata'da varsa ver;
   yoksa "doğrulanamadı, M1b'de ölçülecek" yaz.
3) Spec §2.3 indirme listesini configs/data_manifest.yaml taslağına yaz:
   - blocks: [{name, role: dev|test, files: [{url, filename, layer: bathy|backscatter|label, size_mb, sha256 (yoksa null)}]}]
   Toplam boyutu rapora yaz. Sınır: blok başına < 2 GB. Aşıyorsa daha küçük alt ürün/karo ara.
4) Spec §2.4: iki bloğun sınıflarını ortak şemaya eşleyen configs/label_map.yaml taslağı. Belirsiz eşlemeleri raporda listele.
5) Yedek kaynaklar (NOAA NCEI multibeam + substrat haritaları; IMOS AUV Sirius Tasmania 2008 + Geoscience Australia
   multibeam): her biri için 3-5 satırlık değerlendirme (erişim, lisans, etiket var mı, boyut).
6) Spec 01'in "Kaynaklar" tablosuna eklenmesi gereken satırları raporda ver (spec'i kendin değiştirme).

KABUL
- Rapor, her iddia için URL içeriyor; tahmin ile doğrulanmış bilgi ayrılmış ("DOĞRULANDI" / "DOĞRULANAMADI").
- data_manifest.yaml geçerli YAML, her dosyanın URL'si ve boyutu var. HİÇBİR DOSYA İNDİRİLMEDİ (data/ klasörü oluşmadı).
- Emre'nin onaylaması için raporun başında 5 satırlık karar özeti: önerilen bloklar, toplam indirme boyutu, sınıf şeması, riskler.
```
