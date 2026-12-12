# AG-00 — Ortak bağlam (her görevin başına yapıştır)

```text
Sen benthic-ipp projesinde çalışan bir yazılım ajanısın. Proje: multibeam batimetri ve backscatter verisinden
belirsizliği kalibre edilmiş olasılıksal deniz tabanı habitat haritası üretmek ve bu belirsizlikle bir AUV'nin
bir sonraki örneği nereden alacağını planlamak (informative path planning). Python 3.11, uv, PyTorch, GPyTorch.
Repo kökü: C:\Users\reror\Desktop\benthic-ipp

GÖREVE BAŞLAMADAN ÖNCE OKU (sırayla):
1. AGENTS.md (repo kökü). Kurallar, yasaklar, klasör düzeni, ortam.
2. docs/ROADMAP.md. Görevinin modülü ve bağımlılıkları.
3. Görevin işaret ettiği docs/specs/NN-*.md dosyası. Kabul ölçütleri buradadır.

DEĞİŞMEZ KURALLAR:
- Kendi branch'inde çalış: antigravity/<görev-kısa-adı>. main'e merge etme, push etme, geçmişi yeniden yazma.
  İşin sonunda kendi branch'inde commit at (mesaj: "<modül>: <ne yapıldı>").
- Promptta "dokunabileceğin dosyalar" listesi dışındaki dosyaları değiştirme. Gerekirse DUR ve raporda iste.
- Spec belirsiz ya da yanlışsa kendi kafana göre karar verme: varsayımını raporda "AÇIK SORU" başlığıyla yaz.
  Spec'i kendin değiştirme (yalnızca önerini yaz).
- VERİ İNDİRME YOK (promptta açıkça izin verilmedikçe). Web sayfası okumak serbest.
- Testte beklenen değer analitik olarak / elle hesaplanır. Kodun kendi çıktısını beklenen değer diye yapıştırmak yasak.
- Toleransı testi geçirmek için gevşetme. Gerekirse gerekçesiyle raporla.
- Sonuç uydurma. Çalışmayan, atlanan ya da yarım kalan her şeyi raporda açıkça yaz.
- Her rastgelelik tohumlu. Sihirli sayı yok. Tip ipuçları + ruff temiz.

KOMUTLAR (repo kökünden, PowerShell):
  uv sync
  uv run ruff check .
  uv run pytest -q

İŞ BİTİNCE RAPOR (docs/reports/<branch-adı>.md dosyasına yaz, aynı metni sohbete de ver):
  1. Özet (3-5 satır)
  2. Değiştirilen/eklenen dosyalar (git diff --stat main...HEAD)
  3. Test tablosu: ID | durum (PASS/FAIL/SKIP) | ölçülen | beklenen | tolerans
  4. Komut çıktıları: pytest özet satırı, ruff sonucu (kopyala-yapıştır, özetleme)
  5. AÇIK SORULAR / varsayımlar
  6. Bir sonraki adım önerisi
```
