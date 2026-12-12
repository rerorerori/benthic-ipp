# Literatür taraması: kalibrasyon, belirsizlik-güdümlü örnekleme ve bentik haritalama (2026-12-12)

Claude Code tarafından hazırlandı. Kapsam sınırlı: odaklı web aramaları, sistematik bir derleme değil.
Kaynakların çoğu yalnızca özet düzeyinde okundu; "doğrulandı" denmeyen ayrıntılar kontrol edilmelidir.

## 1. En yakın çalışmalar

| Çalışma | Ne yapıyor | Bizden farkı |
|---|---|---|
| Shields, Pizarro, Williams — *Towards Adaptive Benthic Habitat Mapping*, ICRA 2020 ([arXiv:2006.11453](https://arxiv.org/abs/2006.11453)) | Batimetriden habitat sınıfı tahmin eden Bayesçi sinir ağı; belirsizliği aleatorik/epistemik ayırıyor; epistemik belirsizlikle örnek seçimi rastgeleden ve aleatorikten iyi. Tasmanya AUV verisi. | Yol maliyeti olmadan örnek seçimi (aktif öğrenme); kalibrasyon ölçülmüyor; tek veri seti. |
| Shields, Pizarro, Williams — *Feature Space Exploration for Planning Initial Benthic AUV Surveys*, Field Robotics 2023 ([arXiv:2105.11598](https://arxiv.org/abs/2105.11598)) | İlk (etiketsiz) AUV görevini batimetri öznitelik uzayını çeşitli örnekleyecek şekilde planlıyor; RRT ve MCTS tabanlı planlayıcılar en iyi. | Model belirsizliği değil, öznitelik uzayı kaplaması; görev içi yeniden eğitim yok. |
| Casado-Pérez, Popović ve ark. — *Better Calibrated, Better Planned*, arXiv Kasım 2026, T-RO'ya gönderilmiş ([arXiv:2611.21783](https://arxiv.org/abs/2611.21783)) | Çoklu ASV ile petrol sızıntısı izleme; EDL, MC Dropout, derin topluluk ve GP'yi kapalı döngü IPP'de karşılaştırıyor. Model seçimi son hatanın varyansının %80'ini, planlayıcı %1'ini açıklıyor; derin topluluk hata büyüdükçe daha emin oluyor. | **Regresyon** (sürekli kirlilik alanı), fizik tabanlı benzetim; kalibrasyonu kontrollü biçimde değiştirmiyor (sıcaklık ölçekleme yalnızca kaynakçada). Sınıflandırma ve bentik veri yok. |
| Rückin, Magistri, Stachniss, Popović — UAV anlamsal haritalama için IPP + aktif öğrenme (IROS 2022, [T-RO 2023](https://www.ipb.uni-bonn.de/wp-content/papercite-data/pdf/rueckin2023tro.pdf), yarı-denetimli [arXiv:2312.04402](https://arxiv.org/html/2312.04402v2)) | Bayesçi segmentasyon modelinin belirsizliğiyle UAV yolu planlanıyor; kaplama ve rastgele yürüyüşe göre daha az etiketle aynı başarım. | Hava görüntüsü, görev sonrası etiketleme; kalibrasyonun planlamaya etkisi ayrıca incelenmiyor. |
| Yamada, Prügel-Bennett, Williams, Pizarro, Thornton — *GeoCLR*, Field Robotics 2022 ([arXiv:2108.06421](https://arxiv.org/abs/2108.06421)); Liang ve ark. 2024–2025 ([arXiv:2509.06660](https://arxiv.org/html/2509.06660v1)) | Konum bilgisini öz-denetimli öğrenmede pozitif çift olarak kullanıyor (yakın görüntüler benzer). | Kamera görüntüsü üzerinde; bizim M2b'deki batimetri otokodlayıcısından farklı (konum kullanmıyoruz). |

Aktif öğrenmede kalibrasyon: kanıt karışık. Küçük bir moleküler kıyaslamada her turda sıcaklık ölçekleme BALD'ı belirsizlik sıralaması kötüyken
iyileştirmiş ([Research Square ön baskısı](https://assets-eu.researchsquare.com/files/rs-9310145/v1_covered_5b178f20-1a02-4bca-a537-b615b5b59395.pdf?c=1777021799));
başka küçük çalışmalarda etkisiz. Kalibrasyonun **seçilen noktalara** etkisini sistematik ayıran sağlam bir çalışma bulamadık.

Bentik harita doğrulama: NOAA ve benzeri raporlar bağımsız video/nokta verisiyle doğruluk değerlendirmesi ve sınıf oranı düzeltmesi yapıyor
(ör. [Florida Keys](https://repository.library.noaa.gov/view/noaa/10401/noaa_10401_DS1.pdf), [Georgia Bight](https://www.researchgate.net/publication/250083399)).
**Akustikten türetilmiş referans haritaya karşı yapılan yöntem karşılaştırmalarının sıralamayı ne kadar değiştirdiğini** ölçen bir çalışma bulamadık
(aramamız dar; iddia etmeden önce ayrıca aranmalı).

## 2. Boşluklar ve olası katkılar

1. **Sınıflandırmada, kontrollü kalibrasyon deneyi.** Casado-Pérez ve ark. kalibrasyonun önemli olduğunu regresyonda ve model seçimi üzerinden gösteriyor.
   Bizim yapabileceğimiz: aynı modelin kalibrasyonunu **kontrollü** değiştirmek (sıcaklık T ∈ {0.5, 1, 2} ile yapay aşırı/az güven; görev içi
   yeniden kalibrasyon) ve entropy / BALD / thesis_hybrid planlayıcılarının bundan ne kadar etkilendiğini ölçmek. Soru: "planlayıcının kazancının ne kadarı
   kalibrasyondan geliyor?" Bentik habitat sınıflandırması ve gerçek akustik veriyle.
2. **Model ailesi: EDL eklemek.** Tek ileri geçişli, ucuz; petrol sızıntısı çalışmasında en iyi kalibre model. Sınıflandırma için Dirichlet tabanlı EDL
   (Sensoy ve ark. 2018) GP ve topluluğun yanına eklenebilir. M3 arayüzüne uyar, GPU gerektirmez.
3. **Gözlem gürültüsü.** Gerçek AUV kamera sınıflandırıcısı hatalı; `obs_flip_prob > 0` ile planlayıcıların ve kalibrasyonun gürültüye duyarlılığı.
4. **Referans harita yanlılığı.** Aynı yöntem karşılaştırmasını (a) türetilmiş haritaya, (b) bağımsız video noktalarına karşı yapıp sıralamanın değişip
   değişmediğini göstermek. M2b'de ipucu var (SSL haritaya göre kaybetti, HMB videoda öne geçti). Ayrı kısa bir yöntem notu olabilir.

## 3. Öneri
Ana soru (1) + (2): "Kalibrasyon belirsizlik-güdümlü AUV habitat örneklemesini ne kadar etkiliyor?" — M5 altyapısının üstüne ~1–2 haftalık ek deney.
(3) duyarlılık analizi, (4) tartışma bölümü veya ayrı not. Gerçek görüntüyle kapalı döngü deney doktora önerisine bırakılır.

Yapılmadan önce: Casado-Pérez ve ark.'nın tam metnini okumak (yalnızca özet ve kaynakça tarandı), EDL'in IPP/aktif öğrenmede sınıflandırma için
kullanıldığı başka çalışma var mı diye ek arama.

## 4. Tam metin okuması sonrası (2026-12-12, Emre'nin gönderdiği PDF'ler)

Okunanlar: Casado-Pérez ve ark. 2026 (tam metin), Rückin ve ark. T-RO 2023 ve Shields ve ark. 2020 (ilgili bölümler, anahtar kelime taraması),
Sensoy ve ark. 2018 (künye). NOAA "Guidance for Benthic Habitat Mapping: An Aerial Photographic Approach" (2001) hava fotoğrafı odaklı; akustik
referans yanlılığı konusunda doğrudan bilgi yok. Brown ve ark. 2011 ile Lecours ve ark. 2015 bulunamadı.

**Casado-Pérez ve ark. 2026 — ne yapıyor, ne yapmıyor (doğrulandı):**
- Regresyon (sürekli kirlilik alanı, RMSE/IoU); 2000 benzetilmiş sızıntı; ortak U-Net omurgası **önceden eğitilmiş** (1600 benzetimle), görev içinde
  yeniden eğitim yok. Planlayıcılar belirsizliği min-max ile [0,1]'e ölçekliyor → büyüklük değil yalnızca **sıralama** önemli.
- Bulgular: model son hatanın varyansının %80'ini, planlayıcı %1'ini açıklıyor; aynı modelle yeniden kurulunca yönlendirmenin etkisi küçük
  (%3.9), yalnızca açgözlü planlayıcılarda belirgin (%11–37); derin topluluk planlayıcının kendi topladığı veriye (sızıntı üzerinde yoğunlaşma)
  kayınca hata artarken belirsizliği azalıyor; GP varyansı ölçüme değil konuma bağlı olduğundan filoyu sızıntı yerine boş suya yayıyor.
- Yapmadıkları: **sınıflandırma**; **kontrollü kalibrasyon müdahalesi** (aynı modelin sıcaklığını değiştirmek); **görev içinde sıfırdan öğrenme**
  (yeni saha senaryosu); **şerit tarama / kaplama temel çizgisi** (yalnızca ε-greedy kontrol); gerçek veri.
- Ödünç alınacak yöntem: "yönlendirme ile yeniden kurmayı ayırma" — her stratejinin topladığı gözlemleri aynı modelle yeniden kurmak.

**Rückin ve ark. 2023:** sınıflandırmada (segmentasyon) Bayesçi olmayan tek geçişli ağın entropisinin hatayla zayıf ilişkili olduğunu ve aktif öğrenmeyi
kötüleştirdiğini gösteriyor (kalibrasyon için kaba bir ablasyon: Bayesçi vs değil); ECE raporluyor; şerit benzeri kaplama temel çizgisi var.
Kontrollü sıcaklık müdahalesi yok.

**Shields ve ark. 2020:** "belirsizlik için yer gerçeği yok, doğrulamak zor" diyor; kalibrasyon ölçmüyor; yol maliyetsiz seçici eğitim deneyi.

**Güncellenmiş yenilik değerlendirmesi:**
- "Kalibrasyon planlamayı etkiler" genel iddiası artık yeni değil (regresyonda Casado-Pérez; sınıflandırmada kaba biçimde Rückin).
- Açık kalan ve bizim yapabileceğimiz: **sınıflandırmada, görev içinde sıfırdan öğrenen modellerle, kalibrasyonun kontrollü müdahaleyle ayrıştırılması**
  ve **bütçe eşlemeli şerit taramaya karşı** gerçek bentik akustik veride ölçülmesi. Ayrıca Casado-Pérez'in "planlayıcı %1" bulgusunun
  sınıflandırmada ve görev içi öğrenmede geçerli olup olmadığı.
- Beklenti ayarı: onların sonucu planlayıcı farklarının küçük çıkabileceğini söylüyor. M5'te "fark gösterilemedi" sonucu güçlü bir olasılık;
  bu da bu literatürle tutarlı, raporlanabilir bir sonuç.
