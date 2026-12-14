# M5d — Önem ağırlıklı görev içi yeniden kalibrasyon (T_IW), çevrim dışı yeniden oynatma

Durum: KESİN (2026-12-14). Taslak `7fc6acf` (2026-12-13), M5b bitmeden yazıldı. Kesinleştirme M5b'nin son verisi görüldükten
**sonra** yapıldı; değişiklikler §8'de. Yönlü beklentiler (§4) taslaktaki haliyle bırakıldı ve artık kör değildir (§8).
M6 koşusu bittikten sonra koşulur (CPU paylaşılmaz).

## 1. Soru
M5b'deki T_cv, planlayıcının seçtiği (rastgele olmayan) hücrelerden hesaplanıyor. Bu hücreler pencerenin tamamını temsil
etmediği için T_cv yanlı olabilir. **Soru:** iz ile pencere arasındaki öznitelik dağılımı farkını önem ağırlıklarıyla
düzeltmek (IWCV; Sugiyama vd. 2007, TransCal; Wang vd. 2020) T_or'a daha yakın bir sıcaklık verir mi?

Ön veri (2026-12-13, M5b CV koşusundan 231 koşu, kısmi, yalnızca motivasyon için): 1000 m sonrası satırlarda
medyan log2(T_cv/T_or) = −0.1 ile −0.2 (greedy ve lawnmower), 0.0 (thesis_hybrid). T_cv > T_or oranı %30–46.
Yani beklenenin tersine T_cv hafif **düşük** çıkıyor. Bu satırlar atlanan (recal_skipped) noktaları da içeriyor;
sonuç M5b tamamlanınca yeniden hesaplanacak.

**Son veri (2026-12-14, M5b tamam, yalnızca yeniden kalibrasyon noktaları: dist ∈ {1000, 2000, …}, atlananlar hariç):** pencere
ortalaması log2(T_cv/T_or) medyanı entropy −0.25 (15/20 pencere negatif, Wilcoxon p = 0.001), BALD −0.07 (15/19, p = 0.03),
lawnmower −0.03 (12/20, p = 0.35), thesis_hybrid +0.02 (8/20, p = 0.28). Sapma greedy planlayıcılarda var, kaplamada yok.

## 2. Tasarım: yeniden oynatma (yeni görev yok)
- Girdi: M5b `CV` koşusunun `trajectory.npz` dosyaları (`waypoints`, `observed_mask`, `observed_labels`) ve `config.yaml`.
- Her koşu için: waypoint'ler simülatörün algılama modeliyle yeniden yürütülür, her hücrenin **ilk gözlenme mesafesi**
  elde edilir. Bu, `observed_mask` ile birebir aynı olmalıdır (T5d.1).
- Her yeniden kalibrasyon noktasında (1000, 2000, …, B):
  1. O ana kadar gözlenen hücreler ve etiketleri alınır.
  2. M5b §4.1'deki 250 m bölüt / K=3 katman bölmesi ve katman başına yeniden eğitim **aynen** uygulanır
     (aynı hiperparametre ve tohum). Tutulan tahminler (S örnek) saklanır.
  3. **T_cv**: ağırlıksız ortalama-olasılık NLL'i, `t_grid` üzerinde. Kayıtlı `t_cv` ile karşılaştırılır (T5d.2).
  4. **Alan sınıflandırıcısı**: 17 öznitelik (standartlaştırılmış), etiket 1 = gözlenen hücre, 0 = penceredeki tüm geçerli
     hücreler. L2 lojistik regresyon (C=1.0). Gözlenen hücre x için yoğunluk oranı
     w(x) = [p(pencere|x) / p(iz|x)] × (n_iz / n_pencere). `auc_domain` (5 katlı) kaydedilir. Ağırlıklar ortalaması 1 olacak şekilde normalleştirilir ve 99. yüzdelikte kırpılır.
  5. **T_IW**: tutulan tahminlerde w-ağırlıklı ortalama-olasılık NLL'ini en aza indiren `t_grid` değeri.
  6. **T_IW-seg** (otokorelasyon için): ağırlıklar 250 m bölüt içinde ortalanır (bölüt başına tek ağırlık).
  7. **T_or**: kayıtlı `t_oracle` (yeniden hesaplanmaz; T5d.3'te bir alt kümede yeniden üretilir).
  8. Etkili örneklem büyüklüğü ESS = (Σw)²/Σw² kaydedilir.
- Atlanma kuralı M5b ile aynı (< 20 gözlem ya da eksik sınıf → T değişmez, `skipped=1`).
- **(Ek, 2026-12-13, sonuçlardan önce) Sızıntı ve aktarım tanıları** — Aile D'ye girmez, keşifsel:
  9. **T_cv-blok**: aynı NLL ölçütü, ancak katmanlar iz boyunca **bitişik** üç parça (her biri gözlemlerin ~1/3'ü) ve her
     tutulan parçanın iki ucundan 250 m tampon atılarak. T_cv − T_cv-blok farkı, 250 m iç içe katmanların sızıntısının ölçüsü.
  10. **T_full-refit**: tutulan tahminler yerine, tam modelle (tüm gözlemler) ve tutulan hücrelerde yeniden tahmin; yalnızca
     sapma yönünü görmek için (iyimser, raporda öyle işaretlenir). T_cv − T_full-refit farkı "katman modelleri daha az emin" etkisi.
  11. **T_IW-var**: alan sınıflandırıcısına 18. girdi olarak hücrenin gizil varyans ortalaması (Σ_l Var_l) eklenir.
     Gerekçe: sıcaklığın örnekler üzerindeki etkisi yaklaşık √(T²+λ²σ²)'ye bağlıdır (GPML Denk. 3.80), dolayısıyla yalnızca
     özniteliklere göre ağırlıklama, iz yakını ile uzak hücreler arasındaki varyans farkını düzeltemez.

Kapsam: 20 pencere × 3 tohum × {entropy_greedy, bald_greedy, thesis_hybrid} × b8000 ve lawnmower × {4000, 5500, 8000}
= 360 koşu. Yeniden kalibrasyon noktaları dist ∈ {1000, 2000, …, B}; T_or o noktadaki curve satırının `t_oracle` değeridir.
Lawnmower, iz–pencere farkının en küçük olduğu kontrol koşuludur.

## 3. Çıktılar
`results/m5d/recal_points.csv`, nokta başına bir satır:
`block, window, strategy, budget_m, seed, dist_m, n_obs, skipped, t_cv, t_cv_logged, t_iw, t_iw_seg, t_or, ess, auc_domain,
nll_map_T1, nll_map_cv, nll_map_iw, nll_map_iwseg, nll_map_or, t_cv_block, t_full_refit, t_iw_var`
(`nll_map_*`: o anki T=1 örneklerinden, pencerenin tüm geçerli hücrelerinde ilgili T ile NLL.)

## 4. Analiz (ön kayıtlı)
- Birincil ölçüt: pencere başına (tohum ve noktalar üzerinden ortalama) |log2 T_x − log2 T_or|.
- **Aile D (6 test):** her uyarlanabilir strateji için IW−CV ve IWseg−CV farkı, birincil ölçütte. Eşleştirilmiş, n=20 pencere,
  tam Wilcoxon (zsplit), Holm. Etki büyüklüğü farkların medyanı; pencere düzeyinde bootstrap ile **medyanın** %95 GA'sı (10 000, tohum 42).
- İkincil: `nll_map_iw − nll_map_cv` (aynı test, Holm'a girmez); `auc_domain` ve ESS dağılımı strateji başına.
- Yorum kuralı: ESS medyanı < 30 olan stratejide T_IW sonucu "güvenilmez" olarak raporlanır.
- **Ön kayıtlı yönlü beklentiler (2026-12-13, M5d çalıştırılmadan önce):**
  - H-D1: Lawnmower'da T_IW, CV'nin |log2| sapmasının **yarısından azını** kapatır (sapmanın çoğu aktif seçimden gelmiyor).
  - H-D2: |log2 T_cv-blok − log2 T_or| < |log2 T_cv − log2 T_or| en az 3/4 stratejide (sızıntı sapmaya katkıda bulunur).
  - H-D3: T_IW-var, T_IW'den T_or'a daha yakındır en az 2/3 uyarlanabilir stratejide.
  Bunlar keşifseldir, Holm'a girmez; doğrulanıp doğrulanmadıkları olduğu gibi raporlanır.

## 5. Testler
- **T5d.1**: yeniden oynatılan gözlem maskesi `observed_mask` ile bit düzeyinde aynı (5 koşu).
- **T5d.2**: yeniden hesaplanan T_cv kayıtlı `t_cv` ile aynı (atlanmayan noktalar, 5 koşu). Farklıysa DUR.
- **T5d.3**: T_or 2 koşuda yeniden üretilir, kayıtlı değerle aynı.
- **T5d.4**: sentetik kaydırma: gözlenen hücreler tek bir öznitelik eşiğinin üstünden seçilir, gerçek T*=2. T_IW, T_cv'den
  T*'a daha yakın.
- **T5d.5**: w ≡ 1 iken T_IW = T_cv.

## 6. Bütçe ve süre
Katman başına yeniden eğitim M5b CV ile aynı maliyette; 360 koşu × en çok 8 nokta × 3 katman (+ T_cv-blok ve T_full-refit).
EST 4–5 saat (9 süreç, torch_threads 2). Pilot: 5 koşu; tahmin > 10 saat ise T_cv-blok ve T_full-refit çıkarılır, SAPMA yazılır.
Planlayıcı yeniden çalışmaz.

## 7. Bilinen sınırlar
- T_IW yalnızca öznitelik kayması (kovaryat kayması) varsayımını düzeltir; etiket koşullu kaymayı düzeltmez.
- Planlayıcı deterministik olduğundan seçim olasılığı q bilinmez; LURE/Active Testing tipi tarafsız düzeltme uygulanamaz.
- Yeniden oynatmada T_IW planlamaya geri beslenmez; yörünge T_cv ile üretilmiştir. Bu bir **tahmin** karşılaştırmasıdır,
  bir planlama karşılaştırması değildir.

## 8. Taslaktan (7fc6acf) sonra yapılan değişiklikler (2026-12-14, M5b son verisi görüldükten sonra)
Aile D'nin testleri, birincil ölçüt ve yorum kuralı değişmedi.
1. Durum, koşu sırası (M6'dan sonra) ve §1'e son veri eklendi.
2. Koşu sayısı açıkça 360; yeniden kalibrasyon noktaları ve T_or satırı tanımlandı (taslakta örtük).
3. GA tanımı medyanın GA'sı olarak netleştirildi (M5b denetiminde görülen belirsizlik nedeniyle).
4. Süre tahmini ve pilot DUR kuralı eklendi.
5. **H-D1–H-D3 değiştirilmedi** ve artık kör değil: son veri lawnmower'da anlamlı bir sapma göstermiyor, bu da H-D1'in
   öncülünü ("sapmanın çoğu aktif seçimden gelmiyor") zayıflatıyor. Raporda bu beklentiler "son veri görüldükten sonra
   değiştirilmeden bırakıldı" notuyla, doğrulanıp doğrulanmadıklarına bakılmaksızın verilecek.
