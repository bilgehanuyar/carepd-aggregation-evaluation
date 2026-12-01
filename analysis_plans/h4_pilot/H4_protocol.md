# H4 Deney Protokolü — Heterogeneity-Aware Adaptive Aggregation (HAA)

*Sabitlenme: 14 Ekim 2026. Bu protokol, H4 kodu çalıştırılmadan önce yazıldı ve results/h4_pilot/ klasörüne kaydedildi.*

> **Statü:** Prospektif ön-kayıtlı bir doğrulama **değildir**. Aynı veride (CARE-PD) v1 ve validated_v2 sonuçlarını, özellikle çok kayıtlı yapıdaki birleştirme etkilerini, daha önce gördük. Bu nedenle çalışma **sabit planlı keşifsel deney** olarak raporlanacak. Plan, sonuçlar görüldükten sonra değiştirilmeyecek. Zorunlu teknik düzeltmeler yapılırsa "sapma" olarak tarihli biçimde not edilecek.

## 1. Soru
Aynı katılımcının yürüyüşlerinden gelen tahminleri, **etiketsiz** heterojenlik bilgisine göre adaptif olarak birleştiren bir yöntem (HAA) iki seçenekten daha iyi sonuç verir mi?
- walk düzeyi tahmin (birleştirme yok)
- denek ortalaması (MoCha#1 tarzı)

Bu soru iki farklı değerlendirme yapısında sorulacak:
- **S-multi:** mevcut çok kayıtlı katılımcılar
- **S-single:** katılımcı başına tek etiket birimi seçilerek oluşturulan simülasyon

## 2. Veri ve bölmeler
- validated_v2 örneği: 2951 yürüyüş, 110 katılımcı, 4 kohort. "Trimmed" kayıtlar dışlandı.
- Etiket birimi (unit_doc): PD-GaM = kayıt, BMCLab = katılımcı × ilaç durumu, T-SDU-PD = yürüyüş, 3DGait = yürüyüş.
- **P-SUBJ5:** Katılımcı-bağımsız StratifiedGroupKFold(5), seed 0–4.
- **P-LOCO:** 4 kohort için leave-one-cohort-out.
- Bölme fonksiyonları src/v2/common_v2.py ile **aynı**.

## 3. Temel tahminleyiciler (sabit hiperparametreler, ayarlanmıyor)
Amaç birleştirmeyi test etmek; temel modeller bu yüzden sabit tutuluyor. Büyük GPU modeli eğitilmeyecek; MAGF için mevcut dondurulmuş öznitelikler (data/magf_jm.npz) kullanılacak.

| Kod | Girdi | Model |
|---|---|---|
| B1 speed_LR | hız, kadans, adım uzunluğu, adım frekansı (4) | median impute + z-score + LogisticRegression (C=1.0, class_weight=balanced) |
| B2 bio_HGB | 196 biyomekanik özellik | HistGradientBoosting (depth 3, lr 0.05, 200 iter, class_weight=balanced, random_state=0) |
| B3 magf_LR | dondurulmuş MAGF-S 512-d | z-score + LogisticRegression (C=0.1, class_weight=balanced) |

**İç OOF tahminleri (kural 2):** Her dış fold'un eğitim kısmında, yalnızca bu kısmı kullanan katılımcı-bağımsız bir iç döngüyle **yeniden üretiliyor**:
- SUBJ5 için StratifiedGroupKFold(3), seed + 100.
- LOCO için eğitim kohortları üzerinde iç leave-one-cohort-out (3 fold).

Dış test tahminleri, dış-eğitim verisinin tamamına fit edilen modelden geliyor. validated_v2'de tüm veri üzerinde üretilmiş OOF tahminleri **kullanılmıyor**.

## 4. Birleştiriciler
- **A0 walk:** q_i = p_i.
- **A1 subject:** q_i = katılımcının bütün yürüyüş posteriorlarının ortalaması.
- **A2 HAA (yeni):** q_i = (1−λ)·p_i + λ·Σ_j w_ij p_j / Σ_j w_ij.
  - j, aynı katılımcının **değerlendirmeye giren** yürüyüşleri üzerinden değişir (i dahil, w_ii = 1).
  - w_ij = exp(−D_ij / (τ·m)).
  - D_ij iki uzaydan biriyle hesaplanır, ikisi de etiketsizdir:
    - "post": iki posterior arasındaki Jensen–Shannon ıraksaması.
    - "feat": temel modelin z-score girdileri arasındaki kare Öklid uzaklığı / boyut sayısı.
  - m, eğitim (iç OOF) verisindeki katılımcı-içi D değerlerinin medyanı (ölçek normalizasyonu).
  - **Izgara:** λ ∈ {0, 0.25, 0.5, 0.75, 1}; τ ∈ {0.1, 0.3, 1, 3, 10, ∞ (w ≡ 1)}; uzay ∈ {post, feat}.
  - Izgara A0'ı (λ=0) ve A1'i (λ=1, τ=∞) **içerir**, yani seçim bu ikisine de düşebilir.
- **Referans A3 random_ctrl** (yalnızca S-multi): Katılımcı içinde, unit_doc grup boyutlarıyla aynı boyutlarda rastgele bölümleme yapılır ve grup içi ortalama alınır. 50 farklı bölümleme üretilir; bootstrap'ın her tekrarı rastgele birini seçer, böylece bölümleme belirsizliği hesaba katılır.
- **Etiketsiz heterojenlik tanısı:** h_u = katılımcının yürüyüşlerinin, katılımcı ortalamasına olan ortalama JS ıraksaması. Klinik etiket yalnızca **değerlendirmede** kullanılır: h_u'nun karma-etiket durumunu ayırt etme AUROC'u raporlanır.

## 5. Hiperparametre seçimi (kural 1–2)
- Her dış fold'da, yalnızca iç OOF tahminleri ve dış-eğitim katılımcılarının etiketleri kullanılarak ızgaradaki her yapılandırma için J skoru hesaplanır:
  - J = 0.5 · mF1_present(S-multi, iç OOF) + 0.5 · ortalama mF1_present(S-single, iç OOF, 20 çekiliş).
- En yüksek J seçilir. Eşitlikte sırasıyla daha küçük λ, daha büyük τ ve "post" uzayı tercih edilir.
- Seçilen yapılandırma dış test fold'una uygulanır.
- **Test etiketleri seçimde hiçbir şekilde kullanılmaz.**
- Seçilen (λ, τ, uzay) değerleri her fold için kaydedilir.

## 6. Değerlendirme
- **Yapılar:**
  - S-multi: bütün test yürüyüşleri.
  - S-single: her test katılımcısından rastgele 1 unit_doc seçilir; 200 sabit-seed'li çekiliş yapılır; birleştirme yalnızca seçilen yürüyüşler içinde yapılır.
- **Metrikler:**
  - Birincil: walk-level mF1_present.
  - İkincil: doğruluk, balanced accuracy, QWK, sınıf-bazlı F1.
- **Kırılımlar:** Her seed × fold × kohort için ayrı sonuç; etiketi karma ve homojen katılımcılar için ayrı doğruluk ve mF1.
- **İstatistik:**
  - Katılımcı-kümeli **eşleştirilmiş bootstrap**, B = 1000.
  - SUBJ5'te her tekrar katılımcıları bir kez yeniden örnekler; Δ değeri 5 seed üzerinden ortalanır.
  - S-single'da her tekrar her seed için rastgele bir çekiliş seçer, böylece çekiliş belirsizliği dahil olur.
  - Random_ctrl'de her tekrar rastgele bir bölümleme seçer.
  - Ayrıca seed başına GA raporlanır.
- **Birincil karşılaştırmalar:** A2−A0 ve A2−A1, 12 hücrede (2 protokol × 2 yapı × 3 temel model).

## 7. Karar kuralı (sabit)
- **H4 desteklenir:** 12 hücrenin en az 9'unda A2, hem A0'dan hem A1'den GA alt sınırı > 0 olacak şekilde daha iyi.
- **Kısmi destek (sağlamlık iddiası):**
  - (i) En az 9/12 hücrede A2, A0 ve A1'den iyi olanına karşı non-inferior (GA alt sınırı ≥ −0.01).
  - (ii) 12/12 hücrede A2, A0 ve A1'den kötü olanına karşı GA alt sınırı > 0.
  - Bu sonuç "yeni bir kazanç" değil, yalnızca "yapıdan bağımsız sağlamlık" olarak raporlanır.
- **Aksi halde:** H4 desteklenmedi. Yöntem sonradan değiştirilip yeniden test edilmez.

## 8. Kayıt
- Bütün çıktılar results/h4_pilot/ altına yazılır:
  - fold ve seed bazlı satırlar
  - seçilen hiperparametreler
  - iç ve dış OOF tahminleri
  - bootstrap tabloları
- validated_v2 dosyaları değiştirilmez.
