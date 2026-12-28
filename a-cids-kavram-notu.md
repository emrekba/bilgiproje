# A-CIDS kavram notu

Kaynak: Frimpong ve ark., "An adaptive collaborative intrusion detection system for vehicular fog computing networks", *Engineering Applications of Artificial Intelligence* 158 (2025) 111563. https://doi.org/10.1016/j.engappai.2025.111563

**Akılda kalsın:** Araç mesaj yollar → RSU alır → sis düğümü inceler → FEIF şüpheliyi bulur → MPSP diğer düğümlere haber verir.

## Ortam

- **VFN (araç sis ağı):** Araçların, RSU'ların ve sis düğümlerinin oluşturduğu ağ.
- **RSU:** Araçlarla kablosuz haberleşen yol kenarı cihazı.
- **Sis düğümü:** Veriyi buluta göndermeden, araca yakın yerde işleyen küçük bilgisayar.

## Saldırılar

- **DDoS:** Cihazı sahte trafikle boğup çalışamaz hale getirmek.
- **Konum sahteciliği:** Yanlış konum yayınlamak.
- **Sybil:** Tek cihazın birçok araç gibi görünmesi.
- **Geciktirme / tekrar:** Mesajı geç iletmek veya eskisini yeniden göndermek.

## Savunma

- **IDS:** Saldırı tespit sistemi.
- **CIDS:** Birbiriyle bilgi paylaşan IDS'ler.
- **A-CIDS:** Makalenin önerdiği, uyum sağlayabilen CIDS.
- **Anomali:** Normal davranıştan sapma.

## Sistemin parçaları (sırasıyla)

**Terimler**

- **Yapay sinir ağı:** Örneklere bakarak içindeki sayıları ayarlayan, böylece bir işi öğrenen program.
- **Karar ağacı:** "Hız 80'den büyük mü?" gibi art arda sorularla veriyi bölen şema.

### 1. RoBERTa (Robustly Optimized BERT Pretraining Approach)

- **Nedir:** Facebook'un 2019'da çıkardığı hazır dil modeli. Google'ın BERT modelinin daha iyi eğitilmiş hali. Gizlenen kelimeleri tahmin ederek dili öğrenmiş bir sinir ağıdır.
- **Burada ne yapar:** Metni sayılara çevirir.

### 2. TCN (Temporal Convolutional Network, zamansal evrişimli ağ)

- **Nedir:** Sıralı veriler için tasarlanmış bir sinir ağı türü. Küçük bir pencereyi zaman çizgisi üzerinde kaydırarak kalıp arar (evrişim).
- **Burada ne yapar:** Zaman içindeki örüntüleri yakalar.

### 3. UMAP (Uniform Manifold Approximation and Projection)

- **Nedir:** Boyut indirgeme algoritması. Dünyayı düz haritaya çizmek gibi: biraz bozulur ama yakın noktalar yakın kalır.
- **Burada ne yapar:** Verinin boyutunu küçültür.

### 4. VAE (Variational Autoencoder, varyasyonel otokodlayıcı)

- **Nedir:** İki parçalı bir sinir ağı. Kodlayıcı veriyi kısa bir özete çevirir, kod çözücü özetten aslını kurmaya çalışır. Özeti tek nokta değil, olasılık dağılımı olarak tutar.
- **Burada ne yapar:** Veriyi sıkıştırır, önemli özelliklerin seçilmesini sağlar.

### 5. FEIF (Fine-grained Extended Isolation Forest, ince taneli genişletilmiş izolasyon ormanı)

- **Nedir:** Çok sayıda karar ağacından oluşan anomali tespit algoritması. Isolation Forest (2008) → Extended (eğik kesimler) → bu makaledeki ince taneli sürüm.
- **Burada ne yapar:** Veriyi rastgele böler. Çabuk yalnız kalan nokta şüphelidir.

### 6. MPSP (Modified Probabilistic Synchronous Parallel, değiştirilmiş olasılıksal eşzamanlı paralel)

- **Nedir:** Yapay zekâ değil, düğümlerin ne zaman ve nasıl haberleşeceğini belirleyen kurallar bütünü. Var olan PSP yönteminin saldırı bildirimine uyarlanmış hali.
- **Burada ne yapar:** Uyarıları, ağı boğmadan düğümler arasında paylaşır.
- **Yerel ajan:** Her sis düğümünde çalışan küçük yazılım. Düğümdeki şüpheyi bildirir.
- **Global koordinatör:** Bütün ajanların bağlı olduğu merkezi birim. Bildirimleri birleştirir, herkesi uyarır.

### Hangisi yazarların katkısı?

RoBERTa, TCN, UMAP ve VAE hazır yöntemlerdir. Yazarların kendi katkısı olarak sunduğu kısım FEIF, MPSP ve hepsinin birleştirilmesidir.

## Verinin izlediği yol

![A-CIDS veri akışı şeması](a-cids-veri-akisi.svg)

- Şemadaki mesaj ve 0,76 puanı örnek amaçlıdır, makaleden alınmamıştır.
- Kod çözücü şemada yoktur, çünkü yalnızca önceden yapılan eğitimde kullanılır.
- Yerel ajan bildirimi olasılıkla yapar, bu olasılık zaman geçtikçe artar.
- Tespit RSU'larda da yapılabilir. Makale koordinatörün hangi cihazda çalıştığını açıkça belirtmez.

## Ölçütler

- **Doğruluk (accuracy):** Tüm kararların kaçı doğru?
- **Kesinlik (precision):** Alarmların kaçı gerçek saldırı?
- **Duyarlılık (recall):** Saldırıların kaçı yakalandı?
- **F1:** Kesinlik ve duyarlılığın dengesi.
- **FPR (yanlış pozitif oranı):** Normal trafiğin kaçta kaçına yanlış alarm verildi?
- **Gecikme (latency):** Tespitten herkesin uyarılmasına kadar geçen süre.
