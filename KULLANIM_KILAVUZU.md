# Kullanım Kılavuzu

Bu kılavuz, eğitilmiş modellerle hazırlanan gösterimin (demo) kurulumunu ve kullanımını anlatır.
Demo **eğitim yapmaz**: hazır modelleri dosyadan yükler, test kayıtlarına "saldırı" veya "normal" kararı verir ve
sonucu gerçek cevapla karşılaştırır. GPU gerekmez. İnternet yalnızca indirme ve kurulum için gerekir.

Projenin yöntemi, deneyleri ve sınırları için [README.md](README.md) dosyasına bakın.

## 1. Gerekenler

- Windows 10 veya 11 (64 bit)
- Python 3.13 (64 bit). `py -0` komutunun çıktısında `3.13` görünmelidir. Başka sürümlerin de kurulu olması sorun değildir.
- En az 15 GB boş disk alanı
- 16 GB RAM önerilir. Demo çalışırken yaklaşık 3 GB bellek kullandığı görüldü.

## 2. İndirme

Veri ve modeller `git clone` ile **gelmez**. Projenin tamamı release `v1` içindeki 4 zip dosyasındadır (2,64 GB).

Depo gizli olduğu için önce yetkili bir GitHub hesabıyla giriş yapın (`gh auth login`), sonra:

```powershell
gh release download v1 --repo emrekba/bilgiproje --pattern "*.zip" --dir C:\proje
```

`gh` yoksa zipler, tarayıcıda release sayfasının "Assets" bölümünden de indirilebilir. "Source code" dosyaları yeterli
değildir.

İnen dosyaları kontrol edin:

```powershell
Get-FileHash C:\proje\bilgiproje_parca*.zip -Algorithm SHA256
```

| Dosya | SHA256 |
|---|---|
| `bilgiproje_parca1.zip` | `74eba2310776d6febc96bfe503607d9160f73dec48592692838e2a659e4ff8b7` |
| `bilgiproje_parca2.zip` | `c8ef4d867ae41133442321c6258fdedfdd42851fe76c38cc73fd6b568aa96776` |
| `bilgiproje_parca3.zip` | `7c1315d1314c371cf0b80a805de253af9241d9dca03707582ac9a897153ced98` |
| `bilgiproje_parca4.zip` | `2a086cafa119adfd14676711e95c8e17f52ee46214a13b7e0c2e690b9714e8fe` |

Dördünü de aynı klasöre çıkarın. Hepsi tek bir `C:\proje\bilgiproje` klasöründe birleşir (143 dosya):

```powershell
1..4 | ForEach-Object { tar -xf "C:\proje\bilgiproje_parca$_.zip" -C C:\proje }
```

## 3. Kurulum (bir kez, internet varken)

`C:\proje\bilgiproje\demo\kur.bat` dosyasına çift tıklayın. Bu dosya:

1. `demo\ortam` klasöründe ayrı bir Python ortamı oluşturur,
2. `demo\requirements.txt` içindeki paketleri kurar,
3. VeReMi verisi, M4 modeli ve 10 kayıtla ilk denemeyi yapar.

Denenen dizüstü bilgisayarda (Intel i5-13420H, 16 GB RAM) kurulum ve ilk deneme toplam 17 dakika sürdü. İlk açılış
yavaştır; sonraki çalıştırmalar çoğunlukla 15-45 saniye sürer.

`demo\ortam` klasörünü başka bir bilgisayara kopyalamayın, orada `kur.bat` dosyasını yeniden çalıştırın.

## 4. Çalıştırma

`demo\calistir.bat` dosyasına çift tıklayın ya da komut satırından çalıştırın:

```powershell
C:\proje\bilgiproje\demo\calistir.bat
```

Seçenekler:

| Seçenek | Değerler | Varsayılan | Anlamı |
|---|---|---|---|
| `--veri` | `veremi`, `ton_iot` | `veremi` | Kullanılacak veri kümesi |
| `--model` | `M1`, `M2`, `M3`, `M4` | `M4` | Kullanılacak model |
| `--adet` | sayı | `10` | Seçilecek test kaydı sayısı (yarısı bilerek saldırıdır) |
| `--tohum` | sayı | `1` | Farklı bir sayı, farklı kayıtlar seçer |
| `--tam` | değer almaz | kapalı | 13.158 test kaydının tamamını işler |

| Model | Kullandığı dallar |
|---|---|
| M1 | RoBERTa + TCN |
| M2 | RoBERTa + TabLLM |
| M3 | TCN + TabLLM |
| M4 | RoBERTa + TCN + TabLLM |

Örnekler:

```powershell
C:\proje\bilgiproje\demo\calistir.bat --veri ton_iot --model M4
```
```powershell
C:\proje\bilgiproje\demo\calistir.bat --adet 6 --tohum 7
```
```powershell
C:\proje\bilgiproje\demo\calistir.bat --veri veremi --model M4 --tam
```

`--tam` seçeneğinde RoBERTa ve TabLLM çıktıları hazır dosyadan okunur, kalan adımlar hesaplanır. Bu yüzden tam test de
yaklaşık 20 saniye sürer.

## 5. Çıktının okunması

| Satır | Anlamı |
|---|---|
| `[1]` | Eğitilmiş model dosyadan yükleniyor |
| `[2]` | Ham veri kayıtları okunuyor |
| `[3]` | Test kayıtları seçildi, dil modelleri çalışıyor |
| `[4]` | Dalların çıktıları birleştirildi; UMAP, VAE ve FEIF adımlarından geçiyor |
| `[5]` | Karar eşiği ve sonuçlar |

Tablodaki `puan` değeri karar eşiğine ulaşırsa kayıt `SALDIRI`, ulaşmazsa `NORMAL` sayılır. `sonuc` sütunu kararın gerçek
cevapla aynı olup olmadığını gösterir. Seçenek verilmeden çalıştırıldığında beklenen sonuç `9/10 dogru` şeklindedir.

Sondaki `Press any key to continue . . .` yazısı normaldir, bir tuşa basınca pencere kapanır.

## 6. Beklenen sonuçlar

Tam testte (`--tam`) denenen dizüstü bilgisayarda alınan sonuçlar:

| Veri | Model | F1 | Macro-F1 | FPR |
|---|---|---|---|---|
| VeReMi | M4 | %92,7 | %94,8 | %2,7 |
| ToN-IoT | M4 | %65,0 | %77,7 | %7,0 |
| ToN-IoT | M1 | %0,0 | %41,9 | %5,2 |

- **Bu değerler tek bir eğitime (seed 42) aittir.** Sonuçlar seed'den seed'e çok değişir. Projenin raporlanan sonuçları 5
  seed ortalamasıdır ve README'nin 4. bölümündedir; örneğin VeReMi M4 için F1 73,5 ± 28,2'dir.
- Eğitimin yapıldığı bilgisayarla küçük farklar normaldir. Orada kaydedilen değerler çıktının son satırında yazar.
- ToN-IoT M1'in F1 değerinin 0 olması bilinen bir sonuçtur, kurulum hatası değildir.
- Az sayıda kayıtta bazı kararların yanlış çıkması normaldir.

## 7. Sorun giderme

| Belirti | Çözüm |
|---|---|
| `Python 3.13 bulunamadi` | Python 3.13 (64 bit) kurun, `py -0` ile kontrol edin. |
| `KURULUM BASARISIZ` | İnternet bağlantısını ve boş disk alanını kontrol edip `kur.bat` dosyasını yeniden çalıştırın. |
| `calistir.bat`: sistem belirtilen yolu bulamıyor | Kurulum yapılmamıştır, önce `kur.bat` çalıştırın. |
| `ModuleNotFoundError` | `demo.py` yanlış Python ile açılmıştır. `calistir.bat` kullanın. |
| `.pth` dosyası bulunamıyor | 4 zipin hepsi aynı klasöre çıkarılmamıştır. `demo\modeller` içinde 8 `.pth` dosyası olmalıdır. |
| İlk çalıştırma çok yavaş | Bekleyin, sonraki çalıştırmalar daha hızlıdır. Bellek azsa diğer programları kapatın. |

`demo\requirements.txt` içindeki sürümleri değiştirmeyin; model dosyaları başka sürümlerle açılmayabilir.

## 8. Eğitim ve deneyler

Demo için gerekmez. Bütün deneylerin yeniden çalıştırılması README'nin 5. bölümünde anlatılır ve `results/` klasöründeki
dosyaların üzerine yazar.
