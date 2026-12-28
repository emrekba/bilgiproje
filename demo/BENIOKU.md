# Savunma gösterimi

Eğitilmiş modelleri yükler ve test kayıtlarını baştan sona işler. Eğitim yapmaz, GPU gerekmez.

## Kurulum (savunmadan önce, internet varken bir kez)
1. `bilgiproje` klasörünün tamamını laptopa kopyala.
2. Python 3.13 (64 bit) kurulu olsun.
3. `demo/kur.bat` dosyasına çift tıkla. Kütüphaneleri `demo/ortam` içine kurar ve ilk denemeyi yapar.

`demo/ortam` klasörünü başka bilgisayardan kopyalama, her bilgisayarda `kur.bat` ile oluştur.

## Çalıştırma (internet gerekmez)
`demo/calistir.bat` çift tıklayınca VeReMi, M4 ve 10 test kaydı çalışır. Komut satırından:

    demo\calistir.bat --veri ton_iot --model M1
    demo\calistir.bat --adet 6 --tohum 7
    demo\calistir.bat --veri veremi --model M4 --tam

- `--veri`: veremi, ton_iot. `--model`: M1, M2, M3, M4
- `--tohum`: başka kayıtlar seçer
- `--tam`: 13.158 test kaydının tamamı. RoBERTa ve TabLLM çıktıları hazır dosyadan okunur, kalan adımlar hesaplanır.

Modeller seed 42 ile eğitildi. Bir seed'in sonucu 5 seed ortalaması değildir; ortalamalar `results/` klasöründedir.
Seçilen 10 kaydın yarısı bilerek saldırıdır, gerçek test kümesinde saldırı oranı %24-30'dur.
Modelleri yeniden eğitip kaydetmek için: `python demo/modeli_kaydet.py`
