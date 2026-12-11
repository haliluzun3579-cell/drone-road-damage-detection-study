# Eski YOLOX-S taslağı — GÜNCEL DEĞİL

> **Bu belgedeki Megvii YOLOX-S komutlarını çalıştırmayalım.** Gemstone hedefi için yeni aday TI YOLOX-S-Lite ve TI'nin SDK ile uyumlu eğitim/derleme zinciridir. Güncel karar ve Gemstone CPU/TIDL çıkarım iskeleti `NEXT_STEPS_REVIEW.md` içindedir.

**Durum:** Tarihsel taslaktır; bu Megvii YOLOX-S yöntemi kullanılmayacak. Veri dönüştürme daha sonra yapıldı; paket kurulumu, model indirme ve eğitim bu not güncellendiğinde yapılmamıştı. Güncel durum için `NEXT_STEPS_REVIEW.md` dosyasına bak.

## Sabitlenen deney taslağı

- Veri: `data/RDD2022_China_Drone.zip` içindeki 2.401 adet 512×512 China Drone görüntüsü ve Pascal VOC XML etiketleri.
- Model: COCO ağırlıklarıyla başlatılan YOLOX-S; eğitim ve değerlendirme girişi 640×640.
- Sınıflar:
  - `D00`, `D10`, `D20`, `Block crack` → `crack`
  - `D40` → `pothole`
  - `Repair` → `repair_patch` (onarılmış yol yaması; hasarla aynı sınıf değil)
- **Önceki iki sınıflı taslağı üç sınıfa çevirdim:** 769 adet `Repair` kutusunu yok sayarsak, bu bölgeler eğitim sırasında etiketsiz/negatif kabul edilebilir. Ayrı sınıf yapmak bu etiket bilgisini koruyor. `Block crack` yalnızca 3 kutu olduğu için çatlakla birleştiriliyor.
- Bölme: dosya numarasına göre sıralı ilk %80 eğitim, son %20 doğrulama. Bu, komşu kareleri rastgele iki kümeye dağıtmamaya çalışır. Dosya numaralarının çekim sırasını temsil ettiği varsayımına dayanır; dış saha başarısını ölçmez.
- Pilot ayarları: 50 epoch, tek GPU, batch 4, FP16, 4 veri işçisi. Bilgisayardaki RTX 5070 Laptop GPU 8 GB belleğe sahip. Bellek taşarsa batch 2'ye indirmek gerekir.
- Değerlendirme: YOLOX'ın COCO değerlendirmesi epoch başına genel mAP/AP50 ve sınıf başına AP/AR çıktısı verir. Çukur sınıfında yalnızca 86 kutu olduğu için bu sınıfın metriği oynak olabilir.

## Çalıştırma sırası (şimdilik çalıştırma)

1. Tarihsel veri hazırlama komutu, proje kökünde:
   ```powershell
   python training/prepare_rdd2022_coco.py
   ```
2. Resmî [Megvii YOLOX deposu](https://github.com/Megvii-BaseDetection/YOLOX) ve YOLOX-S COCO ön-eğitim ağırlığı hazırlanır. Resmî ağırlık bağlantısı:
   `https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.pth`
3. Gerekli Python paketleri hazırlandıktan sonra, eğitim komutu YOLOX deposunun kökünde PowerShell'de:
   ```powershell
   $env:PYTHONPATH = (Get-Location).Path
   python tools/train.py -f "<PROJECT_ROOT>/training/rdd_yolox_s_exp.py" -d 1 -b 4 --fp16 -o -c "<PROJECT_ROOT>/models/yolox_s.pth" -expn rdd_yolox_s
   ```

## Açık teknik risk

Bilgisayarda Windows, Python 3.12 ve RTX 5070 Laptop GPU var; YOLOX deposu Windows'ta Linux kadar sorunsuz kurulum vadetmiyor. Kontrolde `cl.exe` (MSVC C++ derleyicisi) bulunmadı. Bu nedenle YOLOX'ı editable paket olarak derlemeden kaynak kodundan çalıştırma yolu planlandı. Kaynak kodunu içe aktarma, COCO API bağımlılığı ve tek GPU eğitim akışının uyumu henüz doğrulanmadı. Eğitimden önce bu ortamda paket/import ve tek batch kontrolü yapılmalı; bu kontroller de sen kodları onayladıktan sonra yapılacak.

Bu veri kümesiyle alınan metrikler yalnızca ilk deneme olur. Çekim yüksekliği, kamera açısı ve görüntü niteliği sizin uçuşunuzla farklı olabilir; Gemstone üzerinde hız/uyumluluk ölçümü veya gerçek uçuş doğrulaması anlamına gelmez. YOLOX-S burada eğitim denemesi içindir; Gemstone'a uygun son model olduğuna dair şu an kanıt yok.
