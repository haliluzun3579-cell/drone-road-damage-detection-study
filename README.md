# Drone ile Yol Hasar Tespiti Çalışması

Amatör bir drone kamerasıyla yol yüzeyindeki çatlakları, çukurları ve onarım yamalarını tespit etmeye yönelik Gemstone O1 çalışması.

## Durum

- RDD2022 China Drone veri setinin 2.401 adet 512×512 görseli ve Pascal VOC etiketleri COCO biçimine dönüştürüldü.
- COCO çıktı kontrolünde görsel/etiket eşleşmesi, sınıf sayıları ve kutu sınırları doğrulandı.
- Model eğitimi henüz yapılmadı. Gemstone üzerinde derleme ve hız ölçümü de yapılmadı.
- Windows'a özel kişisel dosya yolları ve model/veri çıktıları depoya eklenmez.

## Veri ve sınıflar

Kaynak veri: [RDD2022 / CRDDC 2022](https://github.com/sekilab/RoadDamageDetector). Resmi yarışma kuralları görseller için [CC BY-SA 4.0](https://crddc2022.sekilab.global/rules/) koşulunu belirtir. Görseller bu depoda tutulmuyor; indirme, atıf ve yeniden oluşturma yönergeleri [`data/README.md`](data/README.md) dosyasında.

Kullanılan sınıf eşlemesi:

| Kaynak etiketler | Proje sınıfı | Eğitim kutuları | Doğrulama kutuları |
| --- | --- | ---: | ---: |
| D00, D10, D20, Block crack | `crack` | 2.409 | 576 |
| D40 | `pothole` | 62 | 24 |
| Repair | `repair_patch` | 612 | 157 |

İlk 1.921 görsel eğitim, son 480 görsel doğrulama olarak ayrıldı. Çukur örneği az olduğundan bu sınıfın metriği oynak olabilir. Doğrulama kümesi bağımsız saha testi değildir; kendi kamera ve uçuş koşullarımızdan ayrı test görüntüleri gerekecek.

## Model ve aktarım planı

- TI EdgeAI ModelMaker `yolox_s_lite`, 640×640 girdi, AM67A hedefi.
- İlk eğitim ayar taslağı: 30 epoch üst sınırı, batch 4, öğrenme oranı 0.001, tek NVIDIA CUDA GPU.
- Taslak kapalı durumdadır: [`training/config_rdd2022_gemstone.yaml`](training/config_rdd2022_gemstone.yaml) içindeki veri, eğitim ve derleme bayrakları `False`.
- ModelMaker'ın ürettiği ONNX Gemstone'da tek başına çalıştırılacak dosya değildir. AM67A için TI TIDL ile derlenip Gemstone SDK'sının çalışma zamanı ve derleme çıktılarıyla kullanılmalıdır.
- Erken durdurma ile en iyi checkpoint'in ONNX'e aktarılması henüz bağlanmadı; eğitime geçmeden önce seçilen TI sürümünde doğrulanmalıdır.

## Kod

- [`training/prepare_rdd2022_coco.py`](training/prepare_rdd2022_coco.py): arşivi COCO eğitim/doğrulama yapısına dönüştürür.
- [`training/gemstone_tidl_session.py`](training/gemstone_tidl_session.py): Gemstone'da TIDL/CPU çıkarımı için başlangıç iskeleti; kart üzerinde doğrulanmadı.
- [`training/NEXT_STEPS_REVIEW.md`](training/NEXT_STEPS_REVIEW.md): donanım, ortam, veri ve açık kalan doğrulamalar.
- [`training/REVIEW_BEFORE_TRAINING.md`](training/REVIEW_BEFORE_TRAINING.md) ve `training/rdd_yolox_s_exp.py`: eski Megvii YOLOX-S taslağıdır; Gemstone için kullanılmamalıdır.

## Veri setini yerelde hazırlama

1. Resmi RDD2022 kaynağından `RDD2022_China_Drone.zip` dosyasını indirip `data/` içine koy.
2. Proje kökünde çalıştır:

   ```powershell
   python training/prepare_rdd2022_coco.py
   ```

3. TI ModelMaker kurulumu tamamlandıktan sonra YAML içindeki `/path/to/rdd2022_coco/...` yollarını kendi Linux veri yollarınla değiştir. Eğitim ve derleme bayraklarını yalnızca bu adım onaylandıktan sonra aç.

## Lisans

RDD2022 görselleri kaynak sahiplerinin CC BY-SA 4.0 koşullarına tabidir. Bu projeye ait kod için ayrıca bir lisans henüz seçilmedi.
