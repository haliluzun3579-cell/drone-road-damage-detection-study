# Drone ile yol hasarı tespiti

Amacımız, drone kamerasından alınan aşağı bakışlı görüntülerde yol çatlağı, çukur ve onarım yaması için bir tespit modeli denemek ve bu modeli Gemstone O1 üzerinde çalıştırılabilir hâle getirmek. Şu anki sonuç bir **ilk eğitim denemesidir**; Gemstone'da veya bizim kameramızdan alınan uçuş görüntülerinde doğrulanmış değildir.

## Şu ana kadarki deneme

- Model: TI EdgeAI-TensorLab r11.0 YOLOX-S-Lite. COCO ön eğitimli ağırlıklardan başladık; sınıflandırma çıkışını üç proje sınıfına uyarlayıp ince ayar yaptık.
- Veri: RDD2022 China Drone alt kümesinden 2.401 adet 512×512 görüntü; 1.921 eğitim, 480 doğrulama.
- Eğitim: 640×640 girdi, batch 4, AMP, RTX 5070 Laptop GPU, en çok 30 epoch. Her epoch sonunda doğrulama yapıldı. Eğitim 30 epochta normal şekilde bitti; erken durdurma tetiklenmedi.
- En iyi checkpoint: 30. epoch.

| Ölçüm | Sonuç |
| --- | ---: |
| mAP@0.50 | 0,687 |
| mAP@0.50:0.95 | 0,399 |
| mAP@0.75 | 0,401 |

Her epochun sonucu [`training/results/metrics.csv`](training/results/metrics.csv) dosyasında. **mAP doğruluk yüzdesi değildir.** Modelin tahmin kutuları etiketli kutularla karşılaştırılır. Kesişim/birleşim oranı (IoU) en az 0,50 olan kutu, bu eşiğe göre doğru eşleşme sayılabilir. Her sınıf için farklı güven eşiklerinde precision-recall eğrisi ve bu eğrinin alanı (AP) hesaplanır; sınıf AP'lerinin ortalaması mAP'tir. mAP@0.50 tek bir örtüşme eşiğini, mAP@0.50:0.95 ise 0,50'den 0,95'e kadar on daha sıkı eşiğin ortalamasını kullanır. Bu nedenle 0,687, “görüntülerin %68,7'sinde doğru buldu” demek değildir.

Bu sonuç **orta düzeyde bir ilk sinyal**: model hasar örüntülerini öğrenmiş, ama sıkı kutu ölçümünde mAP 0,399. Ayrıca doğrulama kümesinde çukur bulunan yalnızca 16 görüntü var; sınıf başına AP bu denemede kaydedilmedi. Bu yüzden toplam mAP, çukur tespitinin iyi olduğunu kanıtlamıyor. Skor yalnızca bu veri kümesindeki doğrulama görüntülerini anlatıyor; sahada güvenilir tespit veya Gemstone hızı hakkında henüz kanıt değil.

## Veri seti ve sınıflar

Kullandığımız kaynak [RDD2022 / CRDDC 2022](https://github.com/sekilab/RoadDamageDetector). [RDD2022 makalesi](https://arxiv.org/abs/2209.08538) ve [veri makalesi](https://rmets.onlinelibrary.wiley.com/doi/10.1002/gdj3.260) China_Drone bölümünü DJI M600 sınıfı bir UAV ile çekilmiş 512×512 görüntüler olarak tanımlar. İndirdiğimiz arşivde çekim yüksekliği, lens, pozlama ve bizim kameramızla eşleşme bilgisi yok; belirli bir irtifada veya bizim IMX219/Raspberry Pi kameramızla aynı kaliteyi verdiğini varsaymıyoruz. Görseller için kaynak [CRDDC lisans koşulları](https://crddc2022.sekilab.global/rules/) geçerlidir. Görselleri ve ağırlıkları GitHub'a koymuyoruz.

Kaynak etiketlerini şu şekilde birleştirdik:

| Kaynak etiket | Proje sınıfı | Eğitim kutusu | Eğitimde sınıf bulunan görüntü | Doğrulama kutusu | Doğrulamada sınıf bulunan görüntü |
| --- | --- | ---: | ---: | ---: | ---: |
| D00, D10, D20, Block crack | `crack` | 2.409 | 1.505 | 576 | 373 |
| D40 | `pothole` | 62 | 48 | 24 | 16 |
| Repair | `repair_patch` | 612 | 459 | 157 | 121 |

### Bu veri bize ne kadar uygun?

Dürüst değerlendirme: **ilk model denemesi için kullanılabilir, bizim uçuşumuz için tek başına yetersiz.** Verinin artısı drone görüntüsü ve kutu etiketlerinin hazır olması. Eksileri ise yalnızca 2.401 görüntü, tek Çin alt kümesi, 512×512 çözünürlük, kutu etiketi (piksel hassasiyetinde çatlak maskesi değil) ve kamera/irtifa bilgisinin eksikliği. İncelediğimiz örneklerde ince çatlaklar zemin dokusu içinde az piksel kaplıyor; bazı görüntüler de birbirine çok benziyor. Dosya numarasına göre ardışık %80/%20 ayırma yakın kareleri her zaman farklı kümelere düşürmeyebilir. En belirgin eksik çukur: eğitimde 62 kutu, doğrulamada yalnızca 24 kutu/16 görüntü var. Bu sayı çukur başarısı hakkında sağlam hüküm vermeye yetmez.

Modelin 512 piksellik kaynağı 640'a büyütmesi yeni ayrıntı oluşturmaz. Küçük çatlakların net görünürlüğü, hedef kamerada çekim yüksekliği, odak, hareket bulanıklığı, titreşim ve ışığa bağlı olacaktır. Kaynakta iyi görünen çatlağın düşük çözünürlüklü veya bulanık uçuş karesinde bulunacağı garanti değil.

## Kendimiz veri toplarsak

Kendi veri setimiz, doğru kamerayı ve uçuş koşulunu temsil ederse mevcut setten daha uygun olabilir; yalnızca daha çok görüntü çekmek kaliteyi garanti etmez. Önerdiğim ilk saha veri toplama turu:

1. Seçeceğimiz **aynı kamerayı** drone üzerinde, hedeflediğimiz gerçek irtifa ve hızda aşağı bakacak şekilde kullanıp birkaç ayrı gün/konumda kayıt alalım. Güneş, gölge, farklı asfalt ve beton, yama çizgileri, yol çizgileri ve hasarsız yolları da kaydedelim.
2. Videodan neredeyse aynı ardışık kareleri yığmayalım. Önce yaklaşık 300–500 farklı görüntülük, insanın da hasarı seçebildiği bir pilot küme oluşturalım; hasarsız ve yanıltıcı örnekleri de ekleyelim.
3. Çatlak, çukur ve yama kutularını CVAT/Roboflow gibi bir araçta elle etiketleyip belirsiz örnekleri birlikte gözden geçirelim. İlk gerçekçi hedef, eğitimde sınıf başına en az 200 farklı hasar örneği ve ayrı testte sınıf başına en az 50 örnektir; bunlar başarı garantisi değil, ölçüm yapabilmek için alt hedeftir. Bu sayıdaki çukuru bulamazsak üç sınıfı zorlamak yerine erişebildiğimiz sınıflara odaklanalım.
4. Eğitim/doğrulamayı rastgele karelere göre değil **uçuş, gün veya konuma göre** ayıralım. Bir uçuşun benzer kareleri hem eğitim hem testte bulunmamalı.
5. Önce bu veride ön eğitimli YOLOX-S-Lite'ı ince ayar yapıp sınıf başına precision, recall ve AP'yi; ayrıca kendi kameramızdan hiç görmediği uçuşlardaki sonucu raporlayalım.

Çatlağın uzunluğunu/şeklini ölçmek hedeflenirse kutu tespiti yerine piksel maskeli segmentasyon etiketleri gerekir. Şimdiki çalışma yalnızca hasar bölgesini kutuyla bulmayı amaçlıyor.

## Eğitimi tekrarlama

Ham veri ve model ağırlıkları depoya eklenmez. Önce [resmî RDD2022 kaynağından](https://github.com/sekilab/RoadDamageDetector) `RDD2022_China_Drone.zip` dosyasını indirip `data/` içine koyun. Eğitim Ubuntu/WSL2 ortamında, TI EdgeAI-TensorLab r11.0 ve CUDA gören NVIDIA GPU ile yapıldı. Kullanılan sanal ortamda PyTorch 2.9.1+cu128, MMCV-Lite 2.1.0 ve MMEngine 0.10.7 vardı. `training/ti_compat/sitecustomize.py`, bu TI sürümünün PyTorch 2.9'da eğitim ve doğrulama yapabilmesi için **yalnızca bu YOLOX yoluna** özel uyumluluk katmanıdır; TI'nin bütün araçlarının bu sürümle resmî uyumlu olduğu anlamına gelmez.

WSL kabuğunda proje kökünden veri hazırlama:

```bash
python training/prepare_rdd2022_coco.py \
  --archive data/RDD2022_China_Drone.zip \
  --output "$HOME/datasets/rdd2022_ti"
```

TI EdgeAI-TensorLab r11.0 deposunu ve onun COCO ön eğitimli YOLOX-S-Lite checkpoint'ini ayrıca edinin. Python sanal ortamınızı hazırladıktan sonra:

```bash
export TI_MMDET_ROOT="$HOME/edgeai-tensorlab-r11.0/edgeai-mmdetection"
export RDD2022_DATA_ROOT="$HOME/datasets/rdd2022_ti"
export RDD2022_WORK_DIR="$HOME/training_runs/rdd2022-yolox-s-lite"
export TRAIN_VENV="$HOME/.venvs/gemstone-train"
export COCO_PRETRAINED="/checkpoint/yolox_s_lite_coco.pth"
./training/run_training.sh
```

`COCO_PRETRAINED` gerçek checkpoint dosyanızın yolu olmalıdır. `run_training.sh` uyumlu tensörleri ayıklar, sonra TI `tools/train.py` komutunu **çıktıyı terminale akıtarak** başlatır. Kayıp değerleri her 50 iterasyonda, doğrulama mAP'i her epoch sonunda görünür; çıktı dosyaya yönlendirilmez. En iyi checkpoint ve ayrıntılı log `RDD2022_WORK_DIR` altına yazılır. Bu denemede eğitim yaklaşık 25 dakika sürdü.

## Depodaki dosyalar

- `training/prepare_rdd2022_coco.py`: VOC etiketlerini seçilen üç sınıfa eşleyip COCO biçimli eğitim/doğrulama kümesi üretir.
- `training/prepare_ti_checkpoint.py`: COCO ağırlıklarını YOLOX-S-Lite model şekilleriyle eşleştirir; sınıf çıkış katmanları yeniden başlatılır.
- `training/ti_yolox_s_lite_rdd2022.py`: eğitim ve doğrulama yapılandırması.
- `training/ti_early_stop.py`: doğrulama mAP@0.50 sekiz epoch gelişmezse durdurma callback'i.
- `training/ti_compat/sitecustomize.py`: bu eğitim denemesine özel TI/PyTorch uyumluluk katmanı.
- `training/results/metrics.csv`: 30 epochun doğrulama metrikleri.

`.pth` checkpoint, ham veri ve üretilen COCO klasörü `.gitignore` ile dışarıda bırakılır. Gemstone'a aktarma, ONNX dışa aktarımı, TIDL derlemesi ve kart üstü gecikme/CPU ölçümü henüz yapılmadı.
