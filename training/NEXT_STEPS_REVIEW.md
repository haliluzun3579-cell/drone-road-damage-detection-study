# Yerel eğitim ve Gemstone aktarımı — inceleme taslağı

## Karar özeti

- Eğitim başlatılmadı; Linux/WSL kurulmadı, paket yüklenmedi ve model ağırlığı indirilmedi. Veri arşivi okundu ve COCO hazırlığı tamamlandı.
- Önceki bilgisayar kontrolünde Intel Core Ultra 9 275HX ve NVIDIA RTX 5070 Laptop GPU (8 GB VRAM) görüldü. Bu YOLOX ince ayarı için NPU'dan daha uygun hızlandırıcı: TI eğitim akışı `num_gpus` ile CUDA GPU kullanıyor.
- Intel NPU'yu bu eğitimin parçası yapmayı önermiyorum. 275HX'te Intel AI Boost NPU var (Intel'in ilan ettiği tepe değer 13 TOPS); mevcut OpenVINO NPU akışı çıkarım odaklı ve YOLOX-S-Lite geri yayılım eğitimini TI ModelMaker üzerinden NPU'da çalıştırdığımıza dair uyumlu bir yol yok. NPU, sonradan ayrı bir OpenVINO çıkarım deneyi olabilir; Gemstone derlemesinin yerine geçmez.
- Gemstone hedef modeli: TI ModelMaker'daki `yolox_s_lite`, 640×640 giriş, AM67A hedefi ve TI TIDL derlemesi. Eğitim için 30 epoch üst sınırı, batch 4, learning rate 0.001 ve tek CUDA GPU taslak başlangıç değerleridir; ölçülmüş/garanti edilmiş en iyi ayarlar değildir.

## WSL2 neden gündeme geldi?

WSL2, Windows içinde Linux çekirdeği çalıştıran bir uyumluluk/VM katmanıdır; çift önyüklemeli Linux kurulumu değildir. TI EdgeAI-ModelMaker veri hazırlama, model eğitimi ve hedef SoC'ye derlemeyi tek akışta sunuyor, fakat resmi kurulum Linux PC istiyor ve Ubuntu 22.04 + Python 3.10 ortamında test edildiğini belirtiyor. Bu yüzden TI'nin Gemstone'a uygun yolunu Windows'ta yerel Python ile doğrudan kuracağımızı varsaymadım.

WSL2'yi önermemin nedeni ayrı Linux bölümü kurmadan bu akışa yaklaşmak. Ancak TI belgeleri WSL2'yi ayrıca doğrulanmış ortam olarak belirtmiyor; NVIDIA GPU geçişi, CUDA ve TIDL araçlarının WSL'de beraber çalıştığı kurulum daha sonra küçük kontrollerle doğrulanmalı. Şimdi WSL2 kurmuyoruz. Eğer WSL'de TI araçları takılırsa, bu bilgisayara Linux kurmadan önce alternatif Linux ortamını ayrıca değerlendireceğiz.

## Eğitim ve aktarım akışı

1. `prepare_rdd2022_coco.py` çalıştırıldı; `data/rdd2022_coco` oluşturuldu. 2.401 adet 512×512 görsel, 2.401 XML ile eşleşti; 5 etiketsiz görsel negatif örnek olarak tutuldu. COCO doğrulamasında görüntü dosyası eksiği ve geçersiz kutu bulunmadı.
2. Dosya numarasına göre ilk 1.921 görsel eğitim, son 480 görsel doğrulama oldu. Bu ardışık bölme komşu görüntüleri iki kümeye rastgele dağıtma riskini azaltır; yine de veri tek bir Çin yol koridorundan geldiği için bağımsız saha testi sayılmaz. Kendi drone/kameranızdan ayrı görüntüler son değerlendirme kümesi olmalı.
3. Birleşik sınıflar ve kutu adetleri: `crack` 2.409 eğitim / 576 doğrulama; `pothole` 62 / 24; `repair_patch` 612 / 157. `D40` az olduğu için çukur metriği oynak çıkabilir; sınıfı raporda ayrı göstermeliyiz.
4. TI ModelMaker, COCO ön-eğitimli `yolox_s_lite` ağırlıklarını kullanarak bu üç sınıfa ince ayar yapacak. Taslak ayar `training/config_rdd2022_gemstone.yaml` içinde; veri/eğitim/derleme bayrakları bilerek `False`.
5. Eğitimden sonra `.pth` kontrol noktası, eğitim kayıtları/metrikleri ve ONNX dışa aktarımı alınacak. ONNX, Gemstone için son ürün değildir; TIDL derleyicisine girdi olur.
6. ModelMaker/TIDL, hedef `AM67A` ve 8-bit derleme ayarıyla Gemstone'a özgü çalışma dosyalarını ve derleme raporunu üretir. Gemstone'da TI SDK'sının sağladığı ONNX Runtime/TIDL yürütücüsü kullanılır; Intel OpenVINO NPU blob'u Gemstone'da çalıştırılmaz.
7. Derleme raporu desteklenen alt ağların TIDL/C7x-MMA'ya, desteklenmeyenlerin CPU'ya gittiğini gösterir. CPU/hızlandırıcı yüzdesini önceden kodlamıyoruz; gerçek oran ancak bu raporla ve Gemstone ölçümüyle belirlenir. Kamera ön işleme, kutu çözümleme ve uçuş yazılımı entegrasyonu da CPU bütçesine dahildir.

## Erken durdurma ve en iyi checkpoint

TI ModelMaker'ın örnek YAML'ında `patience`/early-stopping alanı belgelenmiyor; bu nedenle taslak dosyaya uydurma bir YAML anahtarı koymadım. İlk geçerli kurulumda her epoch doğrulama, en iyi checkpoint'i kaydetme ve 30 epoch üst sınırını doğrulayacağız. TI'nin eğitim aracı eğitim bittikten sonra ONNX'i eğitim sürecinin o anki model ağırlığından dışa aktarıyor. Erken durdurma ekleyeceksek, yalnızca en iyi checkpoint'in kaydedilmesi yetmez; ONNX dışa aktarımının da o checkpoint'i yüklediğini doğrulayan küçük bir entegrasyon gerekir. Bunu TI sürümü netleşince kurulum/eğitim koduna eklemek gerekir.

## Donanım ve risk

- Model eğitimi uzun süre GPU/CPU yükü, fan sesi, yüksek sıcaklık ve güç tüketimi oluşturabilir; normal, soğutması çalışan bir dizüstünde bu kullanım tek başına donanıma zarar vermemelidir. Hava girişlerini kapatmamak, cihazı sert zeminde kullanmak ve sıcaklıkları izlemek yeterli önlemlerdir. NPU'nun güç tüketimi daha düşük olsa da bu proje için eğitim avantajı sağlamıyor.
- 8 GB VRAM için batch 4 bir ilk deneme değeridir, garanti değildir. Bellek yetersizse önce batch 2 denenir; daha yüksek çözünürlük/ek cache eklemiyoruz. Süreyi tahmin etmiyorum; önce ortam ve tek batch çalışmasıyla ölçmek gerekir.
- Etiketli veri sayısı az ve kaynak görüntülerle drone uçuşunuz arasında kamera, yükseklik ve açı farkı olabilir. Veri seti üzerindeki skor sahadaki başarıyı kanıtlamaz; kendi kameranızdan alınmış ayrı test görüntüleri gerekir.
- Son ortam kontrolü: Windows Python 3.12.10; `torch`, MMDetection/MMCV, YOLOX ve ONNX Runtime kurulu değil. RTX 5070 sürücüsü GPU'yu görüyor; boşta sıcaklık 40°C ve kullanım 0. WSL komutu `Wsl/E_ACCESSDENIED`, Docker Linux engine de çalışmıyor. Bu nedenle TI ModelMaker eğitimi şu an başlatılamaz.

## Mevcut dosyalar

- `prepare_rdd2022_coco.py`: veri dönüştürme/bölme kodu; bu turda çalıştırıldı ve COCO çıktıları doğrulandı.
- `config_rdd2022_gemstone.yaml`: TI ModelMaker için kapalı durumdaki ayar taslağı.
- `gemstone_tidl_session.py`: kart üstünde TIDL/CPU çıkarım oturumu için taslak; gerçek Gemstone üzerinde denenmedi. `AI_CPU_IDS=2,3`, yalnızca ArduPilot gerçekten CPU 0 ve 1'e sabitlenmişse uygundur.
- `rdd_yolox_s_exp.py`: eski Megvii YOLOX-S taslağı; Gemstone için kullanılmayacak.
