# Veri seti

RDD2022 China Drone görselleri ve XML etiketleri bu Git deposuna eklenmez. Kaynak arşiv 160 MB civarındadır; dönüştürülmüş görseller Git geçmişini gereksiz büyütür. Veri yerelde yeniden oluşturulabilir.

## İndirme ve atıf

- Resmi kaynak ve indirme bağlantıları: [sekilab/RoadDamageDetector](https://github.com/sekilab/RoadDamageDetector)
- Yarışma veri sayfası: [CRDDC 2022](https://crddc2022.sekilab.global/data/)
- Lisans: [CC BY-SA 4.0](https://crddc2022.sekilab.global/rules/)
- RDD2022 makalesi: Arya, Maeda, Ghosh, Toshniwal ve Sekimoto, “RDD2022: A multi-national image dataset for automatic road damage detection,” 2022. [arXiv:2209.08538](https://arxiv.org/abs/2209.08538)

Bu proje için kullanılan dosya `RDD2022_China_Drone.zip` olarak `data/` içine konmalı; ardından proje kökünden `python training/prepare_rdd2022_coco.py` çalıştırılmalı. Oluşan `data/rdd2022_coco/` `.gitignore` ile depoya eklenmez.
