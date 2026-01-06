🎯 Projenin Amacı
Bu projenin temel amacı, tarım alanında verimliliği artırmak için Yapay Zeka destekli bir teşhis sistemi oluşturmaktır. Özellikle pirinç bitkisinde sık görülen ve ürün kaybına yol açan hastalıkları, uzman bir gözlemciye ihtiyaç duymadan sadece bir yaprak fotoğrafı üzerinden CNN (Evrişimli Sinir Ağları) teknolojisi ile anında tespit etmeyi hedefler.

🛠️ Teknik Özellikler
Projen, modern derin öğrenme standartlarına uygun olarak şu özelliklerle donatılmıştır:

Mimari (CNN): Görüntüdeki karmaşık dokuları ve renk değişimlerini (hastalık belirtilerini) algılayabilen çok katmanlı bir evrişimli sinir ağı yapısı kullanılmıştır.

Veri Seti: Kaggle'dan temin edilen, pirinç yaprağı hastalıklarına ait (Bacterial leaf blight, Brown spot, Leaf smut) özgün ve etiketlenmiş görsel verileri ile eğitilmiştir.

Teknoloji Yığını:

PyTorch: Modelin inşası ve eğitimi için kullanıldı.

Python: Projenin temel programlama dili.

Conda: Kütüphane ve ortam yönetimi için tercih edildi.

Öğrenme Stratejisi: Model, veriyi %80 eğitim ve %20 doğrulama (validation) olarak bölerek eğitilmiş; bu sayede sadece ezberlemek yerine yeni gördüğü fotoğraflarda da doğru tahmin yapma yeteneği (generalization) kazandırılmıştır.

Görselleştirme: Eğitim süreci boyunca Loss (Kayıp) grafikleri çizdirilerek modelin başarı ivmesi takip edilmiştir.
## 📊 Eğitim Performansı
![Modelin Başarı Grafiği](egitim_sonucu.png)