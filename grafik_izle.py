import matplotlib.pyplot as plt
import os

# DLL hatasını engellemek için (Sarı çizgileri takma, bu çalışacaktır)
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# 1. Terminaldeki Loss (Kayıp) değerlerini buraya sırayla yaz
# Örnek: [0.85, 0.70, 0.55, 0.40, 0.30, 0.25, 0.20, 0.18, 0.15, 0.12]
kayiplar = [5.8014,1.5366, 0.7828 ,0.6107 ,0.4344 , 0.3518, 0.2950,0.1602 , 0.1960, 0.0879] # <-- BURAYI GÜNCELLE

# 2. Epoch sayıları (1'den 10'a kadar)
donemler = list(range(1, len(kayiplar) + 1))

# 3. Grafik Çizimi
plt.figure(figsize=(8, 5))
plt.plot(donemler, kayiplar, marker='o', linestyle='-', color='red', label='Eğitim Kaybı (Loss)')

# Grafik Süslemeleri (Achievement için önemli)
plt.title('Model Eğitim Performansı', fontsize=14)
plt.xlabel('Epoch (Eğitim Adımı)', fontsize=12)
plt.ylabel('Hata Oranı (Loss)', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.7)
plt.legend()

# 4. Kaydet ve Göster
plt.savefig('egitim_sonucu.png')
print("✅ Grafik 'egitim_sonucu.png' adıyla kaydedildi. Klasörünü kontrol et!")
plt.show()