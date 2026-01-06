import os
# Çakışma hatasını görmezden gelmek için bu satırı ekliyoruz:
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
from torchvision import transforms
from PIL import Image
# ... (kodun geri kalanı aynı kalsın)
import torch
from torchvision import transforms
from PIL import Image
import os
from model import PotatoCNN # Model dosyanın adı neyse o (Örn: PlantCNN)

# 1. Cihaz Ayarı
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 2. Sınıf İsimleri (Klasör sırasına göre yazmalısın)
# Veri setindeki klasör isimlerini buraya tam olarak yaz:
class_names = ['Bacterial leaf blight', 'Brown spot', 'Leaf smut']

# 3. Modeli Yükle
model = PotatoCNN(num_classes=len(class_names))
model.load_state_dict(torch.load("bitki_modeli.pth"))
model.to(device)
model.eval() # Modeli değerlendirme moduna al

# 4. Görüntü Ön İşleme Fonksiyonu
def predict_image(image_path):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    image = Image.open(image_path).convert('RGB')
    image = transform(image).unsqueeze(0).to(device) # Batch boyutu ekle
    
    with torch.no_grad():
        outputs = model(image)
        _, predicted = torch.max(outputs, 1)
        
    return class_names[predicted.item()]

# 5. TEST ET
# Klasörüne 'test_resmi.jpg' adında bir fotoğraf koy ve çalıştır
test_dosyasi = "test_resmi.jpg" 

if os.path.exists(test_dosyasi):
    sonuc = predict_image(test_dosyasi)
    print(f"🤖 Modelin Tahmini: {sonuc}")
else:
    print(f"❌ '{test_dosyasi}' bulunamadı! Lütfen bir fotoğraf ekleyin.")