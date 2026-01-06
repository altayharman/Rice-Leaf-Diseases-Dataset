import torch
from torchvision import transforms
from PIL import Image
from model import PotatoCNN # veya RiceCNN

# 1. Modeli ve Ağırlıkları Yükle
model = PotatoCNN(num_classes=3)
model.load_state_dict(torch.load("bitki_modeli.pth"))
model.eval()

# 2. Görseli Hazırla
def predict(image_path):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])
    img = Image.open(image_path)
    img = transform(img).unsqueeze(0) # Batch boyutu ekle
    
    with torch.no_grad():
        output = model(img)
        _, predicted = torch.max(output, 1)
        return predicted.item()

# Örnek kullanım:
# print(predict('test_resmi.jpg'))