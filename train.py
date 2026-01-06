import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
import matplotlib.pyplot as plt
import os

# 1. Windows DLL Çakışma Hatası Çözümü
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# 2. Model dosyanı (PotatoCNN) içe aktar
# Not: model.py dosyanın aynı klasörde olduğundan emin ol
from model import PotatoCNN 

# 3. Ayarlar ve Cihaz Seçimi
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
batch_size = 32
epochs = 10
learning_rate = 0.001

# 4. Veri Ön İşleme ve Yükleme
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Veri setinin ana klasörü (İmajların olduğu 'data' klasörü)
full_dataset = datasets.ImageFolder(root='data', transform=transform)

# Veriyi %80 Eğitim, %20 Doğrulama olarak böl
train_size = int(0.8 * len(full_dataset))
val_size = len(full_dataset) - train_size
train_data, val_data = random_split(full_dataset, [train_size, val_size])

train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)

# 5. Model, Kayıp Fonksiyonu ve Optimizer
num_classes = len(full_dataset.classes)
model = PotatoCNN(num_classes=num_classes).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

# 6. Sonuçları Kaydetmek İçin Listeler
train_losses = []
val_losses = []

print(f"Eğitim {device} üzerinde başlıyor...")

# 7. EĞİTİM DÖNGÜSÜ
for epoch in range(epochs):
    # --- EĞİTİM AŞAMASI ---
    model.train()
    running_train_loss = 0.0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_train_loss += loss.item()
    
    # --- DOĞRULAMA AŞAMASI ---
    model.eval()
    running_val_loss = 0.0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            running_val_loss += loss.item()
            
    # Ortalama kayıpları kaydet
    avg_train_loss = running_train_loss / len(train_loader)
    avg_val_loss = running_val_loss / len(val_loader)
    
    train_losses.append(avg_train_loss)
    val_losses.append