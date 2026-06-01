# Yapay Sinir Ağları ile El Yazısı Rakam Tanıma (MATLAB)

Bu proje, MATLAB R2025b ortamında el yazısı rakamları (0-9) yüksek doğrulukla tanımak için geliştirilmiş bir **Yapay Sinir Ağı (ANN)** modelidir. Projede hiçbir ek kütüphane kullanılmamış, tamamen yerleşik Pattern Recognition mimarisi tercih edilmiştir.

## 📊 Model Mimarisi & Veri Seti
- **Veri Seti:** 5000 adet 28x28 piksel el yazısı rakam fotoğrafı
- **Giriş Katmanı:** 784 Nöron (Düzleştirilmiş pikseller)
- **Gizli Katman:** 20 Nöron (Sigmoid Aktivasyon)
- **Çıkış Katmanı:** 10 Nöron (0-9 Sınıfları)
- **Veri Dağılımı:** %70 Eğitim, %15 Doğrulama, %15 Test

## 📈 Sonuçlar
Model eğitimi Erken Durdurma (Early Stopping) mekanizmasıyla optimize edilmiş ve aşırı öğrenme (overfitting) engellenmiştir.

### performangs grafiği (Confusion Matrix)
<p align="center">
  <img src="doc/performance.png" width="600" alt="Performance Plot">
</p>
### ROC Eğrisi
*Buraya arayüzden aldığın ROC görselini ekleyebilirsin*
<p align="center">
  <img src="doc/roc-curve.png" width="600" alt="ROC Curve">
</p>
## 💻 Nasıl Çalıştırılır?
1. MATLAB'i açın.
2. `src/train_nn.m` dosyasını çalıştırın.
