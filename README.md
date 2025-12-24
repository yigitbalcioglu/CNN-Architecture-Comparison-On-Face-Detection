# Face Detection OOP Projesi - Yüz Tespit Sistemi

Bu proje, Object-Oriented Programming (OOP) yapısında tasarlanmış, popüler CNN mimarilerini karşılaştıran ve otomatik etiketleme özelliğine sahip bir yüz tespit sistemidir.

## 📁 Proje Yapısı

```
Face Detection/
├── core.py                 # OOP temel sınıfları
├── architectures.py        # CNN mimarileri (VGG16, ResNet50, Custom, vb.)
├── auto_labeling.py       # Otomatik etiketleme sistemi
├── analysis.py            # Model analizi ve karşılaştırması
├── example_training.py    # Eğitim örneği
├── inference.py           # Real-time tespit ve inference
├── data/                  # Veri dosyaları
│   ├── images/           # Orijinal görüntüler
│   ├── labels/           # JSON etiketler
│   └── aug_data/         # Augmented veriler
├── trained_models/       # Eğitilmiş modeller
├── comparison_graphs/    # Karşılaştırma grafikleri
└── README.md            # Bu dosya
```

## 🎯 Temel Özellikler

### 1. **OOP Yapısı** (core.py)
- `DataLoader`: Veri yükleme ve dataset oluşturma
- `ImageAugmenter`: Görüntü augmentation işlemleri
- `FaceDetectorBase`: Tüm modeller için temel sınıf
- `ModelTrainer`: Eğitim yöneticisi
- `ModelComparator`: Model karşılaştırması
- `LossFunctions`: Özel loss fonksiyonları

### 2. **CNN Mimarileri** (architectures.py)

Aşağıdaki mimariler desteklenmektedir:

| Mimari | Parametre Sayısı | Açıklama |
|--------|------------------|---------|
| **VGG16** | ~134M | Transfer learning ile pre-trained |
| **ResNet50** | ~25M | Residual connections ile derin ağ |
| **Xception** | ~22M | Depthwise separable convolutions |
| **LeNet** | ~44K | Hafif ve hızlı mimari |
| **AlexNet** | ~62M | Klasik derin öğrenme mimarisi |
| **CustomCNN** | ~2.5M | Özel tasarlanmış hafif mimari |

### 3. **Otomatik Etiketleme** (auto_labeling.py)
- MediaPipe Face Detection kullanarak otomatik yüz tespiti
- Haar Cascade alternatifi
- JSON formatında etiket oluşturma
- Toplu etiketleme ve görselleştirme

### 4. **Model Analizi** (analysis.py)
- Loss karşılaştırması
- Metrikleri karşılaştırma (bar chart)
- Inference hızı ölçümü
- Yakınsama hızı analizi
- Heatmap görselleştirmesi
- CSV raporu oluşturma

## 🚀 Hızlı Başlangıç

### 1. Gerekli Kütüphaneleri Yükle

```bash
pip install tensorflow opencv-python albumentations numpy pandas matplotlib seaborn mediapipe
```

### 2. Otomatik Etiketleme (İsteğe Bağlı)

Eğer `data/images` dizininde etiketlenmemiş görseller varsa:

```python
from auto_labeling import batch_auto_label

batch_auto_label('data', method='mediapipe')
```

### 3. Modelleri Eğit

```bash
python example_training.py
```

Bu script:
- Veri setlerini yükler
- 6 farklı CNN mimarisini oluşturur
- Her modeli eğitir
- Performans karşılaştırması yapar
- Grafikleri oluşturur
- Modelleri kaydeder

### 4. Real-time Tespit

**Webcam'dan:**
```bash
python inference.py --source webcam --model trained_models/vgg16_detector.h5
```

**Görüntü dosyasından:**
```bash
python inference.py --source image --input path/to/image.jpg --model trained_models/vgg16_detector.h5
```

**Dizindeki tüm görüntülerden:**
```bash
python inference.py --source directory --input path/to/images/ --model trained_models/vgg16_detector.h5
```

## 📊 Model Karşılaştırması

`example_training.py` çalıştırdıktan sonra şu grafikler oluşturulur:

1. **loss_comparison.png** - Tüm modellerin loss eğrileri
2. **metrics_comparison.png** - Final loss, best epoch vb. metrikleri
3. **convergence_speed.png** - Modellerin yakınsama hızı
4. **loss_heatmap.png** - Loss heatmap görselleştirmesi
5. **model_comparison_summary.csv** - Detaylı özet raporu

## 💾 Veri Formatı

### Görüntü Yapısı
```
data/
├── train/
│   ├── images/
│   │   ├── image1.jpg
│   │   └── image2.jpg
│   └── labels/
│       ├── image1.json
│       └── image2.json
├── test/
└── val/
```

### JSON Etiket Formatı
```json
{
  "image": "image1.jpg",
  "bbox": [0.1, 0.2, 0.5, 0.7],
  "class": 1
}
```

BBox koordinatları: `[xmin, ymin, xmax, ymax]` (0-1 arası normalize)

## 📈 Eğitim Stratejisi

```python
from core import DataLoader, ModelTrainer
from architectures import get_detector

# 1. Veri yükle
data_loader = DataLoader('data')
datasets = data_loader.get_all_datasets()

# 2. Model oluştur
detector = get_detector('resnet50')
detector.build_model()

# 3. Eğit
trainer = ModelTrainer(detector, learning_rate=0.001)
trainer.compile_model()
history = trainer.train(
    datasets['train'],
    datasets['val'],
    epochs=30
)

# 4. Visualize
trainer.plot_training_history()
```

## 🔍 Inference Örneği

```python
from inference import RealTimeFaceDetector
import cv2

# Model yükle
detector = RealTimeFaceDetector(
    'trained_models/vgg16_detector.h5',
    detector_type='vgg16'
)

# Görüntüyü oku
frame = cv2.imread('test_image.jpg')

# Tespit yap
confidence, bbox = detector.detect_faces(frame)

# Sonuçları çiz
result = detector.draw_detections(frame, confidence, bbox, threshold=0.5)

cv2.imshow('Result', result)
cv2.waitKey(0)
```

## 📋 Sınıf Referansı

### DataLoader
```python
loader = DataLoader('data')
datasets = loader.get_all_datasets(img_size=(120, 120), batch_size=8)
```

### FaceDetectorBase (Tüm mimariler için)
```python
detector = get_detector('custom')
detector.build_model()
detector.summary()
detector.save('model.h5')
detector.load('model.h5')
predictions = detector.predict(images)
```

### ModelTrainer
```python
trainer = ModelTrainer(detector, learning_rate=0.001)
trainer.compile_model()
history = trainer.train(train_set, val_set, epochs=30)
trainer.plot_training_history()
```

### PerformanceAnalyzer
```python
analyzer = PerformanceAnalyzer()
analyzer.record_training('vgg16', history)
analyzer.plot_loss_comparison()
analyzer.plot_metrics_comparison()
analyzer.print_summary()
analyzer.save_summary_csv('summary.csv')
```

### AutomaticLabelingSystem
```python
labeler = AutomaticLabelingSystem(method='mediapipe')
faces = labeler.detect_faces(image)
stats = labeler.label_directory('images/', 'labels/')
```

## ⚡ İpuçları ve Optimizasyon

### GPU Hızlandırması
```python
import tensorflow as tf

# GPU bellek büyümesini etkinleştir
gpus = tf.config.experimental.list_physical_devices('GPU')
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)
```

### Batch Processing
Büyük veri setleri için DataLoader otomatik olarak batch işler ve prefetch kullanır.

### Model Seçimi
- **Hız İçin**: LeNet, AlexNet, CustomCNN
- **Doğruluk İçin**: ResNet50, Xception, VGG16
- **Denge İçin**: CustomCNN, ResNet50

## 🐛 Sorun Giderme

### MediaPipe Hatası
```bash
pip install mediapipe --upgrade
```

### GPU Memory Error
```python
# Batch size'ı azalt
datasets = data_loader.get_all_datasets(batch_size=4)
```

### Veri Bulunamadı
Klasör yapısını kontrol edin. `aug_data` klasörü gereklidir.

## 📝 Yapılacak İşlemler Özeti

- ✅ OOP yapısını tasarla
- ✅ CNN mimarilerini ekle
- ✅ Otomatik etiketleme sistemi
- ✅ Model karşılaştırması
- ✅ Inference ve real-time tespit

## 🔄 Workflow Örneği

```bash
# 1. Eğitim
python example_training.py

# 2. Sonuçları kontrol et
# comparison_graphs/ klasörünü aç

# 3. Best model ile tespit yap
python inference.py --source webcam
```

## 📚 Referanslar

- TensorFlow/Keras: https://www.tensorflow.org/
- MediaPipe: https://google.github.io/mediapipe/
- Albumentations: https://albumentations.ai/
- OpenCV: https://opencv.org/

## 📄 Lisans

Bu proje eğitim amaçlı hazırlanmıştır.

---

**Son Güncelleme**: Aralık 2025
