"""
Hızlı Başlangıç Rehberi - Face Detection OOP Projesi
Bu dosya, projeyi adım adım nasıl kullanacağınızı gösterir.
"""

# ============================================================================
# ADIM 1: GEREKLİ KÜTÜPHANELERI YÜKLE
# ============================================================================

"""
Terminal/Command Prompt'ta:

pip install tensorflow opencv-python albumentations numpy pandas matplotlib seaborn mediapipe

Eğer GPU hızlandırması istiyorsanız:
pip install tensorflow-gpu

# M1/M2 Mac için:
pip install tensorflow-macos
"""

# ============================================================================
# ADIM 2: VERİ YAPISI OLUŞTUR
# ============================================================================

"""
Proje dizininde şu klasör yapısını oluşturun:

Face Detection/
├── core.py
├── architectures.py
├── auto_labeling.py
├── analysis.py
├── example_training.py
├── inference.py
├── README.md
└── data/
    ├── images/              # Orijinal görüntüler buraya gelir
    ├── labels/              # Otomatik etiketler buraya oluşturulur
    ├── train/
    │   ├── images/
    │   └── labels/
    ├── test/
    │   ├── images/
    │   └── labels/
    └── val/
        ├── images/
        └── labels/
"""

# ============================================================================
# ADIM 3: VERİLERİ OTOMATIK OLARAK ETİKETLE
# ============================================================================

"""
Eğer 'data/images' klasöründe etiketlenmemiş görseller varsa,
otomatik olarak etiketleyebilirsiniz.

Python'da:
"""

from auto_labeling import batch_auto_label

# Otomatik etiketleme yap
stats = batch_auto_label(
    data_dir='data',
    method='mediapipe',  # 'mediapipe' veya 'haarcascade'
    confidence_threshold=0.5
)

print(f"Etiketlenen görseller: {stats}")

# ============================================================================
# ADIM 4: MODELLERİ EĞİT
# ============================================================================

"""
Komut satırından:
"""
# python example_training.py

"""
Veya Python'da:
"""

from core import DataLoader, ModelTrainer, LossFunctions
from architectures import get_detector, AVAILABLE_DETECTORS
import tensorflow as tf

# 1. Veri yükle
print("Veri yükleniyor...")
data_loader = DataLoader('data')
datasets = data_loader.get_all_datasets(img_size=(120, 120), batch_size=8)

train_dataset = datasets['train']
test_dataset = datasets['test']
val_dataset = datasets['val']

# 2. Model oluştur
print("\nModel oluşturuluyor...")
detector = get_detector('resnet50')  # 'vgg16', 'custom', 'lenet', vb.
detector.build_model()

# 3. Modeli derle ve eğit
print("\nModel eğitiliyor...")
trainer = ModelTrainer(detector, learning_rate=0.001)
trainer.compile_model(class_weight=0.5)

history = trainer.train(
    train_dataset=train_dataset,
    val_dataset=val_dataset,
    epochs=10,
    logdir='logs_resnet50'
)

# 4. Eğitim geçmişini görselleştir
trainer.plot_training_history()

# 5. Modeli kaydet
detector.save('trained_models/resnet50_detector.h5')

# ============================================================================
# ADIM 5: FARKLI MİMARİLERİ KARŞILAŞTIR
# ============================================================================

from analysis import PerformanceAnalyzer

# Çoklu model eğitimi
models_to_train = ['custom', 'vgg16', 'lenet', 'resnet50']
analyzer = PerformanceAnalyzer()
trainers = {}

for model_name in models_to_train:
    print(f"\n{model_name.upper()} eğitiliyor...")
    
    detector = get_detector(model_name)
    detector.build_model()
    
    trainer = ModelTrainer(detector, learning_rate=0.001)
    trainer.compile_model()
    
    history = trainer.train(
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        epochs=5  # Örnek için az epoch
    )
    
    trainers[model_name] = trainer
    analyzer.record_training(model_name, history)
    
    # Modeli kaydet
    detector.save(f'trained_models/{model_name}_detector.h5')

# ============================================================================
# ADIM 6: MODELLERI KARŞILAŞTIR
# ============================================================================

# Özet tablosunu yazdır
analyzer.print_summary()

# Grafikleri oluştur
analyzer.plot_loss_comparison(save_path='comparison_graphs/loss_comparison.png')
analyzer.plot_metrics_comparison(save_path='comparison_graphs/metrics.png')
analyzer.plot_convergence_speed(save_path='comparison_graphs/convergence.png')
analyzer.plot_loss_heatmap(save_path='comparison_graphs/heatmap.png')

# CSV raporu oluştur
analyzer.save_summary_csv('comparison_graphs/summary.csv')

# ============================================================================
# ADIM 7: REAL-TIME TESPIT (WEBCAM)
# ============================================================================

"""
Komut satırından:
"""
# python inference.py --source webcam --model trained_models/vgg16_detector.h5

"""
Veya Python'da:
"""

from inference import RealTimeFaceDetector

# Detector oluştur
detector = RealTimeFaceDetector(
    model_path='trained_models/vgg16_detector.h5',
    detector_type='vgg16'
)

# Webcam'dan tespit yap
# (q tuşuna basarak çık)
detector.detect_from_webcam(confidence_threshold=0.5)

# ============================================================================
# ADIM 8: GÖRÜNTÜ DOSYASINDAN TESPIT
# ============================================================================

# Tek bir görüntüyü tespit et
detector.detect_from_image(
    image_path='test_image.jpg',
    confidence_threshold=0.5,
    save_result=True
)

# ============================================================================
# ADIM 9: DİZİNDEKİ TÜM GÖRÜNTÜLERI TESPIT ET
# ============================================================================

# Batch işlem
results = detector.batch_detect_images(
    directory='images_to_detect/',
    confidence_threshold=0.5
)

print(f"İşlenen görseller: {len(results)}")

# ============================================================================
# BONUS: CUSTOM CNN TASARLAYıN
# ============================================================================

"""
architectures.py dosyasında CustomCNNDetector sınıfını örnek olarak görebilirsiniz.

Kendi mimarinizi eklemek için:

1. architectures.py'de FaceDetectorBase'den türet
2. build_model() metodunu implement et
3. get_name() metodunu implement et
4. AVAILABLE_DETECTORS sözlüğüne ekle
"""

# Örnek:
class MyCustomDetector(FaceDetectorBase):
    def build_model(self):
        # Mimarinizi tanımlayın
        pass
    
    def get_name(self):
        return "MyCustom"

# ============================================================================
# FAYDALANACAK BİLGİLER
# ============================================================================

"""
1. Veri Argümanları:
   - img_size: (120, 120) - Giriş görüntü boyutu
   - batch_size: 8 - Batch boyutu
   - shuffle_buffer: 5000 - Shuffle buffer boyutu

2. Eğitim Parametreleri:
   - learning_rate: 0.001 - Öğrenme hızı
   - epochs: 30 - Epoch sayısı
   - class_weight: 0.5 - Sınıflandırma kaybı ağırlığı

3. Model Mimarileri:
   - 'custom': Hızlı, düşük parametre (~2.5M)
   - 'lenet': Çok hafif (~44K)
   - 'alexnet': Orta (~62M)
   - 'vgg16': Ağır ama doğru (~134M)
   - 'resnet50': Denge (~25M)
   - 'xception': Verimli (~22M)

4. Güven Eşiği (confidence_threshold):
   - 0.5: Daha fazla tespit, daha fazla yanlış pozitif
   - 0.7: Dengeli
   - 0.9: Kesin tespitler

5. GPU Kontrol:
   - TensorFlow otomatik GPU kullanır
   - Yüksek bellek kullanıyorsanız batch_size'ı azaltın
"""

# ============================================================================
# HATA ÇÖZÜMÜ
# ============================================================================

"""
HATA: "MediaPipe module not found"
ÇÖZÜM: pip install mediapipe

HATA: "CUDA out of memory"
ÇÖZÜM: batch_size'ı azalt (örn: 4 yerine 2)

HATA: "Veriler bulunamadı"
ÇÖZÜM: Klasör yapısını kontrol et. aug_data klasörü gerekli.

HATA: "Model yükleme hatası"
ÇÖZÜM: custom_objects parametresini ekle:
       model = tf.keras.models.load_model(
           'model.h5',
           custom_objects={'localization_loss': LossFunctions.localization_loss}
       )
"""

print("""
═════════════════════════════════════════════════════════════════════════════
                    HIZLI BAŞLANGIÇ TAMAMLANDI! 🎉
═════════════════════════════════════════════════════════════════════════════

Sonraki adımlar:

1. Veri hazırlığı:
   - data/images/ klasörüne görseller koyun
   - python quickstart.py'de "ADIM 3" çalıştırın

2. Model eğitimi:
   - python example_training.py
   - Veya bu dosyada "ADIM 4-6" kısmını çalıştırın

3. Real-time tespit:
   - python inference.py --source webcam
   - Veya bu dosyada "ADIM 7" kısmını çalıştırın

Detaylı bilgi için README.md dosyasını okuyun.
═════════════════════════════════════════════════════════════════════════════
""")
