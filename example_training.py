"""
Face Detection OOP Projesi - Örnek Kullanım
Veri yükleme, model eğitimi ve model karşılaştırması
"""

import os
import sys
from pathlib import Path

# Proje dizinini ekle
PROJECT_DIR = r'c:\Users\PC\Desktop\Face Detection'
sys.path.insert(0, PROJECT_DIR)

import tensorflow as tf
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from core import DataLoader, ModelTrainer, LossFunctions
from architectures import get_detector, AVAILABLE_DETECTORS
from analysis import PerformanceAnalyzer
from auto_labeling import batch_auto_label, visualize_labels


def setup_environment():
    """Ortam ayarlarını yap"""
    # GPU bellek büyümesini sınırla
    gpus = tf.config.experimental.list_physical_devices('GPU')
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    
    print("="*70)
    print("FACE DETECTION OOP PROJESİ - ÖRNEK KULLANIM")
    print("="*70)
    print(f"\nTensorFlow Version: {tf.__version__}")
    print(f"Mevcut CNN Mimarileri: {list(AVAILABLE_DETECTORS.keys())}")
    print(f"Proje Dizini: {PROJECT_DIR}\n")


def auto_label_images():
    """Görüntüleri otomatik olarak etiketle"""
    print("\n" + "="*70)
    print("ADIM 1: OTOMATIK GÖRÜNTÜ ETİKETLEME")
    print("="*70)
    
    data_dir = os.path.join(PROJECT_DIR, 'data')
    images_dir = os.path.join(data_dir, 'images')
    
    if not os.path.exists(images_dir):
        print(f"\n⚠️  Görüntü dizini bulunamadı: {images_dir}")
        print("Lütfen önce görüntülerinizi yükleyin.")
        return False
    
    try:
        print("\nMediaPipe ile otomatik etiketleme başlatılıyor...")
        stats = batch_auto_label(data_dir, method='mediapipe', 
                                confidence_threshold=0.5)
        
        print("\n📊 ETİKETLEME ÖZETİ:")
        for partition, stat in stats.items():
            print(f"\n  {partition.upper()}:")
            print(f"    • Toplam: {stat['total']}")
            print(f"    • Etiketlenen: {stat['labeled']}")
            print(f"    • Yüz Bulunamayan: {stat['no_face_detected']}")
            if stat['errors']:
                print(f"    • Hatalar: {len(stat['errors'])}")
        
        return True
    except ImportError:
        print("\n❌ MediaPipe yüklü değil!")
        print("Yüklemek için: pip install mediapipe")
        return False
    except Exception as e:
        print(f"\n❌ Etiketleme sırasında hata: {e}")
        return False


def load_datasets():
    """Veri setlerini yükle"""
    print("\n" + "="*70)
    print("ADIM 2: VERİ SETLERINI YÜKLE")
    print("="*70)
    
    data_dir = os.path.join(PROJECT_DIR, 'data')
    
    try:
        print("\nDataLoader sınıfı ile veriler yükleniyor...")
        data_loader = DataLoader(data_dir)
        datasets = data_loader.get_all_datasets(img_size=(120, 120), batch_size=8)
        
        print("\n✓ Dataset'ler başarıyla yüklendi!")
        print(f"  • Train: {datasets['train']}")
        print(f"  • Test:  {datasets['test']}")
        print(f"  • Val:   {datasets['val']}")
        
        return datasets
    except Exception as e:
        print(f"\n❌ Dataset yükleme sırasında hata: {e}")
        return None


def build_architectures():
    """Farklı CNN mimarilerini oluştur"""
    print("\n" + "="*70)
    print("ADIM 3: CNN MİMARİLERİNİ OLUŞTUR")
    print("="*70)
    
    architectures_to_test = ['custom', 'vgg16', 'lenet', 'resnet50', 'xception']
    detectors = {}
    
    print("\nMimariler oluşturuluyor...\n")
    
    for arch_name in architectures_to_test:
        try:
            detector = get_detector(arch_name)
            detector.build_model()
            detectors[arch_name] = detector
            
            # Model parametrelerini say
            num_params = detector.model.count_params()
            print(f"  ✓ {arch_name.upper():12} - {num_params:,} parametre")
        except Exception as e:
            print(f"  ✗ {arch_name.upper():12} - Hata: {str(e)[:40]}")
    
    print(f"\n✓ Toplam {len(detectors)} mimari başarıyla oluşturuldu")
    return detectors


def show_model_summary(detector, arch_name):
    """Model mimarisinin özet bilgisini göster"""
    print(f"\n{arch_name.upper()} MİMARİSİ ÖZETI:")
    print("="*70)
    detector.summary()


def train_single_model(detector, arch_name, datasets, epochs=3):
    """Tek bir modeli eğit"""
    print(f"\n{arch_name.upper()} EĞİTİMİ BAŞLATILIYOR...")
    print("-"*70)
    
    try:
        trainer = ModelTrainer(detector, learning_rate=0.001)
        trainer.compile_model(class_weight=0.5)
        
        logdir = os.path.join(PROJECT_DIR, f'logs_{arch_name}')
        
        print(f"Epoch sayısı: {epochs}")
        print(f"Learning rate: 0.001")
        print(f"Batch size: 8\n")
        
        history = trainer.train(
            train_dataset=datasets['train'],
            val_dataset=datasets['val'],
            epochs=epochs,
            logdir=logdir
        )
        
        print(f"\n✓ {arch_name.upper()} eğitimi tamamlandı!")
        
        return trainer, history
    except Exception as e:
        print(f"\n❌ Eğitim sırasında hata: {e}")
        return None, None


def train_all_models(detectors, datasets, epochs=3):
    """Tüm modelleri eğit"""
    print("\n" + "="*70)
    print(f"ADIM 4: TÜM MODELLERİ EĞİT ({epochs} EPOCH)")
    print("="*70)
    
    trainers = {}
    histories = {}
    
    for arch_name, detector in detectors.items():
        trainer, history = train_single_model(
            detector, arch_name, datasets, epochs=epochs
        )
        if history is not None:
            trainers[arch_name] = trainer
            histories[arch_name] = history
    
    print(f"\n✓ {len(histories)} model başarıyla eğitildi")
    return trainers, histories


def compare_models(histories):
    """Modelleri karşılaştır ve analiz et"""
    print("\n" + "="*70)
    print("ADIM 5: MODELLERİ KARŞILAŞTIR")
    print("="*70)
    
    analyzer = PerformanceAnalyzer()
    
    # Her model için sonuçları kaydet
    for model_name, history in histories.items():
        analyzer.record_training(model_name, history)
        print(f"  ✓ {model_name.upper()} sonuçları kaydedildi")
    
    # Özet tablosunu yazdır
    print("\n")
    analyzer.print_summary()
    
    # Grafikleri oluştur
    print("\nGrafikleri oluşturuluyor...\n")
    
    graphs_dir = os.path.join(PROJECT_DIR, 'comparison_graphs')
    os.makedirs(graphs_dir, exist_ok=True)
    
    print("  1. Loss Karşılaştırma Grafiği...")
    analyzer.plot_loss_comparison(
        save_path=os.path.join(graphs_dir, 'loss_comparison.png')
    )
    
    print("  2. Metrikleri Karşılaştırma Grafiği...")
    analyzer.plot_metrics_comparison(
        save_path=os.path.join(graphs_dir, 'metrics_comparison.png')
    )
    
    print("  3. Yakınsama Hızı Grafiği...")
    analyzer.plot_convergence_speed(
        save_path=os.path.join(graphs_dir, 'convergence_speed.png')
    )
    
    print("  4. Loss Heatmap...")
    analyzer.plot_loss_heatmap(
        save_path=os.path.join(graphs_dir, 'loss_heatmap.png')
    )
    
    # CSV olarak kaydet
    csv_path = os.path.join(graphs_dir, 'model_comparison_summary.csv')
    analyzer.save_summary_csv(csv_path)
    
    print(f"\n✓ Tüm grafikler kaydedildi: {graphs_dir}")
    print(f"✓ Özet CSV: {csv_path}")
    
    return analyzer


def save_models(trainers):
    """Eğitilmiş modelleri kaydet"""
    print("\n" + "="*70)
    print("ADIM 6: MODELLERİ KAYDET")
    print("="*70)
    
    models_dir = os.path.join(PROJECT_DIR, 'trained_models')
    os.makedirs(models_dir, exist_ok=True)
    
    for arch_name, trainer in trainers.items():
        try:
            model_path = os.path.join(models_dir, f'{arch_name}_detector.h5')
            trainer.detector.save(model_path)
            print(f"  ✓ {arch_name.upper()} kaydedildi: {model_path}")
        except Exception as e:
            print(f"  ✗ {arch_name.upper()} kaydedilemedi: {e}")


def main():
    """Ana fonksiyon"""
    setup_environment()
    
    # Adım 1: Otomatik etiketleme
    labeling_success = auto_label_images()
    if not labeling_success:
        print("\nEtiketleme başarısız. Önceden etiketlenmiş veriler kullanılacak...")
    
    # Adım 2: Veri setlerini yükle
    datasets = load_datasets()
    if datasets is None:
        print("\n❌ Veriler yüklenemedi. Çıkılıyor...")
        return
    
    # Adım 3: Mimarileri oluştur
    detectors = build_architectures()
    if not detectors:
        print("\n❌ Mimariler oluşturulamadı. Çıkılıyor...")
        return
    
    # Mimarilerin bir tanesini incele
    print("\n" + "="*70)
    show_model_summary(detectors['custom'], 'custom')
    print("="*70)
    
    # Adım 4: Modelleri eğit
    # Not: Örnek için 2 epoch ile sınırlıyoruz. Gerçek projelerde daha fazla epoch kullanın
    EPOCHS = 2  # Değiştirilebilir
    trainers, histories = train_all_models(detectors, datasets, epochs=EPOCHS)
    
    if not histories:
        print("\n❌ Hiçbir model başarıyla eğitilemedi. Çıkılıyor...")
        return
    
    # Adım 5: Modelleri karşılaştır
    analyzer = compare_models(histories)
    
    # Adım 6: Modelleri kaydet
    save_models(trainers)
    
    # Sonuç
    print("\n" + "="*70)
    print("✓ PROJE TAMAMLANDI!")
    print("="*70)
    print(f"\n📁 Kaydedilen Dosyalar:")
    print(f"   • Modeller: {os.path.join(PROJECT_DIR, 'trained_models')}")
    print(f"   • Grafikler: {os.path.join(PROJECT_DIR, 'comparison_graphs')}")
    print(f"   • Loglar: {os.path.join(PROJECT_DIR, 'logs_*')}")
    print("\n")


if __name__ == "__main__":
    main()
