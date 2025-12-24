"""
Real-time Face Detection - Eğitilmiş Modeli Kullanarak
Webcam veya görüntü dosyalarında yüz tespiti
"""

import os
import sys
import cv2
import numpy as np
import tensorflow as tf
from pathlib import Path

PROJECT_DIR = r'c:\Users\PC\Desktop\Face Detection'
sys.path.insert(0, PROJECT_DIR)

from core import FaceDetectorBase
from architectures import get_detector


class RealTimeFaceDetector:
    """Real-time yüz tespit sistemi"""
    
    def __init__(self, model_path, detector_type='vgg16'):
        """
        Args:
            model_path: Eğitilmiş model dosyasının yolu
            detector_type: Kullanılacak dedektör tipi
        """
        self.detector = get_detector(detector_type)
        self.detector.load(model_path)
        self.input_size = (120, 120)
    
    def preprocess_frame(self, frame):
        """Görüntüyü işle"""
        resized = cv2.resize(frame, self.input_size)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        normalized = rgb / 255.0
        return np.expand_dims(normalized, axis=0)
    
    def detect_faces(self, frame):
        """Yüzleri tespit et"""
        processed = self.preprocess_frame(frame)
        predictions = self.detector.predict(processed)
        
        return predictions[0][0], predictions[1][0]  # confidence, bbox
    
    def draw_detections(self, frame, confidence, bbox, threshold=0.5):
        """Tespit edilen yüzleri çiz"""
        h, w, _ = frame.shape
        
        if confidence > threshold:
            # Koordinatları orijinal boyuta dönüştür
            xmin = int(bbox[0] * w)
            ymin = int(bbox[1] * h)
            xmax = int(bbox[2] * w)
            ymax = int(bbox[3] * h)
            
            # Sınırları kontrol et
            xmin = max(0, xmin)
            ymin = max(0, ymin)
            xmax = min(w, xmax)
            ymax = min(h, ymax)
            
            # Dikdörtgeni çiz
            cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), (0, 255, 0), 2)
            
            # Etiket arka planı
            cv2.rectangle(frame, (xmin, ymin - 30), (xmin + 100, ymin), 
                         (0, 255, 0), -1)
            
            # Metin ekle
            cv2.putText(frame, f'Face: {confidence:.2f}',
                       (xmin, ymin - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        
        return frame
    
    def detect_from_webcam(self, confidence_threshold=0.5, max_frames=500):
        """Webcam'dan real-time tespit yap"""
        print("\n" + "="*70)
        print("WEBCAM REAL-TIME YÜZA TESPIT")
        print("="*70)
        print("\nTalimatlar:")
        print("  • 'q' tuşuna basarak çık")
        print("  • 's' tuşuna basarak görüntü kaydet\n")
        
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("❌ Webcam açılamadı!")
            return
        
        frame_count = 0
        save_dir = os.path.join(PROJECT_DIR, 'detections')
        os.makedirs(save_dir, exist_ok=True)
        
        while cap.isOpened() and frame_count < max_frames:
            ret, frame = cap.read()
            
            if not ret:
                break
            
            # Tespit yap
            confidence, bbox = self.detect_faces(frame)
            
            # Sonuçları çiz
            frame = self.draw_detections(frame, confidence, bbox, confidence_threshold)
            
            # FPS hesapla
            frame_count += 1
            
            # Görüntüyü göster
            cv2.imshow('Face Detection', frame)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                print("\nÇıkılıyor...")
                break
            elif key == ord('s'):
                filename = os.path.join(save_dir, f'detection_{frame_count}.jpg')
                cv2.imwrite(filename, frame)
                print(f"✓ Kaydedildi: {filename}")
        
        cap.release()
        cv2.destroyAllWindows()
        
        print(f"✓ {frame_count} frame işlendi")
    
    def detect_from_image(self, image_path, confidence_threshold=0.5, 
                         save_result=True):
        """Görüntü dosyasından tespit yap"""
        print(f"\nGörüntü işleniyor: {image_path}")
        
        if not os.path.exists(image_path):
            print(f"❌ Dosya bulunamadı: {image_path}")
            return
        
        frame = cv2.imread(image_path)
        if frame is None:
            print(f"❌ Görüntü okunamadı: {image_path}")
            return
        
        # Tespit yap
        confidence, bbox = self.detect_faces(frame)
        
        # Sonuçları çiz
        result_frame = self.draw_detections(frame, confidence, bbox, 
                                           confidence_threshold)
        
        # Sonucu göster
        cv2.imshow('Detection Result', result_frame)
        print(f"\nTespit Sonucu:")
        print(f"  • Güven Skoru: {float(confidence):.4f}")
        print(f"  • BBox: [{float(bbox[0]):.4f}, {float(bbox[1]):.4f}, "
              f"{float(bbox[2]):.4f}, {float(bbox[3]):.4f}]")
        
        # Kaydet
        if save_result:
            result_path = image_path.replace('.jpg', '_detected.jpg')
            cv2.imwrite(result_path, result_frame)
            print(f"\n✓ Sonuç kaydedildi: {result_path}")
        
        print("\nKapatmak için bir tuşa basın...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    
    def batch_detect_images(self, directory, confidence_threshold=0.5):
        """Dizindeki tüm görüntüleri tespit et"""
        print(f"\nDizin taranıyor: {directory}")
        
        image_files = list(Path(directory).glob('*.jpg')) + \
                     list(Path(directory).glob('*.png'))
        
        if not image_files:
            print("❌ Görüntü dosyası bulunamadı!")
            return
        
        results = []
        
        for image_path in image_files:
            frame = cv2.imread(str(image_path))
            if frame is None:
                continue
            
            confidence, bbox = self.detect_faces(frame)
            
            result_frame = self.draw_detections(frame, confidence, bbox, 
                                               confidence_threshold)
            
            # Sonuçları kaydet
            output_path = str(image_path).replace('.jpg', '_detected.jpg')
            cv2.imwrite(output_path, result_frame)
            
            results.append({
                'image': str(image_path),
                'confidence': float(confidence),
                'bbox': [float(x) for x in bbox]
            })
            
            print(f"  ✓ {image_path.name}: Güven={float(confidence):.4f}")
        
        print(f"\n✓ {len(results)} görüntü işlendi")
        return results


def main():
    """Ana fonksiyon"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Real-time Face Detection')
    parser.add_argument('--model', type=str, 
                       default=os.path.join(PROJECT_DIR, 'trained_models/vgg16_detector.h5'),
                       help='Eğitilmiş model dosyasının yolu')
    parser.add_argument('--type', type=str, default='vgg16',
                       help='Dedektör tipi: custom, vgg16, resnet50, vb.')
    parser.add_argument('--source', type=str, default='webcam',
                       choices=['webcam', 'image', 'directory'],
                       help='Giriş kaynağı')
    parser.add_argument('--input', type=str, 
                       help='Görüntü veya dizin yolu (--source image/directory için)')
    parser.add_argument('--confidence', type=float, default=0.5,
                       help='Güven eşiği (0-1)')
    
    args = parser.parse_args()
    
    # Model yükleme kontrolü
    if not os.path.exists(args.model):
        print(f"⚠️  Model bulunamadı: {args.model}")
        print(f"Lütfen önce modeli eğitin: python example_training.py")
        return
    
    print("="*70)
    print("REAL-TIME FACE DETECTION")
    print("="*70)
    
    # Dedektörü oluştur
    detector = RealTimeFaceDetector(args.model, detector_type=args.type)
    
    # Kullanım moduna göre çalıştır
    if args.source == 'webcam':
        detector.detect_from_webcam(confidence_threshold=args.confidence)
    
    elif args.source == 'image':
        if not args.input:
            print("❌ Görüntü yolu belirtilmedi! (--input)")
            return
        detector.detect_from_image(args.input, 
                                  confidence_threshold=args.confidence)
    
    elif args.source == 'directory':
        if not args.input:
            print("❌ Dizin yolu belirtilmedi! (--input)")
            return
        detector.batch_detect_images(args.input, 
                                     confidence_threshold=args.confidence)


if __name__ == "__main__":
    # Örnek kullanımlar (argparse olmadan):
    
    # 1. Webcam'dan real-time tespit:
    # detector = RealTimeFaceDetector('trained_models/vgg16_detector.h5')
    # detector.detect_from_webcam(confidence_threshold=0.5)
    
    # 2. Görüntü dosyasından tespit:
    # detector.detect_from_image('path/to/image.jpg')
    
    # 3. Dizindeki tüm görüntüleri tespit:
    # results = detector.batch_detect_images('path/to/images')
    
    # Argparse ile çalıştırmak için:
    main()
