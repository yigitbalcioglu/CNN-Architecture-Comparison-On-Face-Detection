"""
Otomatik Etiketleme Sistemi - Yüz Tespiti
MediaPipe ve Haar Cascade kullanan otomatik bbox etiketleme
"""

import cv2
import json
import os
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional, Dict
import mediapipe as mp


class AutomaticLabelingSystem:
    """Otomatik etiketleme sistemi"""
    
    def __init__(self, method: str = 'mediapipe'):
        """
        Args:
            method: 'mediapipe' veya 'haarcascade'
        """
        self.method = method.lower()
        
        if self.method == 'mediapipe':
            self.face_detection = mp.solutions.face_detection.FaceDetection(
                model_selection=0, min_detection_confidence=0.5
            )
        elif self.method == 'haarcascade':
            cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            self.face_cascade = cv2.CascadeClassifier(cascade_path)
        else:
            raise ValueError(f"Bilinmeyen method: {method}")
    
    def detect_faces_mediapipe(self, image: np.ndarray) -> List[Dict]:
        """MediaPipe ile yüz tespiti yap"""
        h, w, c = image.shape
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.face_detection.process(rgb_image)
        
        faces = []
        if results.detections:
            for detection in results.detections:
                bbox = detection.location_data.bounding_box
                
                # Normalleştirilmiş koordinatları pixel koordinatlarına dönüştür
                xmin = int(bbox.xmin * w)
                ymin = int(bbox.ymin * h)
                xmax = int((bbox.xmin + bbox.width) * w)
                ymax = int((bbox.ymin + bbox.height) * h)
                
                # Sınırları kontrol et
                xmin = max(0, xmin)
                ymin = max(0, ymin)
                xmax = min(w, xmax)
                ymax = min(h, ymax)
                
                if xmax > xmin and ymax > ymin:
                    faces.append({
                        'bbox': [xmin, ymin, xmax, ymax],
                        'confidence': detection.score[0]
                    })
        
        return faces
    
    def detect_faces_haarcascade(self, image: np.ndarray) -> List[Dict]:
        """Haar Cascade ile yüz tespiti yap"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces_rect = self.face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
        )
        
        faces = []
        for (x, y, w, h) in faces_rect:
            faces.append({
                'bbox': [x, y, x + w, y + h],
                'confidence': 0.8  # Haar Cascade güven skoru
            })
        
        return faces
    
    def detect_faces(self, image: np.ndarray) -> List[Dict]:
        """Yapılandırılan yönteme göre yüz tespiti yap"""
        if self.method == 'mediapipe':
            return self.detect_faces_mediapipe(image)
        else:
            return self.detect_faces_haarcascade(image)
    
    def create_label_json(self, image_path: str, faces: List[Dict]) -> Dict:
        """Tespit edilen yüzler için LabelMe formatında JSON oluştur"""
        h, w, _ = cv2.imread(image_path).shape
        
        shapes = []
        for face in faces:
            xmin, ymin, xmax, ymax = face['bbox']
            
            shapes.append({
                'label': 'face',
                'points': [[xmin, ymin], [xmax, ymax]],
                'group_id': None,
                'description': '',
                'shape_type': 'rectangle',
                'flags': {}
            })
        
        label_data = {
            'version': '5.0.1',
            'flags': {},
            'shapes': shapes,
            'imagePath': os.path.basename(image_path),
            'imageData': None,
            'imageHeight': h,
            'imageWidth': w
        }
        
        return label_data
    
    def label_directory(self, image_dir: str, output_dir: str, 
                       confidence_threshold: float = 0.5,
                       skip_existing: bool = True) -> Dict:
        """
        Bir dizindeki tüm görüntüleri otomatik olarak etiketle
        
        Args:
            image_dir: Görüntülerin bulunduğu dizin
            output_dir: Etiketlerin kaydedileceği dizin
            confidence_threshold: Minimum güven skoru
            skip_existing: Zaten etiketlenmiş dosyaları atla
        
        Returns:
            İstatistikler sözlüğü
        """
        image_dir = Path(image_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        stats = {
            'total': 0,
            'labeled': 0,
            'no_face_detected': 0,
            'errors': []
        }
        
        for image_file in image_dir.glob('*.jpg'):
            stats['total'] += 1
            
            try:
                # Etiket dosyası kontrol et
                label_file = output_dir / f"{image_file.stem}.json"
                if skip_existing and label_file.exists():
                    stats['labeled'] += 1
                    continue
                
                # Görüntüyü oku
                image = cv2.imread(str(image_file))
                if image is None:
                    stats['errors'].append(f"Görüntü okunamadı: {image_file.name}")
                    continue
                
                # Yüzleri tespit et
                faces = self.detect_faces(image)
                
                # Güven skoru filtrelemesi
                faces = [f for f in faces if f['confidence'] >= confidence_threshold]
                
                # Etiket oluştur
                label_data = self.create_label_json(str(image_file), faces)
                
                # Etiket dosyasını kaydet
                with open(label_file, 'w') as f:
                    json.dump(label_data, f, indent=2)
                
                stats['labeled'] += 1
                
                if len(faces) == 0:
                    stats['no_face_detected'] += 1
                
            except Exception as e:
                stats['errors'].append(f"{image_file.name}: {str(e)}")
        
        return stats
    
    def preview_labels(self, image_path: str, label_path: str,
                      show_confidence: bool = True):
        """Görüntü ve etiketlerini önizle"""
        import matplotlib.pyplot as plt
        
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        with open(label_path, 'r') as f:
            label_data = json.load(f)
        
        for shape in label_data['shapes']:
            if shape['shape_type'] == 'rectangle':
                points = shape['points']
                xmin, ymin = int(points[0][0]), int(points[0][1])
                xmax, ymax = int(points[1][0]), int(points[1][1])
                
                cv2.rectangle(image, (xmin, ymin), (xmax, ymax), (255, 0, 0), 2)
                cv2.putText(image, shape['label'], (xmin, ymin - 10),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)
        
        plt.figure(figsize=(12, 8))
        plt.imshow(image)
        plt.title(f"Etiketleme: {os.path.basename(image_path)}")
        plt.axis('off')
        plt.tight_layout()
        plt.show()


def batch_auto_label(data_dir: str, method: str = 'mediapipe',
                     confidence_threshold: float = 0.5):
    """
    Train, test ve val dizinlerini otomatik olarak etiketle
    
    Args:
        data_dir: Veri dizininin ana yolu
        method: Etiketleme yöntemi ('mediapipe' veya 'haarcascade')
        confidence_threshold: Minimum güven skoru
    """
    labeler = AutomaticLabelingSystem(method=method)
    
    partitions = ['train', 'test', 'val']
    all_stats = {}
    
    for partition in partitions:
        image_dir = os.path.join(data_dir, partition, 'images')
        label_dir = os.path.join(data_dir, partition, 'labels')
        
        if os.path.exists(image_dir):
            print(f"\n{partition.upper()} kümesini etiketleniyor...")
            stats = labeler.label_directory(
                image_dir, label_dir,
                confidence_threshold=confidence_threshold
            )
            all_stats[partition] = stats
            
            print(f"  Toplam: {stats['total']}")
            print(f"  Etiketlenen: {stats['labeled']}")
            print(f"  Yüz bulunamayan: {stats['no_face_detected']}")
            if stats['errors']:
                print(f"  Hatalar: {len(stats['errors'])}")
    
    return all_stats


def visualize_labels(data_dir: str, partition: str = 'train', num_samples: int = 5):
    """Etiketlenmiş örnekleri görselleştir"""
    import matplotlib.pyplot as plt
    
    image_dir = os.path.join(data_dir, partition, 'images')
    label_dir = os.path.join(data_dir, partition, 'labels')
    
    image_files = list(Path(image_dir).glob('*.jpg'))[:num_samples]
    
    fig, axes = plt.subplots(num_samples, 1, figsize=(12, 4 * num_samples))
    if num_samples == 1:
        axes = [axes]
    
    for idx, image_file in enumerate(image_files):
        image = cv2.imread(str(image_file))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        label_file = Path(label_dir) / f"{image_file.stem}.json"
        
        if label_file.exists():
            with open(label_file, 'r') as f:
                label_data = json.load(f)
            
            for shape in label_data['shapes']:
                if shape['shape_type'] == 'rectangle':
                    points = shape['points']
                    xmin, ymin = int(points[0][0]), int(points[0][1])
                    xmax, ymax = int(points[1][0]), int(points[1][1])
                    
                    cv2.rectangle(image, (xmin, ymin), (xmax, ymax), (0, 255, 0), 2)
        
        axes[idx].imshow(image)
        axes[idx].set_title(f"{image_file.name}")
        axes[idx].axis('off')
    
    plt.tight_layout()
    plt.show()
