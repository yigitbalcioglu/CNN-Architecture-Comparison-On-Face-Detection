"""
Face Detection Project - Core Classes
Object-oriented refactoring of the face detection pipeline
"""

import os
import json
import cv2
import numpy as np
import tensorflow as tf
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Tuple, List, Dict, Optional
import albumentations as alb
from matplotlib import pyplot as plt


class DataLoader:
    """Yüz tespiti için veri yükleme sınıfı"""
    
    def __init__(self, base_path: str):
        self.base_path = Path(base_path)
        self.train_path = self.base_path / 'aug_data' / 'train'
        self.test_path = self.base_path / 'aug_data' / 'test'
        self.val_path = self.base_path / 'aug_data' / 'val'
    
    def load_image(self, image_path: str) -> tf.Tensor:
        """Görüntüyü TensorFlow tarafından yükle"""
        byte_img = tf.io.read_file(image_path)
        img = tf.io.decode_jpeg(byte_img)
        return img
    
    def load_labels(self, label_path: str) -> Tuple[List, List]:
        """JSON etiketlerini yükle"""
        with open(label_path, 'r', encoding="utf-8") as f:
            label = json.load(f)
        return [label['class']], label['bbox']
    
    def load_labels_py_function(self, label_path):
        """TensorFlow py_function için etiket yükleme"""
        with open(label_path.numpy(), 'r', encoding="utf-8") as f:
            label = json.load(f)
        return [label['class']], label['bbox']
    
    def create_dataset(self, partition: str = 'train', 
                      img_size: Tuple[int, int] = (120, 120),
                      batch_size: int = 8,
                      shuffle_buffer: int = 5000) -> tf.data.Dataset:
        """Belirtilen partition için dataset oluştur"""
        
        if partition == 'train':
            data_path = self.train_path
            shuffle_size = shuffle_buffer
        elif partition == 'test':
            data_path = self.test_path
            shuffle_size = 1300
        elif partition == 'val':
            data_path = self.val_path
            shuffle_size = 1000
        else:
            raise ValueError(f"Bilinmeyen partition: {partition}")
        
        # Görüntüleri yükle
        images = tf.data.Dataset.list_files(
            str(data_path / 'images' / '*.jpg'),
            shuffle=False
        )
        images = images.map(self.load_image)
        images = images.map(lambda x: tf.image.resize(x, img_size))
        images = images.map(lambda x: x / 255)
        
        # Etiketleri yükle
        labels = tf.data.Dataset.list_files(
            str(data_path / 'labels' / '*.json'),
            shuffle=False
        )
        labels = labels.map(
            lambda x: tf.py_function(
                self.load_labels_py_function, 
                [x], 
                [tf.uint8, tf.float16]
            )
        )
        
        # İlişkile
        dataset = tf.data.Dataset.zip((images, labels))
        dataset = dataset.shuffle(shuffle_size)
        dataset = dataset.batch(batch_size)
        dataset = dataset.prefetch(4)
        
        return dataset
    
    def get_all_datasets(self, img_size: Tuple[int, int] = (120, 120),
                        batch_size: int = 8) -> Dict[str, tf.data.Dataset]:
        """Tüm dataset'leri yükle"""
        return {
            'train': self.create_dataset('train', img_size, batch_size),
            'test': self.create_dataset('test', img_size, batch_size),
            'val': self.create_dataset('val', img_size, batch_size)
        }


class ImageAugmenter:
    """Görüntü augmentation işlemleri"""
    
    def __init__(self, target_size: Tuple[int, int] = (450, 450)):
        self.target_size = target_size
        self.augmentor = self._create_augmenter()
    
    def _create_augmenter(self) -> alb.Compose:
        """Augmentation pipeline'ı oluştur"""
        return alb.Compose([
            alb.RandomCrop(width=self.target_size[0], height=self.target_size[1]),
            alb.HorizontalFlip(p=0.5),
            alb.RandomBrightnessContrast(p=0.2),
            alb.RandomGamma(p=0.2),
            alb.RGBShift(p=0.2),
            alb.VerticalFlip(p=0.5)
        ], bbox_params=alb.BboxParams(
            format='albumentations',
            label_fields=['class_labels']
        ))
    
    def augment(self, image: np.ndarray, bbox: List, 
                class_label: str = 'face') -> Dict:
        """Tek bir görüntüyü augment et"""
        return self.augmentor(image=image, bboxes=[bbox], class_labels=[class_label])
    
    def augment_dataset(self, image_path: str, label_path: str,
                       output_dir: str, num_augmentations: int = 157):
        """Veri setini augment et ve kaydet"""
        img = cv2.imread(image_path)
        
        coords = [0, 0, 0.00001, 0.00001]
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                label = json.load(f)
            coords[0] = label['shapes'][0]['points'][0][0]
            coords[1] = label['shapes'][0]['points'][0][1]
            coords[2] = label['shapes'][0]['points'][1][0]
            coords[3] = label['shapes'][0]['points'][1][1]
            coords = list(np.divide(coords, [1920, 1080, 1920, 1080]))
        
        os.makedirs(os.path.join(output_dir, 'images'), exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'labels'), exist_ok=True)
        
        filename = os.path.basename(image_path).split('.')[0]
        
        for x in range(num_augmentations):
            augmented = self.augmentor(image=img, bboxes=[coords], 
                                       class_labels=['face'])
            
            img_output_path = os.path.join(output_dir, 'images', 
                                          f'{filename}.{x}.jpg')
            cv2.imwrite(img_output_path, augmented['image'])
            
            annotation = {'image': os.path.basename(image_path)}
            
            if os.path.exists(label_path):
                if len(augmented['bboxes']) == 0:
                    annotation['bbox'] = [0, 0, 0, 0]
                    annotation['class'] = 0
                else:
                    annotation['bbox'] = augmented['bboxes'][0]
                    annotation['class'] = 1
            else:
                annotation['bbox'] = [0, 0, 0, 0]
                annotation['class'] = 0
            
            label_output_path = os.path.join(output_dir, 'labels',
                                            f'{filename}.{x}.json')
            with open(label_output_path, 'w') as f:
                json.dump(annotation, f)


class LossFunctions:
    """Özel loss fonksiyonları"""
    
    @staticmethod
    def localization_loss(y_true: tf.Tensor, yhat: tf.Tensor) -> tf.Tensor:
        """Koordinat kaybı"""
        delta_coord = tf.reduce_sum(tf.square(y_true[:, :2] - yhat[:, :2]))
        
        h_true = y_true[:, 3] - y_true[:, 1]
        w_true = y_true[:, 2] - y_true[:, 0]
        
        h_pred = yhat[:, 3] - yhat[:, 1]
        w_pred = yhat[:, 2] - yhat[:, 0]
        
        delta_size = tf.reduce_sum(
            tf.square(w_true - w_pred) + tf.square(h_true - h_pred)
        )
        
        return delta_coord + delta_size
    
    @staticmethod
    def combined_loss(y_true_class: tf.Tensor, yhat_class: tf.Tensor,
                     y_true_bbox: tf.Tensor, yhat_bbox: tf.Tensor,
                     class_weight: float = 0.5) -> tf.Tensor:
        """Sınıflandırma ve konum kaybının kombinasyonu"""
        class_loss = tf.keras.losses.BinaryCrossentropy()(y_true_class, yhat_class)
        localization = LossFunctions.localization_loss(y_true_bbox, yhat_bbox)
        return localization + class_weight * class_loss


class FaceDetectorBase(ABC):
    """Yüz dedektörü tabanı - tüm modeller için temel yapı"""
    
    def __init__(self, input_shape: Tuple[int, int, int] = (120, 120, 3)):
        self.input_shape = input_shape
        self.model = None
    
    @abstractmethod
    def build_model(self) -> tf.keras.Model:
        """Model mimarisini inşa et"""
        pass
    
    @abstractmethod
    def get_name(self) -> str:
        """Model adını döndür"""
        pass
    
    def summary(self):
        """Model özetini yazdır"""
        if self.model:
            self.model.summary()
        else:
            print("Model henüz inşa edilmedi")
    
    def predict(self, images: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Tahmin yap"""
        if self.model is None:
            raise ValueError("Model henüz inşa edilmedi")
        return self.model.predict(images)
    
    def save(self, filepath: str):
        """Modeli kaydet"""
        if self.model:
            self.model.save(filepath)
            print(f"Model kaydedildi: {filepath}")
    
    def load(self, filepath: str):
        """Modeli yükle"""
        self.model = tf.keras.models.load_model(
            filepath,
            custom_objects={'localization_loss': LossFunctions.localization_loss}
        )
        print(f"Model yüklendi: {filepath}")


class ModelTrainer:
    """Model eğitimi yöneticisi"""
    
    def __init__(self, model: FaceDetectorBase, 
                 learning_rate: float = 0.001):
        self.detector = model
        self.learning_rate = learning_rate
        self.optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
        self.history = None
    
    def compile_model(self, class_weight: float = 0.5):
        """Modeli derle"""
        # Wrapper model oluştur
        self.wrapper_model = self._create_wrapper_model(class_weight)
        self.wrapper_model.compile(
            optimizer=self.optimizer
        )
    
    def _create_wrapper_model(self, class_weight: float):
        """Eğitim için wrapper model oluştur"""
        from tensorflow.keras.models import Model
        
        class TrainingModel(Model):
            def __init__(self, base_model, **kwargs):
                super().__init__(**kwargs)
                self.base_model = base_model
                self.class_weight = class_weight
            
            def train_step(self, batch):
                X, y = batch
                y[0].set_shape([None, 1])
                
                with tf.GradientTape() as tape:
                    classes, coords = self.base_model(X, training=True)
                    
                    batch_classloss = tf.keras.losses.BinaryCrossentropy()(y[0], classes)
                    batch_localizationloss = LossFunctions.localization_loss(
                        tf.cast(y[1], tf.float32), coords
                    )
                    
                    total_loss = batch_localizationloss + self.class_weight * batch_classloss
                    
                    grad = tape.gradient(total_loss, self.base_model.trainable_variables)
                
                self.optimizer.apply_gradients(
                    zip(grad, self.base_model.trainable_variables)
                )
                
                return {
                    "total_loss": total_loss,
                    "class_loss": batch_classloss,
                    "regress_loss": batch_localizationloss
                }
            
            def test_step(self, batch):
                X, y = batch
                
                classes, coords = self.base_model(X, training=False)
                y[0].set_shape([None, 1])
                
                batch_classloss = tf.keras.losses.BinaryCrossentropy()(y[0], classes)
                batch_localizationloss = LossFunctions.localization_loss(
                    tf.cast(y[1], tf.float32), coords
                )
                total_loss = batch_localizationloss + self.class_weight * batch_classloss
                
                return {
                    "total_loss": total_loss,
                    "class_loss": batch_classloss,
                    "regress_loss": batch_localizationloss
                }
            
            def call(self, X, **kwargs):
                return self.base_model(X, **kwargs)
        
        return TrainingModel(self.detector.model)
    
    def train(self, train_dataset: tf.data.Dataset,
             val_dataset: tf.data.Dataset,
             epochs: int = 30,
             logdir: str = 'logs'):
        """Modeli eğit"""
        tensorboard_callback = tf.keras.callbacks.TensorBoard(log_dir=logdir)
        
        self.history = self.wrapper_model.fit(
            train_dataset,
            epochs=epochs,
            validation_data=val_dataset,
            callbacks=[tensorboard_callback]
        )
        
        return self.history
    
    def plot_training_history(self):
        """Eğitim geçmişini grafikle"""
        if self.history is None:
            print("Henüz eğitim yapılmadı")
            return
        
        fig, ax = plt.subplots(ncols=3, figsize=(20, 5))
        
        # Total Loss
        ax[0].plot(self.history.history['total_loss'], color='teal', label='loss')
        ax[0].plot(self.history.history['val_total_loss'], color='orange', label='val loss')
        ax[0].set_title('Total Loss')
        ax[0].legend()
        
        # Class Loss
        ax[1].plot(self.history.history['class_loss'], color='teal', label='class loss')
        ax[1].plot(self.history.history['val_class_loss'], color='orange', label='val class loss')
        ax[1].set_title('Classification Loss')
        ax[1].legend()
        
        # Regression Loss
        ax[2].plot(self.history.history['regress_loss'], color='teal', label='regress loss')
        ax[2].plot(self.history.history['val_regress_loss'], color='orange', label='val regress loss')
        ax[2].set_title('Regression Loss')
        ax[2].legend()
        
        plt.tight_layout()
        plt.show()


class ModelComparator:
    """Farklı model mimarilerini karşılaştırma"""
    
    def __init__(self):
        self.results = {}
    
    def add_result(self, model_name: str, history, test_dataset=None):
        """Sonuç ekle"""
        self.results[model_name] = {
            'history': history,
            'test_data': test_dataset
        }
    
    def plot_comparison(self):
        """Tüm modelleri karşılaştırma grafiği"""
        if not self.results:
            print("Henüz sonuç yok")
            return
        
        fig, ax = plt.subplots(ncols=3, figsize=(20, 5))
        
        for model_name, result in self.results.items():
            history = result['history']
            
            ax[0].plot(history.history['total_loss'], label=f'{model_name} loss')
            ax[1].plot(history.history['class_loss'], label=f'{model_name} class loss')
            ax[2].plot(history.history['regress_loss'], label=f'{model_name} reg loss')
        
        ax[0].set_title('Total Loss Comparison')
        ax[0].legend()
        ax[1].set_title('Classification Loss Comparison')
        ax[1].legend()
        ax[2].set_title('Regression Loss Comparison')
        ax[2].legend()
        
        plt.tight_layout()
        plt.show()
    
    def get_summary(self) -> Dict:
        """Özet istatistikleri döndür"""
        summary = {}
        for model_name, result in self.results.items():
            history = result['history']
            summary[model_name] = {
                'final_loss': float(history.history['total_loss'][-1]),
                'final_val_loss': float(history.history['val_total_loss'][-1]),
                'best_val_loss': float(min(history.history['val_total_loss']))
            }
        return summary
