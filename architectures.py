"""
Farklı CNN Mimarileri - Yüz Tespiti için
VGG16, ResNet50, GoogleNet, LeNet, AlexNet, Custom CNN
"""

import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Conv2D, Dense, GlobalMaxPooling2D, MaxPooling2D,
    Flatten, Dropout, BatchNormalization, Activation
)
from tensorflow.keras.applications import (
    VGG16, ResNet50, Xception
)
from core import FaceDetectorBase
from typing import Tuple


class VGG16Detector(FaceDetectorBase):
    """VGG16 tabanlı yüz dedektörü"""
    
    def build_model(self) -> tf.keras.Model:
        input_layer = Input(shape=self.input_shape)
        vgg = VGG16(include_top=False)(input_layer)
        
        # Classification Head
        f1 = GlobalMaxPooling2D()(vgg)
        class1 = Dense(2048, activation='relu')(f1)
        class2 = Dense(1, activation='sigmoid')(class1)
        
        # Bounding Box Head
        f2 = GlobalMaxPooling2D()(vgg)
        regress1 = Dense(2048, activation='relu')(f2)
        regress2 = Dense(4, activation='sigmoid')(regress1)
        
        self.model = Model(inputs=input_layer, outputs=[class2, regress2])
        return self.model
    
    def get_name(self) -> str:
        return "VGG16"


class ResNet50Detector(FaceDetectorBase):
    """ResNet50 tabanlı yüz dedektörü"""
    
    def build_model(self) -> tf.keras.Model:
        input_layer = Input(shape=self.input_shape)
        resnet = ResNet50(include_top=False, weights='imagenet')(input_layer)
        
        # Classification Head
        f1 = GlobalMaxPooling2D()(resnet)
        class1 = Dense(1024, activation='relu')(f1)
        class1 = Dropout(0.5)(class1)
        class2 = Dense(1, activation='sigmoid')(class1)
        
        # Bounding Box Head
        f2 = GlobalMaxPooling2D()(resnet)
        regress1 = Dense(1024, activation='relu')(f2)
        regress1 = Dropout(0.5)(regress1)
        regress2 = Dense(4, activation='sigmoid')(regress1)
        
        self.model = Model(inputs=input_layer, outputs=[class2, regress2])
        return self.model
    
    def get_name(self) -> str:
        return "ResNet50"


class XceptionDetector(FaceDetectorBase):
    """Xception tabanlı yüz dedektörü"""
    
    def build_model(self) -> tf.keras.Model:
        input_layer = Input(shape=self.input_shape)
        xception = Xception(include_top=False, weights='imagenet')(input_layer)
        
        # Classification Head
        f1 = GlobalMaxPooling2D()(xception)
        class1 = Dense(1024, activation='relu')(f1)
        class1 = Dropout(0.5)(class1)
        class2 = Dense(1, activation='sigmoid')(class1)
        
        # Bounding Box Head
        f2 = GlobalMaxPooling2D()(xception)
        regress1 = Dense(1024, activation='relu')(f2)
        regress1 = Dropout(0.5)(regress1)
        regress2 = Dense(4, activation='sigmoid')(regress1)
        
        self.model = Model(inputs=input_layer, outputs=[class2, regress2])
        return self.model
    
    def get_name(self) -> str:
        return "Xception"


class LeNetDetector(FaceDetectorBase):
    """LeNet tabanlı yüz dedektörü"""
    
    def build_model(self) -> tf.keras.Model:
        input_layer = Input(shape=self.input_shape)
        
        # LeNet mimarisi
        x = Conv2D(6, kernel_size=(5, 5), activation='relu')(input_layer)
        x = MaxPooling2D(pool_size=(2, 2))(x)
        x = Conv2D(16, kernel_size=(5, 5), activation='relu')(x)
        x = MaxPooling2D(pool_size=(2, 2))(x)
        x = Flatten()(x)
        
        # Classification Head
        class1 = Dense(120, activation='relu')(x)
        class1 = Dense(84, activation='relu')(class1)
        class2 = Dense(1, activation='sigmoid')(class1)
        
        # Bounding Box Head
        regress1 = Dense(120, activation='relu')(x)
        regress1 = Dense(84, activation='relu')(regress1)
        regress2 = Dense(4, activation='sigmoid')(regress1)
        
        self.model = Model(inputs=input_layer, outputs=[class2, regress2])
        return self.model
    
    def get_name(self) -> str:
        return "LeNet"


class AlexNetDetector(FaceDetectorBase):
    """AlexNet tabanlı yüz dedektörü"""
    
    def build_model(self) -> tf.keras.Model:
        input_layer = Input(shape=self.input_shape)
        
        # AlexNet-inspired mimarisi
        x = Conv2D(64, kernel_size=(11, 11), strides=(4, 4), 
                  activation='relu', padding='same')(input_layer)
        x = MaxPooling2D(pool_size=(3, 3), strides=(2, 2))(x)
        
        x = Conv2D(192, kernel_size=(5, 5), activation='relu', padding='same')(x)
        x = MaxPooling2D(pool_size=(3, 3), strides=(2, 2))(x)
        
        x = Conv2D(384, kernel_size=(3, 3), activation='relu', padding='same')(x)
        x = Conv2D(384, kernel_size=(3, 3), activation='relu', padding='same')(x)
        x = Conv2D(256, kernel_size=(3, 3), activation='relu', padding='same')(x)
        x = MaxPooling2D(pool_size=(3, 3), strides=(2, 2))(x)
        
        x = Flatten()(x)
        
        # Classification Head
        class1 = Dense(4096, activation='relu')(x)
        class1 = Dropout(0.5)(class1)
        class1 = Dense(4096, activation='relu')(class1)
        class1 = Dropout(0.5)(class1)
        class2 = Dense(1, activation='sigmoid')(class1)
        
        # Bounding Box Head
        regress1 = Dense(4096, activation='relu')(x)
        regress1 = Dropout(0.5)(regress1)
        regress1 = Dense(4096, activation='relu')(regress1)
        regress1 = Dropout(0.5)(regress1)
        regress2 = Dense(4, activation='sigmoid')(regress1)
        
        self.model = Model(inputs=input_layer, outputs=[class2, regress2])
        return self.model
    
    def get_name(self) -> str:
        return "AlexNet"


class CustomCNNDetector(FaceDetectorBase):
    """Özel tasarlanmış CNN mimarisi"""
    
    def build_model(self) -> tf.keras.Model:
        input_layer = Input(shape=self.input_shape)
        
        # Blok 1
        x = Conv2D(32, kernel_size=(3, 3), activation='relu', padding='same')(input_layer)
        x = BatchNormalization()(x)
        x = Conv2D(32, kernel_size=(3, 3), activation='relu', padding='same')(x)
        x = BatchNormalization()(x)
        x = MaxPooling2D(pool_size=(2, 2))(x)
        x = Dropout(0.25)(x)
        
        # Blok 2
        x = Conv2D(64, kernel_size=(3, 3), activation='relu', padding='same')(x)
        x = BatchNormalization()(x)
        x = Conv2D(64, kernel_size=(3, 3), activation='relu', padding='same')(x)
        x = BatchNormalization()(x)
        x = MaxPooling2D(pool_size=(2, 2))(x)
        x = Dropout(0.25)(x)
        
        # Blok 3
        x = Conv2D(128, kernel_size=(3, 3), activation='relu', padding='same')(x)
        x = BatchNormalization()(x)
        x = Conv2D(128, kernel_size=(3, 3), activation='relu', padding='same')(x)
        x = BatchNormalization()(x)
        x = MaxPooling2D(pool_size=(2, 2))(x)
        x = Dropout(0.25)(x)
        
        # Global Pooling
        x = GlobalMaxPooling2D()(x)
        
        # Classification Head
        class1 = Dense(256, activation='relu')(x)
        class1 = Dropout(0.5)(class1)
        class1 = Dense(128, activation='relu')(class1)
        class1 = Dropout(0.5)(class1)
        class2 = Dense(1, activation='sigmoid')(class1)
        
        # Bounding Box Head
        regress1 = Dense(256, activation='relu')(x)
        regress1 = Dropout(0.5)(regress1)
        regress1 = Dense(128, activation='relu')(regress1)
        regress1 = Dropout(0.5)(regress1)
        regress2 = Dense(4, activation='sigmoid')(regress1)
        
        self.model = Model(inputs=input_layer, outputs=[class2, regress2])
        return self.model
    
    def get_name(self) -> str:
        return "CustomCNN"


# Tüm detektörleri içeren sözlük
AVAILABLE_DETECTORS = {
    'vgg16': VGG16Detector,
    'resnet50': ResNet50Detector,
    'xception': XceptionDetector,
    'lenet': LeNetDetector,
    'alexnet': AlexNetDetector,
    'custom': CustomCNNDetector
}


def get_detector(name: str, input_shape: Tuple[int, int, int] = (120, 120, 3)):
    """Belirtilen ada göre dedektör oluştur"""
    detector_class = AVAILABLE_DETECTORS.get(name.lower())
    if not detector_class:
        raise ValueError(f"Bilinmeyen detektör: {name}. "
                        f"Kullanılabilir: {list(AVAILABLE_DETECTORS.keys())}")
    return detector_class(input_shape)
