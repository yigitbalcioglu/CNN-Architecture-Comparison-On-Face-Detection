"""
Model Karşılaştırması ve Analiz
Farklı mimarilerin performansını görselleştirme ve karşılaştırma
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple
import time
import tensorflow as tf


class PerformanceAnalyzer:
    """Model performans analizi ve karşılaştırması"""
    
    def __init__(self):
        self.results = {}
        self.inference_times = {}
    
    def record_training(self, model_name: str, history):
        """Eğitim geçmişini kaydet"""
        self.results[model_name] = {
            'history': history,
            'metrics': self._extract_metrics(history)
        }
    
    def _extract_metrics(self, history) -> Dict:
        """Eğitim geçmişinden metrikleri çıkar"""
        return {
            'final_loss': float(history.history['total_loss'][-1]),
            'final_val_loss': float(history.history['val_total_loss'][-1]),
            'best_val_loss': float(min(history.history['val_total_loss'])),
            'best_epoch': int(np.argmin(history.history['val_total_loss'])) + 1,
            'final_class_loss': float(history.history['class_loss'][-1]),
            'final_regress_loss': float(history.history['regress_loss'][-1]),
            'num_epochs': len(history.history['total_loss'])
        }
    
    def measure_inference_time(self, model, test_images: np.ndarray, 
                              model_name: str, num_runs: int = 10) -> Dict:
        """Modelin inference hızını ölç"""
        times = []
        
        for _ in range(num_runs):
            start = time.time()
            _ = model.predict(test_images, verbose=0)
            end = time.time()
            times.append((end - start) / len(test_images))
        
        inference_stats = {
            'mean_time_per_sample': np.mean(times),
            'std_time_per_sample': np.std(times),
            'min_time_per_sample': np.min(times),
            'max_time_per_sample': np.max(times),
            'fps': 1 / np.mean(times)
        }
        
        self.inference_times[model_name] = inference_stats
        return inference_stats
    
    def plot_loss_comparison(self, save_path: str = None):
        """Tüm modellerin loss karşılaştırması"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # Total Loss
        for model_name, result in self.results.items():
            history = result['history']
            axes[0, 0].plot(history.history['total_loss'], label=model_name, linewidth=2)
        axes[0, 0].set_title('Training Loss Comparison', fontsize=14, fontweight='bold')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Validation Loss
        for model_name, result in self.results.items():
            history = result['history']
            axes[0, 1].plot(history.history['val_total_loss'], label=model_name, linewidth=2)
        axes[0, 1].set_title('Validation Loss Comparison', fontsize=14, fontweight='bold')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Class Loss
        for model_name, result in self.results.items():
            history = result['history']
            axes[1, 0].plot(history.history['class_loss'], label=model_name, linewidth=2)
        axes[1, 0].set_title('Classification Loss Comparison', fontsize=14, fontweight='bold')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Loss')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # Regression Loss
        for model_name, result in self.results.items():
            history = result['history']
            axes[1, 1].plot(history.history['regress_loss'], label=model_name, linewidth=2)
        axes[1, 1].set_title('Regression Loss Comparison', fontsize=14, fontweight='bold')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Loss')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Grafik kaydedildi: {save_path}")
        
        plt.show()
    
    def plot_metrics_comparison(self, save_path: str = None):
        """Metriklerin bar chart karşılaştırması"""
        metrics_data = {model: result['metrics'] 
                       for model, result in self.results.items()}
        
        df = pd.DataFrame(metrics_data).T
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Best Validation Loss
        df['best_val_loss'].plot(kind='bar', ax=axes[0, 0], color='steelblue')
        axes[0, 0].set_title('Best Validation Loss', fontsize=12, fontweight='bold')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_xticklabels(axes[0, 0].get_xticklabels(), rotation=45)
        axes[0, 0].grid(True, alpha=0.3, axis='y')
        
        # Best Epoch
        df['best_epoch'].plot(kind='bar', ax=axes[0, 1], color='coral')
        axes[0, 1].set_title('Best Epoch (Lowest Val Loss)', fontsize=12, fontweight='bold')
        axes[0, 1].set_ylabel('Epoch')
        axes[0, 1].set_xticklabels(axes[0, 1].get_xticklabels(), rotation=45)
        axes[0, 1].grid(True, alpha=0.3, axis='y')
        
        # Final Class Loss
        df['final_class_loss'].plot(kind='bar', ax=axes[1, 0], color='lightcoral')
        axes[1, 0].set_title('Final Classification Loss', fontsize=12, fontweight='bold')
        axes[1, 0].set_ylabel('Loss')
        axes[1, 0].set_xticklabels(axes[1, 0].get_xticklabels(), rotation=45)
        axes[1, 0].grid(True, alpha=0.3, axis='y')
        
        # Final Regression Loss
        df['final_regress_loss'].plot(kind='bar', ax=axes[1, 1], color='lightgreen')
        axes[1, 1].set_title('Final Regression Loss', fontsize=12, fontweight='bold')
        axes[1, 1].set_ylabel('Loss')
        axes[1, 1].set_xticklabels(axes[1, 1].get_xticklabels(), rotation=45)
        axes[1, 1].grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Grafik kaydedildi: {save_path}")
        
        plt.show()
    
    def plot_inference_comparison(self, save_path: str = None):
        """Inference hızı karşılaştırması"""
        if not self.inference_times:
            print("Henüz inference ölçümü yapılmadı")
            return
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Inference Time per Sample
        models = list(self.inference_times.keys())
        times = [self.inference_times[m]['mean_time_per_sample'] for m in models]
        stds = [self.inference_times[m]['std_time_per_sample'] for m in models]
        
        axes[0].bar(models, times, yerr=stds, capsize=5, color='skyblue', alpha=0.7)
        axes[0].set_title('Mean Inference Time per Sample', fontsize=12, fontweight='bold')
        axes[0].set_ylabel('Time (seconds)')
        axes[0].set_xticklabels(models, rotation=45)
        axes[0].grid(True, alpha=0.3, axis='y')
        
        # FPS
        fps = [self.inference_times[m]['fps'] for m in models]
        
        axes[1].bar(models, fps, color='lightgreen', alpha=0.7)
        axes[1].set_title('Frames Per Second (FPS)', fontsize=12, fontweight='bold')
        axes[1].set_ylabel('FPS')
        axes[1].set_xticklabels(models, rotation=45)
        axes[1].grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Grafik kaydedildi: {save_path}")
        
        plt.show()
    
    def generate_summary_table(self) -> pd.DataFrame:
        """Tüm metriklerin özet tablosunu oluştur"""
        summary_data = []
        
        for model_name, result in self.results.items():
            metrics = result['metrics']
            inference = self.inference_times.get(model_name, {})
            
            row = {
                'Model': model_name,
                'Best Val Loss': f"{metrics['best_val_loss']:.4f}",
                'Final Loss': f"{metrics['final_loss']:.4f}",
                'Best Epoch': metrics['best_epoch'],
                'Total Epochs': metrics['num_epochs'],
                'Inference Time (ms)': f"{inference.get('mean_time_per_sample', 0)*1000:.2f}" 
                                       if inference else 'N/A',
                'FPS': f"{inference.get('fps', 0):.2f}" if inference else 'N/A'
            }
            summary_data.append(row)
        
        df = pd.DataFrame(summary_data)
        return df
    
    def print_summary(self):
        """Özet tablosunu yazdır"""
        df = self.generate_summary_table()
        print("\n" + "="*100)
        print("MODEL PERFORMANS ÖZETİ")
        print("="*100)
        print(df.to_string(index=False))
        print("="*100 + "\n")
    
    def save_summary_csv(self, filepath: str):
        """Özet tablosunu CSV olarak kaydet"""
        df = self.generate_summary_table()
        df.to_csv(filepath, index=False)
        print(f"Özet kaydedildi: {filepath}")
    
    def plot_loss_heatmap(self, save_path: str = None):
        """Modellerin loss sıcaklık haritası"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # Training loss heatmap
        train_losses = []
        model_names = []
        
        for model_name, result in self.results.items():
            model_names.append(model_name)
            train_losses.append(result['history'].history['total_loss'])
        
        # En uzun history'nin uzunluğu
        max_len = max(len(l) for l in train_losses)
        
        # Padded array oluştur
        padded_losses = np.zeros((len(train_losses), max_len))
        for i, loss in enumerate(train_losses):
            padded_losses[i, :len(loss)] = loss
        
        # Training loss
        sns.heatmap(padded_losses, xticklabels=10, yticklabels=model_names,
                   cmap='viridis', ax=axes[0, 0], cbar_kws={'label': 'Loss'})
        axes[0, 0].set_title('Training Loss Heatmap', fontsize=12, fontweight='bold')
        axes[0, 0].set_xlabel('Epoch')
        
        # Validation loss heatmap
        val_losses = []
        for model_name, result in self.results.items():
            val_losses.append(result['history'].history['val_total_loss'])
        
        max_len = max(len(l) for l in val_losses)
        padded_val_losses = np.zeros((len(val_losses), max_len))
        for i, loss in enumerate(val_losses):
            padded_val_losses[i, :len(loss)] = loss
        
        sns.heatmap(padded_val_losses, xticklabels=10, yticklabels=model_names,
                   cmap='plasma', ax=axes[0, 1], cbar_kws={'label': 'Loss'})
        axes[0, 1].set_title('Validation Loss Heatmap', fontsize=12, fontweight='bold')
        axes[0, 1].set_xlabel('Epoch')
        
        # Class loss heatmap
        class_losses = []
        for model_name, result in self.results.items():
            class_losses.append(result['history'].history['class_loss'])
        
        max_len = max(len(l) for l in class_losses)
        padded_class_losses = np.zeros((len(class_losses), max_len))
        for i, loss in enumerate(class_losses):
            padded_class_losses[i, :len(loss)] = loss
        
        sns.heatmap(padded_class_losses, xticklabels=10, yticklabels=model_names,
                   cmap='coolwarm', ax=axes[1, 0], cbar_kws={'label': 'Loss'})
        axes[1, 0].set_title('Classification Loss Heatmap', fontsize=12, fontweight='bold')
        axes[1, 0].set_xlabel('Epoch')
        
        # Regression loss heatmap
        regress_losses = []
        for model_name, result in self.results.items():
            regress_losses.append(result['history'].history['regress_loss'])
        
        max_len = max(len(l) for l in regress_losses)
        padded_regress_losses = np.zeros((len(regress_losses), max_len))
        for i, loss in enumerate(regress_losses):
            padded_regress_losses[i, :len(loss)] = loss
        
        sns.heatmap(padded_regress_losses, xticklabels=10, yticklabels=model_names,
                   cmap='RdYlGn_r', ax=axes[1, 1], cbar_kws={'label': 'Loss'})
        axes[1, 1].set_title('Regression Loss Heatmap', fontsize=12, fontweight='bold')
        axes[1, 1].set_xlabel('Epoch')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Grafik kaydedildi: {save_path}")
        
        plt.show()
    
    def plot_convergence_speed(self, threshold: float = None, save_path: str = None):
        """Modellerin yakınsama hızını karşılaştır"""
        if threshold is None:
            threshold = min(m['best_val_loss'] * 1.1 for m in self.results.values())
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        for model_name, result in self.results.items():
            val_losses = result['history'].history['val_total_loss']
            epochs_to_threshold = None
            
            for epoch, loss in enumerate(val_losses):
                if loss < threshold:
                    epochs_to_threshold = epoch + 1
                    break
            
            if epochs_to_threshold:
                ax.plot(range(epochs_to_threshold), 
                       val_losses[:epochs_to_threshold],
                       marker='o', label=f"{model_name} (converged at epoch {epochs_to_threshold})",
                       linewidth=2)
        
        ax.axhline(y=threshold, color='r', linestyle='--', label=f'Threshold ({threshold:.4f})')
        ax.set_title('Model Convergence Speed', fontsize=14, fontweight='bold')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Validation Loss')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Grafik kaydedildi: {save_path}")
        
        plt.show()
