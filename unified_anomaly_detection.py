"""
统一异常检测框架
基于任务5的设计思想，实现一个可以同时处理图像和表格数据的异常检测框架
"""

import os
import json
import numpy as np
import pandas as pd
from abc import ABC, abstractmethod
from typing import Union, List
import warnings
warnings.filterwarnings('ignore')

# 图像处理相关
try:
    from PIL import Image
    import torch
    import torch.nn as nn
    from torchvision import transforms, models
    from sklearn.decomposition import PCA
    IMAGE_SUPPORT = True
except ImportError:
    IMAGE_SUPPORT = False
    print("警告：图像处理库未安装，图像异常检测功能不可用")

# 表格处理相关
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.neighbors import LocalOutlierFactor
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report


class FeatureExtractorAdapter(ABC):
    """
    特征提取适配器抽象基类
    为不同数据类型提供统一的特征提取接口
    """
    
    @abstractmethod
    def extract(self, data):
        """
        提取特征
        
        参数:
            data: 输入数据（类型取决于具体实现）
            
        返回:
            features: 特征矩阵（numpy数组）
        """
        pass
    
    @abstractmethod
    def fit(self, data):
        """
        拟合特征提取器（如果需要）
        
        参数:
            data: 训练数据
        """
        pass


class ImageFeatureAdapter(FeatureExtractorAdapter):
    """
    图像特征提取适配器
    使用CNN提取图像特征，然后PCA降维
    """
    
    def __init__(self, device='cpu', n_components=128):
        """
        初始化图像特征提取器
        
        参数:
            device: 计算设备 ('cpu' 或 'cuda')
            n_components: PCA降维后的维度
        """
        if not IMAGE_SUPPORT:
            raise ImportError("图像处理库未安装，请安装torch和torchvision")
        
        self.device = device
        self.n_components = n_components
        self.pca = None
        self.is_fitted = False
        
        # 加载预训练的ResNet50模型
        try:
            from torchvision.models import ResNet50_Weights
            self.model = models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        except:
            self.model = models.resnet50(pretrained=True)
        
        # 移除最后的全连接层
        self.model = nn.Sequential(*list(self.model.children())[:-1])
        self.model.eval()
        self.model.to(device)
        
        # 图像预处理
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        print(f"✓ 图像特征提取器初始化完成（设备: {device}, PCA维度: {n_components}）")
    
    def fit(self, image_paths):
        """
        拟合PCA模型（使用训练数据）
        
        参数:
            image_paths: 图像路径列表
        """
        print(f"  拟合PCA模型（使用 {len(image_paths)} 张图像）...")
        
        # 提取所有图像的特征
        features_list = []
        for idx, img_path in enumerate(image_paths, 1):
            features = self._extract_single_image(img_path)
            if features is not None:
                features_list.append(features)
            if idx % 20 == 0 or idx == len(image_paths):
                print(f"    进度: {idx}/{len(image_paths)} ({idx*100//len(image_paths)}%)", end='\r')
        
        print()
        
        if len(features_list) == 0:
            raise ValueError("未能提取任何特征")
        
        # 拟合PCA
        features_array = np.array(features_list)
        self.pca = PCA(n_components=self.n_components)
        self.pca.fit(features_array)
        self.is_fitted = True
        
        print(f"  PCA拟合完成，保留方差: {self.pca.explained_variance_ratio_.sum():.4f}")
    
    def extract(self, image_paths):
        """
        提取图像特征
        
        参数:
            image_paths: 图像路径列表
            
        返回:
            features: 特征矩阵
        """
        if not self.is_fitted:
            raise ValueError("PCA模型尚未拟合，请先调用fit()方法")
        
        features_list = []
        for idx, img_path in enumerate(image_paths, 1):
            features = self._extract_single_image(img_path)
            if features is not None:
                features_list.append(features)
            if idx % 20 == 0 or idx == len(image_paths):
                print(f"    进度: {idx}/{len(image_paths)} ({idx*100//len(image_paths)}%)", end='\r')
        
        print()
        
        if len(features_list) == 0:
            return None
        
        features_array = np.array(features_list)
        # PCA降维
        reduced_features = self.pca.transform(features_array)
        
        return reduced_features
    
    def _extract_single_image(self, image_path):
        """从单张图像提取特征"""
        try:
            image = Image.open(image_path).convert('RGB')
            image_tensor = self.transform(image).unsqueeze(0).to(self.device)
            with torch.no_grad():
                features = self.model(image_tensor)
                features = features.squeeze().cpu().numpy()
            return features
        except Exception as e:
            print(f"  警告：提取特征失败 {image_path}: {e}")
            return None


class TabularFeatureAdapter(FeatureExtractorAdapter):
    """
    表格特征提取适配器
    对表格数据进行标准化处理
    """
    
    def __init__(self):
        """初始化表格特征提取器"""
        self.scaler = StandardScaler()
        self.is_fitted = False
        print(f"✓ 表格特征提取器初始化完成")
    
    def fit(self, data):
        """
        拟合标准化器
        
        参数:
            data: 训练数据（numpy数组或DataFrame）
        """
        if isinstance(data, pd.DataFrame):
            data = data.values
        
        print(f"  拟合标准化器（样本数: {len(data)}）...")
        self.scaler.fit(data)
        self.is_fitted = True
        print(f"  ✓ 标准化器拟合完成")
    
    def extract(self, data):
        """
        提取特征（标准化）
        
        参数:
            data: 输入数据（numpy数组或DataFrame）
            
        返回:
            features: 标准化后的特征矩阵
        """
        if not self.is_fitted:
            raise ValueError("标准化器尚未拟合，请先调用fit()方法")
        
        if isinstance(data, pd.DataFrame):
            data = data.values
        
        return self.scaler.transform(data)


class AnomalyDetectorAdapter(ABC):
    """
    异常检测器适配器抽象基类
    为不同异常检测算法提供统一接口
    """
    
    @abstractmethod
    def fit(self, features):
        """训练模型"""
        pass
    
    @abstractmethod
    def predict(self, features):
        """预测异常"""
        pass


class IsolationForestAdapter(AnomalyDetectorAdapter):
    """孤立森林适配器"""
    
    def __init__(self, contamination=0.1, **kwargs):
        self.model = IsolationForest(contamination=contamination, **kwargs)
    
    def fit(self, features):
        self.model.fit(features)
    
    def predict(self, features):
        return self.model.predict(features)


class OneClassSVMAdapter(AnomalyDetectorAdapter):
    """One-Class SVM适配器"""
    
    def __init__(self, nu=0.1, **kwargs):
        self.model = OneClassSVM(nu=nu, **kwargs)
    
    def fit(self, features):
        self.model.fit(features)
    
    def predict(self, features):
        return self.model.predict(features)


class LocalOutlierFactorAdapter(AnomalyDetectorAdapter):
    """局部异常因子适配器"""
    
    def __init__(self, contamination=0.1, **kwargs):
        self.model = LocalOutlierFactor(contamination=contamination, novelty=True, **kwargs)
    
    def fit(self, features):
        self.model.fit(features)
    
    def predict(self, features):
        return self.model.predict(features)


class UnifiedAnomalyDetectionFramework:
    """
    统一异常检测框架
    可以处理图像和表格两种数据类型
    """
    
    def __init__(self, feature_extractor: FeatureExtractorAdapter, 
                 anomaly_detector: AnomalyDetectorAdapter):
        """
        初始化统一框架
        
        参数:
            feature_extractor: 特征提取适配器
            anomaly_detector: 异常检测适配器
        """
        self.feature_extractor = feature_extractor
        self.anomaly_detector = anomaly_detector
        self.is_trained = False
        
        print(f"\n{'='*60}")
        print(f"统一异常检测框架初始化完成")
        print(f"  特征提取器: {type(feature_extractor).__name__}")
        print(f"  异常检测器: {type(anomaly_detector).__name__}")
        print(f"{'='*60}")
    
    def train(self, normal_data):
        """
        训练模型
        
        参数:
            normal_data: 正常样本数据（类型取决于特征提取器）
        """
        print(f"\n【训练阶段】")
        print(f"{'='*60}")
        
        # 1. 特征提取（如果需要拟合，先拟合）
        if not self.feature_extractor.is_fitted:
            print(f"步骤1: 拟合特征提取器...")
            self.feature_extractor.fit(normal_data)
        else:
            print(f"步骤1: 提取特征...")
        
        features = self.feature_extractor.extract(normal_data)
        print(f"  特征形状: {features.shape}")
        
        # 2. 训练异常检测器
        print(f"步骤2: 训练异常检测器...")
        self.anomaly_detector.fit(features)
        self.is_trained = True
        
        print(f"✓ 模型训练完成")
        print(f"{'='*60}")
    
    def predict(self, test_data):
        """
        预测异常
        
        参数:
            test_data: 测试数据
            
        返回:
            predictions: 预测结果（1=正常，-1=异常）
        """
        if not self.is_trained:
            raise ValueError("模型尚未训练，请先调用train()方法")
        
        print(f"\n【预测阶段】")
        print(f"{'='*60}")
        
        # 提取特征
        features = self.feature_extractor.extract(test_data)
        print(f"  特征形状: {features.shape}")
        
        # 预测
        predictions = self.anomaly_detector.predict(features)
        
        print(f"✓ 预测完成")
        print(f"{'='*60}")
        
        return predictions
    
    def evaluate(self, true_labels, predictions):
        """
        评估模型性能
        
        参数:
            true_labels: 真实标签（0=正常，1=异常）
            predictions: 预测结果（1=正常，-1=异常）
            
        返回:
            results: 评估结果字典
        """
        # 转换预测结果：-1（异常）-> 1（异常），1（正常）-> 0（正常）
        pred_labels = np.where(predictions == -1, 1, 0)
        
        # 计算评估指标
        accuracy = accuracy_score(true_labels, pred_labels)
        precision = precision_score(true_labels, pred_labels, zero_division=0)
        recall = recall_score(true_labels, pred_labels, zero_division=0)
        f1 = f1_score(true_labels, pred_labels, zero_division=0)
        cm = confusion_matrix(true_labels, pred_labels)
        
        # 打印结果
        print(f"\n{'='*60}")
        print(f"【评估结果】")
        print(f"{'='*60}")
        print(f"准确率 (Accuracy):   {accuracy:.4f} ({accuracy*100:.2f}%)")
        print(f"精确率 (Precision):  {precision:.4f} ({precision*100:.2f}%)")
        print(f"召回率 (Recall):     {recall:.4f} ({recall*100:.2f}%)")
        print(f"F1分数 (F1-Score):   {f1:.4f} ({f1*100:.2f}%)")
        print(f"\n混淆矩阵:")
        print(f"                预测")
        print(f"            正常  异常")
        print(f"真实  正常  {cm[0][0]:4d}  {cm[0][1]:4d}")
        print(f"      异常  {cm[1][0]:4d}  {cm[1][1]:4d}")
        print(f"{'='*60}\n")
        
        # 保存结果
        results = {
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'f1_score': float(f1),
            'confusion_matrix': cm.tolist(),
            'true_positive': int(cm[1][1]),
            'true_negative': int(cm[0][0]),
            'false_positive': int(cm[0][1]),
            'false_negative': int(cm[1][0])
        }
        
        return results

