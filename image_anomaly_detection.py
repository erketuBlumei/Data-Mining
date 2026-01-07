"""
图像异常检测主程序
实现任务2的所有要求：特征提取、异常检测模型、模型评估
"""

import os
import json
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torchvision import transforms, models
from sklearn.decomposition import PCA
from sklearn.svm import OneClassSVM
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import warnings
warnings.filterwarnings('ignore')


class ImageFeatureExtractor:
    """
    图像特征提取器
    使用预训练的ResNet50模型提取图像特征
    """
    
    def __init__(self, device='cpu'):
        """
        初始化特征提取器
        
        参数:
            device: 计算设备 ('cpu' 或 'cuda')
        """
        self.device = device
        # 加载预训练的ResNet50模型
        # 注意：新版本的torchvision使用weights参数
        try:
            # 尝试使用新版本API
            from torchvision.models import ResNet50_Weights
            self.model = models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        except:
            # 兼容旧版本
            self.model = models.resnet50(pretrained=True)
        # 移除最后的全连接层，只保留特征提取部分
        self.model = nn.Sequential(*list(self.model.children())[:-1])
        self.model.eval()  # 设置为评估模式
        self.model.to(device)
        
        # 图像预处理：ResNet的标准预处理
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),  # 调整图像大小
            transforms.ToTensor(),  # 转换为张量
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])  # 归一化
        ])
        
        print(f"✓ 特征提取器初始化完成（使用设备: {device}）")
    
    def extract_features(self, image_path):
        """
        从单张图像提取特征
        
        参数:
            image_path: 图像文件路径
            
        返回:
            features: 提取的特征向量（2048维）
        """
        try:
            # 加载图像
            image = Image.open(image_path).convert('RGB')
            # 预处理
            image_tensor = self.transform(image).unsqueeze(0).to(self.device)
            # 提取特征
            with torch.no_grad():
                features = self.model(image_tensor)
                # 展平特征向量
                features = features.squeeze().cpu().numpy()
            return features
        except Exception as e:
            print(f"错误：提取特征时出错 {image_path}: {e}")
            return None
    
    def extract_batch_features(self, image_paths):
        """
        批量提取图像特征
        
        参数:
            image_paths: 图像路径列表
            
        返回:
            features_list: 特征矩阵
            valid_paths: 成功提取特征的路径列表
        """
        features_list = []
        valid_paths = []
        total = len(image_paths)
        
        for idx, img_path in enumerate(image_paths, 1):
            features = self.extract_features(img_path)
            if features is not None:
                features_list.append(features)
                valid_paths.append(img_path)
            # 显示进度
            if idx % 20 == 0 or idx == total:
                print(f"    进度: {idx}/{total} ({idx*100//total}%)", end='\r')
        
        print()  # 换行
        
        if len(features_list) == 0:
            return None, []
        
        return np.array(features_list), valid_paths


class AnomalyDetector:
    """
    异常检测器
    使用PCA降维 + One-Class SVM进行异常检测
    """
    
    def __init__(self, n_components=128, nu=0.1):
        """
        初始化异常检测器
        
        参数:
            n_components: PCA降维后的维度
            nu: One-Class SVM的参数，控制异常样本比例的上界
        """
        self.pca = PCA(n_components=n_components)
        self.svm = OneClassSVM(nu=nu, kernel='rbf', gamma='scale')
        self.is_fitted = False
        
        print(f"✓ 异常检测器初始化完成（PCA维度: {n_components}, nu: {nu}）")
    
    def train(self, normal_features):
        """
        使用正常样本训练模型
        
        参数:
            normal_features: 正常样本的特征矩阵
        """
        print(f"\n开始训练异常检测模型...")
        print(f"  正常样本数量: {len(normal_features)}")
        print(f"  特征维度: {normal_features.shape[1]}")
        
        # PCA降维
        print(f"  进行PCA降维...")
        reduced_features = self.pca.fit_transform(normal_features)
        print(f"  降维后维度: {reduced_features.shape[1]}")
        print(f"  保留的方差比例: {self.pca.explained_variance_ratio_.sum():.4f}")
        
        # 训练One-Class SVM
        print(f"  训练One-Class SVM...")
        self.svm.fit(reduced_features)
        self.is_fitted = True
        
        print(f"✓ 模型训练完成")
    
    def predict(self, features):
        """
        预测样本是否为异常
        
        参数:
            features: 特征矩阵
            
        返回:
            predictions: 预测结果（1表示正常，-1表示异常）
        """
        if not self.is_fitted:
            raise ValueError("模型尚未训练，请先调用train()方法")
        
        # PCA降维
        reduced_features = self.pca.transform(features)
        # 预测
        predictions = self.svm.predict(reduced_features)
        return predictions


class ImageAnomalyDetectionSystem:
    """
    图像异常检测系统
    整合特征提取、模型训练、预测和评估功能
    """
    
    def __init__(self, data_root='Image_Anomaly_Detection/Image_Anomaly_Detection'):
        """
        初始化系统
        
        参数:
            data_root: 数据集根目录
        """
        self.data_root = data_root
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"使用计算设备: {self.device}\n")
        
        # 初始化组件
        self.feature_extractor = ImageFeatureExtractor(device=self.device)
        self.detector = AnomalyDetector()
        
        # 存储结果
        self.results = {}
    
    def load_image_paths(self, category, split='train', label='good'):
        """
        加载图像路径列表
        
        参数:
            category: 类别名称（'hazelnut' 或 'zipper'）
            split: 数据集划分（'train' 或 'test'）
            label: 标签（'good' 或 'bad'）
            
        返回:
            image_paths: 图像路径列表
        """
        if split == 'train':
            folder_path = os.path.join(self.data_root, category, 'train', label)
        else:  # test
            folder_path = os.path.join(self.data_root, category, 'test')
            # 对于测试集，需要根据标签文件筛选
            return self._load_test_paths(category, label)
        
        if not os.path.exists(folder_path):
            return []
        
        image_paths = []
        for filename in sorted(os.listdir(folder_path)):
            if filename.endswith('.png'):
                image_paths.append(os.path.join(folder_path, filename))
        
        return image_paths
    
    def _load_test_paths(self, category, label):
        """
        根据标签文件加载测试集图像路径
        
        参数:
            category: 类别名称
            label: 标签（'good' 或 'bad'）
            
        返回:
            image_paths: 图像路径列表
        """
        label_file = os.path.join(self.data_root, 'image_anomaly_labels.json')
        with open(label_file, 'r', encoding='utf-8') as f:
            labels = json.load(f)
        
        image_paths = []
        test_folder = os.path.join(self.data_root, category, 'test')
        
        for filename in sorted(os.listdir(test_folder)):
            if filename.endswith('.png'):
                key = f"{category}/test/{filename}"
                if key in labels and labels[key]['label'] == label:
                    image_paths.append(os.path.join(test_folder, filename))
        
        return image_paths
    
    def process_category(self, category):
        """
        处理单个类别的异常检测任务
        
        参数:
            category: 类别名称（'hazelnut' 或 'zipper'）
        """
        print(f"\n{'='*60}")
        print(f"处理类别: {category}")
        print(f"{'='*60}")
        
        # 1. 加载训练数据（仅正常样本）
        print(f"\n【步骤1】加载训练数据...")
        train_good_paths = self.load_image_paths(category, 'train', 'good')
        print(f"  正常训练样本数量: {len(train_good_paths)}")
        
        # 2. 提取训练特征
        print(f"\n【步骤2】提取图像特征...")
        print(f"  正在提取训练集特征...")
        train_features, _ = self.feature_extractor.extract_batch_features(train_good_paths)
        print(f"  提取完成，特征形状: {train_features.shape}")
        
        # 3. 训练模型
        print(f"\n【步骤3】训练异常检测模型...")
        self.detector.train(train_features)
        
        # 4. 加载测试数据
        print(f"\n【步骤4】加载测试数据...")
        test_good_paths = self.load_image_paths(category, 'test', 'good')
        test_bad_paths = self.load_image_paths(category, 'test', 'bad')
        print(f"  正常测试样本数量: {len(test_good_paths)}")
        print(f"  异常测试样本数量: {len(test_bad_paths)}")
        
        # 5. 提取测试特征
        print(f"\n【步骤5】提取测试集特征...")
        test_good_features, _ = self.feature_extractor.extract_batch_features(test_good_paths)
        test_bad_features, _ = self.feature_extractor.extract_batch_features(test_bad_paths)
        print(f"  正常样本特征形状: {test_good_features.shape}")
        print(f"  异常样本特征形状: {test_bad_features.shape}")
        
        # 6. 预测
        print(f"\n【步骤6】进行异常检测...")
        test_features = np.vstack([test_good_features, test_bad_features])
        predictions = self.detector.predict(test_features)
        
        # 7. 准备真实标签（1表示正常，-1表示异常）
        true_labels = np.array([1] * len(test_good_features) + [-1] * len(test_bad_features))
        
        # 8. 评估
        print(f"\n【步骤7】评估模型性能...")
        self._evaluate(category, true_labels, predictions)
    
    def _evaluate(self, category, true_labels, predictions):
        """
        评估模型性能
        
        参数:
            category: 类别名称
            true_labels: 真实标签
            predictions: 预测结果
        """
        # 计算评估指标
        accuracy = accuracy_score(true_labels, predictions)
        precision = precision_score(true_labels, predictions, pos_label=-1, zero_division=0)
        recall = recall_score(true_labels, predictions, pos_label=-1, zero_division=0)
        f1 = f1_score(true_labels, predictions, pos_label=-1, zero_division=0)
        cm = confusion_matrix(true_labels, predictions)
        
        # 打印结果
        print(f"\n{'='*60}")
        print(f"【{category}类别】评估结果")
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
        self.results[category] = {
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
    
    def run(self):
        """
        运行完整的异常检测流程
        """
        print(f"\n{'#'*60}")
        print(f"# 图像异常检测系统")
        print(f"# 任务2: 图像异常检测任务")
        print(f"{'#'*60}")
        
        # 处理两个类别
        categories = ['hazelnut', 'zipper']
        for category in categories:
            self.process_category(category)
        
        # 打印总结
        print(f"\n{'#'*60}")
        print(f"# 总结")
        print(f"{'#'*60}")
        for category, metrics in self.results.items():
            print(f"\n{category}:")
            print(f"  准确率: {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
            print(f"  精确率: {metrics['precision']:.4f} ({metrics['precision']*100:.2f}%)")
            print(f"  召回率: {metrics['recall']:.4f} ({metrics['recall']*100:.2f}%)")
            print(f"  F1分数: {metrics['f1_score']:.4f} ({metrics['f1_score']*100:.2f}%)")
        
        # 保存结果到文件
        self.save_results()
    
    def save_results(self, output_file='results.json'):
        """
        保存评估结果到JSON文件
        
        参数:
            output_file: 输出文件名
        """
        try:
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(self.results, f, indent=2, ensure_ascii=False)
            print(f"\n✓ 评估结果已保存到: {output_file}")
        except Exception as e:
            print(f"\n⚠ 保存结果时出错: {e}")


def main():
    """
    主函数
    """
    # 创建系统实例
    system = ImageAnomalyDetectionSystem()
    
    # 运行异常检测
    system.run()


if __name__ == '__main__':
    main()

