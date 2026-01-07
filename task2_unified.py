"""
任务2：图像异常检测（基于统一框架实现）
使用统一异常检测框架处理图像异常检测任务
"""

import os
import json
from unified_anomaly_detection import (
    ImageFeatureAdapter, 
    OneClassSVMAdapter,
    UnifiedAnomalyDetectionFramework
)


class ImageAnomalyDetectionTask2:
    """
    任务2：图像异常检测系统
    基于统一框架实现
    """
    
    def __init__(self, data_root='Image_Anomaly_Detection/Image_Anomaly_Detection'):
        """
        初始化系统
        
        参数:
            data_root: 数据集根目录
        """
        self.data_root = data_root
        
        # 使用统一框架
        # 特征提取器：图像特征适配器（CNN + PCA）
        feature_extractor = ImageFeatureAdapter(device='cuda' if __import__('torch').cuda.is_available() else 'cpu')
        
        # 异常检测器：One-Class SVM（适合高维特征）
        anomaly_detector = OneClassSVMAdapter(nu=0.1, kernel='rbf', gamma='scale')
        
        # 创建统一框架
        self.framework = UnifiedAnomalyDetectionFramework(
            feature_extractor=feature_extractor,
            anomaly_detector=anomaly_detector
        )
        
        self.results = {}
    
    def load_image_paths(self, category, split='train', label='good'):
        """
        加载图像路径列表
        
        参数:
            category: 类别名称（'hazelnut' 或 'zipper'）
            split: 数据集划分（'train' 或 'test'）
            label: 标签（'good' 或 'bad'）
        """
        if split == 'train':
            folder_path = os.path.join(self.data_root, category, 'train', label)
        else:
            # 测试集需要根据标签文件筛选
            return self._load_test_paths(category, label)
        
        if not os.path.exists(folder_path):
            return []
        
        image_paths = []
        for filename in sorted(os.listdir(folder_path)):
            if filename.endswith('.png'):
                image_paths.append(os.path.join(folder_path, filename))
        
        return image_paths
    
    def _load_test_paths(self, category, label):
        """根据标签文件加载测试集图像路径"""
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
            category: 类别名称
        """
        print(f"\n{'='*60}")
        print(f"处理类别: {category}")
        print(f"{'='*60}")
        
        # 1. 加载训练数据（仅正常样本）
        print(f"\n【步骤1】加载训练数据...")
        train_good_paths = self.load_image_paths(category, 'train', 'good')
        print(f"  正常训练样本数量: {len(train_good_paths)}")
        
        # 2. 训练模型（统一框架会自动处理特征提取）
        print(f"\n【步骤2】训练模型...")
        self.framework.train(train_good_paths)
        
        # 3. 加载测试数据
        print(f"\n【步骤3】加载测试数据...")
        test_good_paths = self.load_image_paths(category, 'test', 'good')
        test_bad_paths = self.load_image_paths(category, 'test', 'bad')
        print(f"  正常测试样本数量: {len(test_good_paths)}")
        print(f"  异常测试样本数量: {len(test_bad_paths)}")
        
        # 4. 预测
        print(f"\n【步骤4】进行预测...")
        test_paths = test_good_paths + test_bad_paths
        predictions = self.framework.predict(test_paths)
        
        # 5. 准备真实标签（0=正常，1=异常）
        true_labels_binary = [0] * len(test_good_paths) + [1] * len(test_bad_paths)
        
        # 6. 评估
        print(f"\n【步骤5】评估模型性能...")
        results = self.framework.evaluate(true_labels_binary, predictions)
        
        # 保存结果
        self.results[category] = results
    
    def run(self):
        """运行完整的异常检测流程"""
        print(f"\n{'#'*60}")
        print(f"# 任务2: 图像异常检测（基于统一框架）")
        print(f"{'#'*60}")
        
        categories = ['hazelnut', 'zipper']
        for category in categories:
            self.process_category(category)
        
        # 打印总结
        print(f"\n{'#'*60}")
        print(f"# 总结")
        print(f"{'#'*60}")
        for category, metrics in self.results.items():
            print(f"\n{category}:")
            print(f"  准确率: {metrics['accuracy']:.4f}")
            print(f"  精确率: {metrics['precision']:.4f}")
            print(f"  召回率: {metrics['recall']:.4f}")
            print(f"  F1分数: {metrics['f1_score']:.4f}")
        
        # 保存结果
        self.save_results()
    
    def save_results(self, output_file='task2_unified_results.json'):
        """保存结果到JSON文件"""
        try:
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(self.results, f, indent=2, ensure_ascii=False)
            print(f"\n✓ 评估结果已保存到: {output_file}")
        except Exception as e:
            print(f"\n⚠ 保存结果时出错: {e}")


def main():
    """主函数"""
    system = ImageAnomalyDetectionTask2()
    system.run()


if __name__ == '__main__':
    main()

