"""
任务4：无监督疾病判断（基于统一框架实现）
使用统一异常检测框架处理甲状腺疾病检测任务
"""

import pandas as pd
import numpy as np
from unified_anomaly_detection import (
    TabularFeatureAdapter,
    IsolationForestAdapter,
    UnifiedAnomalyDetectionFramework
)


class ThyroidDiseaseDetectionTask4:
    """
    任务4：甲状腺疾病检测系统
    基于统一框架实现
    """
    
    def __init__(self, train_path='thyroid/thyroid/train-set.csv', 
                 test_path='thyroid/thyroid/test-set.csv'):
        """
        初始化系统
        
        参数:
            train_path: 训练集路径
            test_path: 测试集路径
        """
        self.train_path = train_path
        self.test_path = test_path
        
        # 使用统一框架
        # 特征提取器：表格特征适配器（标准化）
        feature_extractor = TabularFeatureAdapter()
        
        # 异常检测器：孤立森林（适合低维表格数据）
        anomaly_detector = IsolationForestAdapter(contamination=0.1, random_state=42, n_estimators=100)
        
        # 创建统一框架
        self.framework = UnifiedAnomalyDetectionFramework(
            feature_extractor=feature_extractor,
            anomaly_detector=anomaly_detector
        )
        
        self.results = {}
    
    def load_data(self):
        """
        加载数据
        
        返回:
            train_data: 训练数据（DataFrame）
            test_data: 测试数据（DataFrame）
            test_labels: 测试数据标签
        """
        print(f"\n【步骤1】加载数据...")
        
        # 加载训练集（只有正常样本，无标签）
        train_df = pd.read_csv(self.train_path)
        print(f"  训练集形状: {train_df.shape}")
        print(f"  训练集特征: {list(train_df.columns)}")
        
        # 加载测试集（包含正常和异常样本，有标签）
        test_df = pd.read_csv(self.test_path)
        print(f"  测试集形状: {test_df.shape}")
        
        # 分离特征和标签
        test_labels = test_df['label'].values
        test_data = test_df.drop('label', axis=1)
        
        # 统计标签分布
        label_counts = pd.Series(test_labels).value_counts().sort_index()
        print(f"  测试集标签分布:")
        print(f"    正常样本 (label=0): {label_counts.get(0.0, 0)}")
        print(f"    患病样本 (label=1): {label_counts.get(1.0, 0)}")
        
        return train_df, test_data, test_labels
    
    def run(self):
        """运行完整的检测流程"""
        print(f"\n{'#'*60}")
        print(f"# 任务4: 无监督疾病判断（基于统一框架）")
        print(f"{'#'*60}")
        
        # 1. 加载数据
        train_data, test_data, test_labels = self.load_data()
        
        # 2. 训练模型（统一框架会自动处理特征提取）
        print(f"\n【步骤2】训练模型...")
        self.framework.train(train_data)
        
        # 3. 预测
        print(f"\n【步骤3】进行预测...")
        predictions = self.framework.predict(test_data)
        
        # 4. 评估
        print(f"\n【步骤4】评估模型性能...")
        self.results = self.framework.evaluate(test_labels, predictions)
        
        # 5. 保存结果
        self.save_results()
    
    def save_results(self, output_file='task4_unified_results.json'):
        """保存结果到JSON文件"""
        import json
        try:
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(self.results, f, indent=2, ensure_ascii=False)
            print(f"\n✓ 评估结果已保存到: {output_file}")
        except Exception as e:
            print(f"\n⚠ 保存结果时出错: {e}")


def main():
    """主函数"""
    system = ThyroidDiseaseDetectionTask4()
    system.run()


if __name__ == '__main__':
    main()

