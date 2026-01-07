"""
任务4：无监督疾病判断
使用无监督学习算法判断甲状腺疾病
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import warnings
warnings.filterwarnings('ignore')


class ThyroidDiseaseDetector:
    """
    甲状腺疾病检测器
    使用无监督学习算法进行异常检测（患病=异常，不患病=正常）
    """
    
    def __init__(self, method='isolation_forest'):
        """
        初始化检测器
        
        参数:
            method: 使用的无监督方法
                - 'isolation_forest': 孤立森林（推荐）
                - 'one_class_svm': 单类支持向量机
                - 'local_outlier_factor': 局部异常因子
        """
        self.method = method
        self.scaler = StandardScaler()
        self.model = None
        self.is_fitted = False
        
        # 根据方法选择模型
        if method == 'isolation_forest':
            # 孤立森林：适合高维数据，计算效率高
            self.model = IsolationForest(
                contamination=0.1,  # 预期异常比例（可根据实际情况调整）
                random_state=42,
                n_estimators=100
            )
        elif method == 'one_class_svm':
            # 单类SVM：适合小样本，需要调参
            self.model = OneClassSVM(
                nu=0.1,  # 异常样本比例上界
                kernel='rbf',
                gamma='scale'
            )
        elif method == 'local_outlier_factor':
            # 局部异常因子：基于密度的方法
            self.model = LocalOutlierFactor(
                contamination=0.1,
                novelty=True,  # 允许对新样本进行预测
                n_neighbors=20
            )
        else:
            raise ValueError(f"不支持的方法: {method}")
        
        print(f"✓ 初始化 {method} 模型完成")
    
    def train(self, train_data):
        """
        使用训练集（正常样本）训练模型
        
        参数:
            train_data: 训练数据（DataFrame或numpy数组）
        """
        print(f"\n开始训练模型...")
        print(f"  训练样本数量: {len(train_data)}")
        print(f"  特征维度: {train_data.shape[1]}")
        
        # 数据标准化
        print(f"  进行数据标准化...")
        train_scaled = self.scaler.fit_transform(train_data)
        
        # 训练模型
        print(f"  训练 {self.method} 模型...")
        self.model.fit(train_scaled)
        self.is_fitted = True
        
        print(f"✓ 模型训练完成")
    
    def predict(self, test_data):
        """
        预测测试样本是否为异常（患病）
        
        参数:
            test_data: 测试数据（DataFrame或numpy数组）
            
        返回:
            predictions: 预测结果（1表示正常/不患病，-1表示异常/患病）
        """
        if not self.is_fitted:
            raise ValueError("模型尚未训练，请先调用train()方法")
        
        # 数据标准化
        test_scaled = self.scaler.transform(test_data)
        
        # 预测
        predictions = self.model.predict(test_scaled)
        
        return predictions
    
    def get_method_description(self):
        """
        获取方法描述
        
        返回:
            description: 方法描述字符串
        """
        descriptions = {
            'isolation_forest': """
            孤立森林（Isolation Forest）：
            - 原理：通过随机选择特征和切分值来隔离样本，异常样本更容易被隔离
            - 优点：适合高维数据，计算效率高，不需要假设数据分布
            - 适用场景：适合本任务，因为特征维度适中（6维），数据量较大
            """,
            'one_class_svm': """
            单类支持向量机（One-Class SVM）：
            - 原理：在特征空间中寻找包含正常样本的超球面边界
            - 优点：理论基础扎实，适合小样本
            - 适用场景：适合本任务，但需要仔细调参
            """,
            'local_outlier_factor': """
            局部异常因子（Local Outlier Factor）：
            - 原理：基于样本的局部密度，密度低的样本被判定为异常
            - 优点：能够发现局部异常，适合复杂分布
            - 适用场景：适合本任务，但计算复杂度较高
            """
        }
        return descriptions.get(self.method, "未知方法")


class ThyroidDiseaseDetectionSystem:
    """
    甲状腺疾病检测系统
    整合数据加载、模型训练、预测和评估功能
    """
    
    def __init__(self, train_path='thyroid/thyroid/train-set.csv', 
                 test_path='thyroid/thyroid/test-set.csv',
                 method='isolation_forest'):
        """
        初始化系统
        
        参数:
            train_path: 训练集路径
            test_path: 测试集路径
            method: 使用的无监督方法
        """
        self.train_path = train_path
        self.test_path = test_path
        self.method = method
        
        # 初始化检测器
        self.detector = ThyroidDiseaseDetector(method=method)
        
        # 存储结果
        self.results = {}
        
        print(f"\n{'='*60}")
        print(f"甲状腺疾病检测系统")
        print(f"使用算法: {method}")
        print(f"{'='*60}")
    
    def load_data(self):
        """
        加载数据
        
        返回:
            train_data: 训练数据（只有特征，无标签）
            test_data: 测试数据（特征）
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
        
        return train_df.values, test_data.values, test_labels
    
    def train_model(self, train_data):
        """
        训练模型
        
        参数:
            train_data: 训练数据
        """
        print(f"\n【步骤2】训练模型...")
        self.detector.train(train_data)
    
    def predict(self, test_data):
        """
        预测测试样本
        
        参数:
            test_data: 测试数据
            
        返回:
            predictions: 预测结果
        """
        print(f"\n【步骤3】进行预测...")
        predictions = self.detector.predict(test_data)
        return predictions
    
    def evaluate(self, true_labels, predictions):
        """
        评估模型性能
        
        参数:
            true_labels: 真实标签（0=正常，1=患病）
            predictions: 预测结果（1=正常，-1=异常）
        """
        print(f"\n【步骤4】评估模型性能...")
        
        # 转换预测结果：-1（异常）-> 1（患病），1（正常）-> 0（不患病）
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
        print(f"            不患病  患病")
        print(f"真实  不患病  {cm[0][0]:4d}  {cm[0][1]:4d}")
        print(f"      患病    {cm[1][0]:4d}  {cm[1][1]:4d}")
        print(f"{'='*60}\n")
        
        # 保存结果
        self.results = {
            'method': self.method,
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
        
        # 打印详细分类报告
        print("详细分类报告:")
        print(classification_report(true_labels, pred_labels, 
                                    target_names=['不患病', '患病']))
    
    def save_results(self, output_file='thyroid_results.json'):
        """
        保存结果到JSON文件
        
        参数:
            output_file: 输出文件名
        """
        import json
        try:
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(self.results, f, indent=2, ensure_ascii=False)
            print(f"✓ 评估结果已保存到: {output_file}")
        except Exception as e:
            print(f"⚠ 保存结果时出错: {e}")
    
    def run(self):
        """
        运行完整的检测流程
        """
        # 1. 加载数据
        train_data, test_data, test_labels = self.load_data()
        
        # 2. 训练模型
        self.train_model(train_data)
        
        # 3. 预测
        predictions = self.predict(test_data)
        
        # 4. 评估
        self.evaluate(test_labels, predictions)
        
        # 5. 保存结果
        self.save_results()
        
        # 6. 打印方法说明
        print(f"\n{'='*60}")
        print(f"【方法说明】")
        print(f"{'='*60}")
        print(self.detector.get_method_description())
        print(f"{'='*60}\n")


def main():
    """
    主函数
    """
    print(f"\n{'#'*60}")
    print(f"# 任务4: 无监督疾病判断")
    print(f"# 甲状腺疾病检测")
    print(f"{'#'*60}")
    
    # 可以选择不同的方法进行对比
    methods = ['isolation_forest']  # 可以添加 'one_class_svm', 'local_outlier_factor'
    
    all_results = {}
    
    for method in methods:
        print(f"\n\n{'#'*60}")
        print(f"# 使用方法: {method}")
        print(f"{'#'*60}")
        
        # 创建系统实例
        system = ThyroidDiseaseDetectionSystem(method=method)
        
        # 运行检测
        system.run()
        
        # 保存结果
        all_results[method] = system.results
    
    # 打印总结
    if len(all_results) > 1:
        print(f"\n{'#'*60}")
        print(f"# 方法对比总结")
        print(f"{'#'*60}")
        for method, results in all_results.items():
            print(f"\n{method}:")
            print(f"  准确率: {results['accuracy']:.4f}")
            print(f"  精确率: {results['precision']:.4f}")
            print(f"  召回率: {results['recall']:.4f}")
            print(f"  F1分数: {results['f1_score']:.4f}")


if __name__ == '__main__':
    main()

