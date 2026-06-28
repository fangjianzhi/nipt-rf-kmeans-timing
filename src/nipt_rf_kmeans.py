import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings
import re
import argparse
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.model_selection import train_test_split
import matplotlib.gridspec as gridspec

# 设置中文显示
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
warnings.filterwarnings('ignore')

# 创建结果目录，包括子目录用于分类存放可视化结果
if not os.path.exists('results'):
    os.makedirs('results')
for subdir in ['data_distribution', 'correlation', 'clustering', 'model']:
    if not os.path.exists(f'results/{subdir}'):
        os.makedirs(f'results/{subdir}')

# 定义颜色方案
colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7', '#DDA0DD', '#98D8C8', '#F7DC6F']
primary_color = '#2E86AB'
secondary_color = '#A23B72'
accent_color = '#F18F01'


class NIPTDataProcessor:
    """数据处理类，负责数据加载、清洗和预处理"""

    def __init__(self):
        self.data = None
        self.processed_data = None

    def load_data(self, file_path):
        """加载Excel数据"""
        try:
            # 读取男胎检测数据
            self.data = pd.read_excel(file_path, sheet_name='男胎检测数据')

            # 重命名列
            columns = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P',
                       'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z', 'AA', 'AB', 'AC', 'AD', 'AE']
            self.data.columns = columns[:len(self.data.columns)]

            print(f"数据加载完成，共 {len(self.data)} 条记录")
            return True
        except Exception as e:
            print(f"数据加载失败：{e}")
            return False

    def parse_gestational_week(self, week_str):
        """解析孕周格式，转换为数值型"""
        if pd.isna(week_str) or week_str == '':
            return np.nan

        try:
            week_str = str(week_str).strip()
            if 'w' in week_str:
                parts = week_str.split('w')
                weeks = float(parts[0])
                if len(parts) > 1 and parts[1].strip():
                    days_part = parts[1].replace('+', '').strip()
                    if days_part:
                        days = float(days_part)
                        return weeks + days / 7.0
                return weeks
            else:
                return float(week_str)
        except:
            return np.nan

    def convert_to_numeric(self, value):
        """将包含特殊字符（如≥、>、<等）的字符串转换为数值"""
        if pd.isna(value) or value == '':
            return np.nan

        # 转换为字符串处理
        str_val = str(value).strip()

        # 处理包含≥、>、≤、<等符号的情况
        if re.search(r'[≥>≤<]', str_val):
            # 提取数字部分
            numbers = re.findall(r'\d+\.?\d*', str_val)
            if numbers:
                # 对于≥3或>3这样的情况，返回3
                return float(numbers[0])
            else:
                return np.nan
        else:
            # 尝试直接转换为浮点数
            try:
                return float(str_val)
            except:
                return np.nan

    def calculate_gmin(self, group):
        """计算每个孕妇首次Y≥4%的孕周(Gmin)"""
        # 按孕妇ID分组后找到首次达标的孕周
        达标记录 = group[group['V'] >= 0.04].sort_values('J_week')
        if len(达标记录) > 0:
            return 达标记录.iloc[0]['J_week']
        return np.nan  # 从未达标

    def preprocess_data(self):
        """数据预处理，计算关键指标Gmin"""
        if self.data is None:
            print("请先加载数据")
            return None

        # 复制数据并解析孕周
        df = self.data.copy()
        df['J_week'] = df['J'].apply(self.parse_gestational_week)

        # 处理关键特征列，确保它们是数值型
        numeric_columns = ['K', 'C', 'D', 'E', 'AC', 'AD', 'V']
        for col in numeric_columns:
            if col in df.columns:
                # 转换为数值型，处理特殊字符
                df[col] = df[col].apply(self.convert_to_numeric)
            else:
                print(f"警告：数据中缺少必要的列 {col}")
                return None

        # 数据清洗
        original_len = len(df)
        df = df.dropna(subset=['V', 'J_week', 'K', 'C', 'D', 'E', 'AC', 'AD'])
        df = df[(df['V'] >= 0) & (df['V'] <= 1)]  # Y染色体浓度范围
        df = df[(df['K'] >= 15) & (df['K'] <= 50)]  # BMI范围
        df = df[(df['C'] >= 18) & (df['C'] <= 50)]  # 年龄范围
        df = df[(df['J_week'] >= 8) & (df['J_week'] <= 30)]  # 孕周范围
        df = df[(df['AC'] >= 0) & (df['AC'] <= 10)]  # 怀孕次数合理范围
        df = df[(df['AD'] >= 0) & (df['AD'] <= 10)]  # 生产次数合理范围

        # 假设A列为孕妇ID，用于计算每个孕妇的首次达标孕周
        if 'A' in df.columns:
            # 计算每个孕妇的Gmin
            df['Gmin'] = df.groupby('A').apply(self.calculate_gmin).reset_index(drop=True)
            # 保留有Gmin值的记录
            df = df.dropna(subset=['Gmin'])
            # 对每个孕妇只保留一条记录用于后续分析
            df = df.groupby('A').first().reset_index()
        else:
            print("警告：数据中缺少孕妇ID列(A)，无法计算Gmin")
            return None

        print(f"数据预处理完成：{original_len} 条 -> {len(df)} 条")
        self.processed_data = df

        # 生成数据分布可视化
        self.visualize_data_distribution(df)
        # 生成特征相关性可视化
        self.visualize_correlations(df)

        return df

    def visualize_data_distribution(self, df):
        """可视化数据分布特征"""
        # 定义要可视化的特征及其名称
        features = {
            'K': 'BMI',
            'C': '年龄',
            'D': '身高',
            'E': '体重',
            'AC': '怀孕次数',
            'AD': '生产次数',
            'Gmin': '首次达标孕周'
        }

        # 创建分布图
        n_features = len(features)
        n_rows = (n_features + 1) // 2
        fig, axes = plt.subplots(n_rows, 2, figsize=(16, 5 * n_rows))
        axes = axes.flatten()

        for i, (col, name) in enumerate(features.items()):
            ax = axes[i]
            sns.histplot(df[col], kde=True, ax=ax, color=primary_color, bins=20)
            ax.set_title(f'{name}分布', fontsize=14, fontweight='bold')
            ax.set_xlabel(name)
            ax.set_ylabel('频数')

        # 隐藏多余的子图
        for i in range(n_features, len(axes)):
            axes[i].axis('off')

        plt.tight_layout()
        plt.savefig('results/data_distribution/feature_distributions.png', dpi=300, bbox_inches='tight')
        plt.close()

        # Y染色体浓度与孕周的关系
        plt.figure(figsize=(12, 6))
        sns.scatterplot(data=df, x='J_week', y='V', alpha=0.6, color=secondary_color)
        plt.axhline(y=0.04, color='red', linestyle='--', label='达标阈值(4%)')
        plt.title('Y染色体浓度与孕周的关系', fontsize=14, fontweight='bold')
        plt.xlabel('孕周')
        plt.ylabel('Y染色体浓度')
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig('results/data_distribution/y_chromosome_vs_week.png', dpi=300, bbox_inches='tight')
        plt.close()

    def visualize_correlations(self, df):
        """可视化特征之间的相关性"""
        # 选择用于相关性分析的特征
        features = ['K', 'C', 'D', 'E', 'AC', 'AD', 'Gmin']
        feature_names = ['BMI', '年龄', '身高', '体重', '怀孕次数', '生产次数', '首次达标孕周']

        # 计算相关系数
        corr_matrix = df[features].corr()

        # 绘制热力图
        plt.figure(figsize=(10, 8))
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        sns.heatmap(
            corr_matrix,
            mask=mask,
            annot=True,
            fmt=".2f",
            cmap='coolwarm',
            square=True,
            xticklabels=feature_names,
            yticklabels=feature_names,
            cbar_kws={"shrink": .8}
        )
        plt.title('特征相关性热力图', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig('results/correlation/correlation_heatmap.png', dpi=300, bbox_inches='tight')
        plt.close()

        # 绘制散点图矩阵
        plt.figure(figsize=(16, 14))
        g = sns.pairplot(df[features], diag_kind='kde', corner=True, palette=[primary_color])
        g.fig.suptitle('特征散点图矩阵', y=1.02, fontsize=16, fontweight='bold')
        # 重命名坐标轴
        for i, ax in enumerate(g.axes.flat):
            if ax:
                row = i // len(features)
                col = i % len(features)
                if row == len(features) - 1:
                    ax.set_xlabel(feature_names[col])
                if col == 0 and row > 0:
                    ax.set_ylabel(feature_names[row])
        plt.tight_layout()
        plt.savefig('results/correlation/scatter_matrix.png', dpi=300, bbox_inches='tight')
        plt.close()


class FeatureImportanceAnalyzer:
    """特征重要性分析类，使用随机森林量化因素影响"""

    def __init__(self):
        self.model = None
        self.important_features = None
        self.feature_importance = None
        self.scaler = StandardScaler()
        self.X_test = None
        self.y_test = None
        self.y_pred = None

    def train_random_forest(self, df, feature_columns, target_column='Gmin', n_estimators=200):
        """训练随机森林模型，计算特征重要性"""
        # 提取特征和目标变量
        X = df[feature_columns].copy()
        y = df[target_column].copy()

        # 再次检查并处理可能的非数值数据
        for col in X.columns:
            # 确保没有非数值型数据
            X[col] = pd.to_numeric(X[col], errors='coerce')

        # 处理可能产生的NaN值
        X = X.fillna(X.median())
        y = y.fillna(y.median())

        # 数据标准化
        X_scaled = self.scaler.fit_transform(X)

        # 划分训练集和测试集
        X_train, self.X_test, y_train, self.y_test = train_test_split(
            X_scaled, y, test_size=0.2, random_state=42
        )

        # 训练随机森林回归模型
        self.model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=10,
            min_samples_split=10,
            random_state=42,
            n_jobs=-1
        )
        self.model.fit(X_train, y_train)

        # 预测测试集
        self.y_pred = self.model.predict(self.X_test)

        # 评估模型
        train_score = self.model.score(X_train, y_train)
        test_score = self.model.score(self.X_test, self.y_test)
        print(f"随机森林模型性能 - 训练集R²: {train_score:.4f}, 测试集R²: {test_score:.4f}")

        # 计算特征重要性
        self.feature_importance = pd.DataFrame({
            '特征': feature_columns,
            '重要性': self.model.feature_importances_
        }).sort_values('重要性', ascending=False)

        # 可视化模型结果
        self.visualize_model_results(feature_columns)

        return self.feature_importance

    def select_important_features(self, threshold=0.1):
        """筛选重要特征（重要性≥阈值）"""
        if self.feature_importance is None:
            print("请先训练模型计算特征重要性")
            return None

        self.important_features = self.feature_importance[
            self.feature_importance['重要性'] >= threshold
            ]['特征'].tolist()

        print(f"筛选出重要特征 {len(self.important_features)} 个: {self.important_features}")
        return self.important_features

    def plot_feature_importance(self):
        """可视化特征重要性"""
        if self.feature_importance is None:
            print("请先训练模型计算特征重要性")
            return None

        plt.figure(figsize=(10, 6))
        sns.barplot(x='重要性', y='特征', data=self.feature_importance, palette='viridis')
        plt.axvline(x=0.1, color='red', linestyle='--', label='重要性阈值(0.1)')
        plt.title('特征重要性排序', fontsize=14, fontweight='bold')
        plt.xlabel('重要性分数', fontsize=12)
        plt.ylabel('特征', fontsize=12)
        plt.legend()
        plt.tight_layout()

        # 保存图像
        plt.savefig('results/model/feature_importance.png', dpi=300, bbox_inches='tight')
        plt.close()
        return True

    def visualize_model_results(self, feature_columns):
        """可视化模型预测结果"""
        # 实际值vs预测值
        plt.figure(figsize=(10, 6))
        sns.scatterplot(x=self.y_test, y=self.y_pred, alpha=0.7, color=primary_color)
        # 添加理想线
        min_val = min(min(self.y_test), min(self.y_pred))
        max_val = max(max(self.y_test), max(self.y_pred))
        plt.plot([min_val, max_val], [min_val, max_val], 'r--')
        plt.title('实际值 vs 预测值', fontsize=14, fontweight='bold')
        plt.xlabel('实际Gmin值')
        plt.ylabel('预测Gmin值')
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig('results/model/actual_vs_predicted.png', dpi=300, bbox_inches='tight')
        plt.close()

        # 残差图
        residuals = self.y_test - self.y_pred
        plt.figure(figsize=(10, 6))
        sns.scatterplot(x=self.y_pred, y=residuals, alpha=0.7, color=secondary_color)
        plt.axhline(y=0, color='r', linestyle='--')
        plt.title('残差图', fontsize=14, fontweight='bold')
        plt.xlabel('预测Gmin值')
        plt.ylabel('残差（实际值-预测值）')
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig('results/model/residuals.png', dpi=300, bbox_inches='tight')
        plt.close()


class KMeansClustering:
    """K-means聚类类，用于多因素分组"""

    def __init__(self):
        self.cluster_model = None
        self.cluster_results = None
        self.scaler = StandardScaler()
        self.best_k = None
        self.cluster_centers = None

    def determine_optimal_k(self, X, max_k=10):
        """确定最佳聚类数量K（基于轮廓系数）"""
        silhouette_scores = []
        K_range = range(2, max_k + 1)

        for k in K_range:
            kmeans = KMeans(n_clusters=k, init='k-means++', n_init=10, random_state=42)
            labels = kmeans.fit_predict(X)
            silhouette_avg = silhouette_score(X, labels)
            silhouette_scores.append(silhouette_avg)
            print(f"K={k} 时的轮廓系数: {silhouette_avg:.4f}")

        # 找到轮廓系数最大的K值
        self.best_k = K_range[np.argmax(silhouette_scores)]
        print(f"最佳聚类数量: K={self.best_k} (轮廓系数最大)")

        # 可视化轮廓系数
        plt.figure(figsize=(10, 6))
        plt.plot(K_range, silhouette_scores, 'bo-')
        plt.xlabel('聚类数量K')
        plt.ylabel('轮廓系数')
        plt.title('不同K值的轮廓系数', fontsize=14, fontweight='bold')
        plt.axvline(x=self.best_k, color='red', linestyle='--')
        plt.tight_layout()
        plt.savefig('results/clustering/silhouette_scores.png', dpi=300, bbox_inches='tight')
        plt.close()

        return self.best_k

    def perform_clustering(self, df, features, k=None):
        """执行K-means聚类"""
        # 提取特征并处理可能的非数值数据
        X = df[features].copy()
        for col in X.columns:
            X[col] = pd.to_numeric(X[col], errors='coerce')

        # 填充缺失值
        X = X.fillna(X.median())

        # 数据标准化
        X_scaled = self.scaler.fit_transform(X)

        # 如果未指定K，则自动确定最佳K
        if k is None:
            k = self.determine_optimal_k(X_scaled)

        # 执行K-means聚类（欧氏距离，多次初始化）
        self.cluster_model = KMeans(
            n_clusters=k,
            init='k-means++',
            n_init=10,  # 多次初始化取最优
            random_state=42
        )

        # 获取聚类结果
        df = df.copy()
        df['cluster'] = self.cluster_model.fit_predict(X_scaled)
        self.cluster_results = df

        # 计算每个聚类的中心（转换回原始特征空间）
        cluster_centers = self.scaler.inverse_transform(self.cluster_model.cluster_centers_)
        self.cluster_centers = pd.DataFrame(
            cluster_centers,
            columns=features
        )
        self.cluster_centers['cluster'] = range(k)

        print(f"K-means聚类完成，共 {k} 个聚类")

        # 可视化聚类结果
        self.visualize_clustering_results(df, features)

        return df

    def analyze_clusters(self, features):
        """分析聚类结果，输出每个聚类的统计信息"""
        if self.cluster_results is None:
            print("请先执行聚类")
            return None

        # 计算每个聚类的基本统计信息
        cluster_stats = self.cluster_results.groupby('cluster').agg({
            **{f: ['mean', 'std', 'min', 'max'] for f in features},
            'A': 'count'  # 假设A是孕妇ID，用于计算每个聚类的样本数
        }).reset_index()

        # 重命名列
        cluster_stats.columns = ['_'.join(col).strip('_') for col in cluster_stats.columns.values]
        cluster_stats = cluster_stats.rename(columns={'cluster_': 'cluster'})

        return cluster_stats

    def visualize_clustering_results(self, df, features):
        """可视化聚类结果的详细信息"""
        # 聚类中心特征对比
        if len(features) > 0:
            # 转换数据格式以便绘图
            centers_melted = self.cluster_centers.melt(
                id_vars=['cluster'],
                value_vars=features,
                var_name='特征',
                value_name='值'
            )

            plt.figure(figsize=(12, 6))
            sns.barplot(x='特征', y='值', hue='cluster', data=centers_melted, palette='viridis')
            plt.title('各聚类中心特征值对比', fontsize=14, fontweight='bold')
            plt.xlabel('特征')
            plt.ylabel('特征值')
            plt.legend(title='聚类')
            plt.tight_layout()
            plt.savefig('results/clustering/cluster_centers_comparison.png', dpi=300, bbox_inches='tight')
            plt.close()

        # 聚类样本数量分布
        plt.figure(figsize=(10, 6))
        cluster_counts = df['cluster'].value_counts().sort_index()
        sns.barplot(x=cluster_counts.index, y=cluster_counts.values, palette='pastel')
        plt.title('各聚类样本数量分布', fontsize=14, fontweight='bold')
        plt.xlabel('聚类ID')
        plt.ylabel('样本数量')
        for i, v in enumerate(cluster_counts.values):
            plt.text(i, v + 5, str(v), ha='center')
        plt.tight_layout()
        plt.savefig('results/clustering/cluster_sizes.png', dpi=300, bbox_inches='tight')
        plt.close()

        # Gmin在各聚类中的分布
        plt.figure(figsize=(10, 6))
        sns.boxplot(x='cluster', y='Gmin', data=df, palette='coolwarm')
        plt.title('各聚类的首次达标孕周(Gmin)分布', fontsize=14, fontweight='bold')
        plt.xlabel('聚类ID')
        plt.ylabel('首次达标孕周(Gmin)')
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig('results/clustering/gmin_by_cluster.png', dpi=300, bbox_inches='tight')
        plt.close()

        # 二维散点图（如果有多个特征）
        if len(features) >= 2:
            plt.figure(figsize=(10, 8))
            sns.scatterplot(
                data=df,
                x=features[0],
                y=features[1],
                hue='cluster',
                palette='viridis',
                s=80,
                alpha=0.7,
                edgecolor='k'
            )

            # 绘制聚类中心
            plt.scatter(
                self.cluster_centers[features[0]],
                self.cluster_centers[features[1]],
                c='red',
                s=200,
                alpha=0.8,
                marker='X',
                label='聚类中心'
            )

            plt.title(f'K-means聚类结果 (K={self.best_k})', fontsize=14, fontweight='bold')
            plt.xlabel(features[0], fontsize=12)
            plt.ylabel(features[1], fontsize=12)
            plt.legend(title='聚类')
            plt.grid(alpha=0.3)
            plt.tight_layout()
            plt.savefig('results/clustering/cluster_scatter.png', dpi=300, bbox_inches='tight')
            plt.close()


class OptimalTimeAnalyzer:
    """最佳检测时点分析类，确定每个分组的最佳检测时间"""

    def __init__(self):
        self.group_results = None

    def calculate_attainment_rate(self, df, week, threshold=0.04):
        """计算特定孕周的达标率（Y≥阈值的比例）"""
        # 假设J_week为孕周，V为Y染色体浓度
        week_data = df[df['J_week'] <= week]
        if len(week_data) == 0:
            return 0
        return sum(week_data['V'] >= threshold) / len(week_data)

    def calculate_risk(self, week, attainment_rate, measurement_error=0.05):
        """计算检测风险（参考问题2的风险计算方法）"""
        # 时间风险权重
        if week <= 12:
            time_risk = 1.0
        elif week <= 27:
            time_risk = 3.0
        else:
            time_risk = 10.0

        # 失败风险
        effective_attain_rate = attainment_rate * (1 - measurement_error)
        failure_risk = 1 - effective_attain_rate

        # 重试风险
        retest_risk = 2.0 * failure_risk

        # 总风险
        total_risk = time_risk * failure_risk + retest_risk

        return total_risk

    def find_optimal_time(self, group_df, min_attainment=0.85, week_range=(10, 30)):
        """为每个分组找到最佳检测时点（达标率≥85%且风险最小）"""
        # 生成孕周范围
        weeks = np.linspace(week_range[0], week_range[1], 40)
        results = []

        for week in weeks:
            # 计算达标率
            attain_rate = self.calculate_attainment_rate(group_df, week)
            # 计算风险
            risk = self.calculate_risk(week, attain_rate)

            results.append({
                '孕周': week,
                '达标率': attain_rate,
                '风险值': risk,
                '达标条件满足': attain_rate >= min_attainment
            })

        # 转换为DataFrame
        results_df = pd.DataFrame(results)

        # 筛选达标率≥85%的时点
        valid_times = results_df[results_df['达标条件满足']]

        if len(valid_times) == 0:
            # 如果没有满足条件的时点，选择达标率最高的
            best_idx = results_df['达标率'].idxmax()
            print("警告：该组没有达标率≥85%的时点，将选择达标率最高的时点")
        else:
            # 选择风险最小的时点
            best_idx = valid_times['风险值'].idxmin()

        best_time = results_df.loc[best_idx]
        return best_time, results_df

    def analyze_all_groups(self, clustered_df, min_attainment=0.85):
        """分析所有分组，确定每个分组的最佳检测时点"""
        groups = clustered_df['cluster'].unique()
        group_results = []

        for cluster in sorted(groups):
            group_df = clustered_df[clustered_df['cluster'] == cluster].copy()
            best_time, _ = self.find_optimal_time(group_df, min_attainment)

            # 计算该组的基本统计信息
            group_stats = {
                '分组ID': cluster,
                '样本数': len(group_df),
                '最佳检测孕周': best_time['孕周'],
                '最佳时点达标率': best_time['达标率'],
                '最佳时点风险值': best_time['风险值'],
                '平均BMI': group_df['K'].mean(),
                '平均年龄': group_df['C'].mean(),
                '平均身高': group_df['D'].mean(),
                '平均体重': group_df['E'].mean()
            }

            group_results.append(group_stats)

        self.group_results = pd.DataFrame(group_results)
        return self.group_results

    def plot_group_analysis(self, clustered_df):
        """可视化各分组的达标率和风险曲线"""
        if self.group_results is None:
            print("请先分析所有分组")
            return None

        groups = sorted(clustered_df['cluster'].unique())
        n_groups = len(groups)

        # 创建子图
        fig, axes = plt.subplots(nrows=(n_groups + 1) // 2, ncols=2, figsize=(16, 4 * ((n_groups + 1) // 2)))
        axes = axes.flatten()

        for i, cluster in enumerate(groups):
            group_df = clustered_df[clustered_df['cluster'] == cluster]
            _, results_df = self.find_optimal_time(group_df)

            # 绘制达标率曲线
            ax1 = axes[i].twinx()
            ax1.plot(results_df['孕周'], results_df['达标率'], 'g-', label='达标率')
            ax1.axhline(y=0.85, color='g', linestyle='--', alpha=0.5)
            ax1.set_ylim(0, 1.1)
            ax1.set_ylabel('达标率', color='g')

            # 绘制风险曲线
            axes[i].plot(results_df['孕周'], results_df['风险值'], 'b-', label='风险值')
            axes[i].set_xlabel('孕周')
            axes[i].set_ylabel('风险值', color='b')
            axes[i].set_title(f'分组 {cluster} 达标率与风险曲线', fontsize=12)

            # 标记最佳时点
            best_time = self.group_results[self.group_results['分组ID'] == cluster]['最佳检测孕周'].values[0]
            axes[i].axvline(x=best_time, color='r', linestyle='--', label='最佳时点')

            # 添加图例
            lines, labels = axes[i].get_legend_handles_labels()
            lines2, labels2 = ax1.get_legend_handles_labels()
            axes[i].legend(lines + lines2, labels + labels2, loc='upper left')

        # 隐藏多余的子图
        for i in range(n_groups, len(axes)):
            axes[i].axis('off')

        plt.tight_layout()
        plt.savefig('results/model/group_risk_attainment.png', dpi=300, bbox_inches='tight')
        plt.close()
        return True


def run_analysis(file_path):
    """运行完整的多因素分析流程"""
    print("=== 多因素下BMI分组与最佳时点分析 ===")
    print("=" * 50)

    # 1. 数据加载与预处理
    print("\n步骤1：数据加载与预处理")
    processor = NIPTDataProcessor()
    if not processor.load_data(file_path):
        print("数据加载失败，程序终止")
        return None

    processed_data = processor.preprocess_data()
    if processed_data is None or len(processed_data) == 0:
        print("数据预处理失败，程序终止")
        return None

    # 2. 特征重要性分析（随机森林）
    print("\n步骤2：特征重要性分析（随机森林）")
    # 定义候选因素：BMI（K）、年龄（C）、身高（D）、体重（E）、怀孕次数（AC）、生产次数（AD）
    feature_columns = ['K', 'C', 'D', 'E', 'AC', 'AD']
    feature_analyzer = FeatureImportanceAnalyzer()

    # 训练随机森林模型（n_estimators=200）
    feature_importance = feature_analyzer.train_random_forest(
        processed_data,
        feature_columns,
        n_estimators=200
    )

    # 显示特征重要性
    print("\n特征重要性：")
    print(feature_importance)

    # 筛选重要特征（阈值≥0.1）
    important_features = feature_analyzer.select_important_features(threshold=0.1)
    if not important_features:
        print("未找到重要特征，使用默认特征BMI和年龄")
        important_features = ['K', 'C']  # 默认使用BMI和年龄

    # 绘制特征重要性图
    feature_analyzer.plot_feature_importance()

    # 3. K-means聚类分析
    print("\n步骤3：K-means聚类分析")
    cluster_analyzer = KMeansClustering()

    # 执行聚类（使用重要特征）
    clustered_data = cluster_analyzer.perform_clustering(
        processed_data,
        important_features,
        # 根据您的思路，这里可以固定K=5
        # k=5
    )

    # 分析聚类结果
    cluster_stats = cluster_analyzer.analyze_clusters(important_features)
    print("\n聚类统计信息：")
    print(cluster_stats)

    # 4. 最佳检测时点分析
    print("\n步骤4：最佳检测时点分析")
    time_analyzer = OptimalTimeAnalyzer()

    # 分析所有分组，确定最佳时点（达标率≥85%）
    group_results = time_analyzer.analyze_all_groups(clustered_data, min_attainment=0.85)
    print("\n各组最佳检测时点结果：")
    print(group_results)

    # 可视化各组的达标率和风险曲线
    time_analyzer.plot_group_analysis(clustered_data)

    # 5. 生成综合分析报告
    print("\n步骤5：生成综合分析报告")
    generate_comprehensive_report(
        feature_importance,
        cluster_stats,
        group_results,
        important_features
    )

    # 保存结果数据
    group_results.to_csv('results/group_optimal_times.csv', index=False, encoding='utf-8-sig')
    cluster_stats.to_csv('results/cluster_statistics.csv', index=False, encoding='utf-8-sig')
    feature_importance.to_csv('results/model/feature_importance_detailed.csv', index=False, encoding='utf-8-sig')

    print("\n分析完成！结果已保存到results文件夹")
    return {
        'processed_data': processed_data,
        'clustered_data': clustered_data,
        'feature_importance': feature_importance,
        'group_results': group_results
    }


def generate_comprehensive_report(feature_importance, cluster_stats, group_results, important_features):
    """生成综合分析报告图表"""
    fig = plt.figure(figsize=(20, 16))
    gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.4, wspace=0.3)

    # 1. 特征重要性汇总
    ax1 = fig.add_subplot(gs[0, 0])
    sns.barplot(x='重要性', y='特征', data=feature_importance, ax=ax1, palette='viridis')
    ax1.axvline(x=0.1, color='red', linestyle='--', label='重要性阈值(0.1)')
    ax1.set_title('特征重要性汇总', fontsize=14, fontweight='bold')
    ax1.set_xlabel('重要性分数')
    ax1.set_ylabel('特征')
    ax1.legend()

    # 2. 各分组样本数量
    ax2 = fig.add_subplot(gs[0, 1])
    sns.barplot(x='分组ID', y='样本数', data=group_results, ax=ax2, palette='pastel')
    ax2.set_title('各分组样本数量分布', fontsize=14, fontweight='bold')
    ax2.set_xlabel('分组ID')
    ax2.set_ylabel('样本数量')
    for i, v in enumerate(group_results['样本数']):
        ax2.text(i, v + 5, str(v), ha='center')

    # 3. 各分组最佳检测孕周
    ax3 = fig.add_subplot(gs[1, 0])
    sns.barplot(x='分组ID', y='最佳检测孕周', data=group_results, ax=ax3, palette='coolwarm')
    ax3.set_title('各分组最佳检测孕周', fontsize=14, fontweight='bold')
    ax3.set_xlabel('分组ID')
    ax3.set_ylabel('最佳检测孕周(周)')
    for i, v in enumerate(group_results['最佳检测孕周']):
        ax3.text(i, v + 0.3, f'{v:.1f}', ha='center')

    # 4. 各分组最佳时点达标率
    ax4 = fig.add_subplot(gs[1, 1])
    sns.barplot(x='分组ID', y='最佳时点达标率', data=group_results, ax=ax4, palette='YlGn')
    ax4.axhline(y=0.85, color='red', linestyle='--', label='达标率阈值(85%)')
    ax4.set_title('各分组最佳时点达标率', fontsize=14, fontweight='bold')
    ax4.set_xlabel('分组ID')
    ax4.set_ylabel('达标率')
    ax4.set_ylim(0, 1.0)
    ax4.legend()
    for i, v in enumerate(group_results['最佳时点达标率']):
        ax4.text(i, v + 0.03, f'{v:.1%}', ha='center')

    # 5. 各分组最佳时点风险值
    ax5 = fig.add_subplot(gs[2, 0])
    sns.barplot(x='分组ID', y='最佳时点风险值', data=group_results, ax=ax5, palette='OrRd')
    ax5.set_title('各分组最佳时点风险值', fontsize=14, fontweight='bold')
    ax5.set_xlabel('分组ID')
    ax5.set_ylabel('风险值')
    for i, v in enumerate(group_results['最佳时点风险值']):
        ax5.text(i, v + 0.2, f'{v:.2f}', ha='center')

    # 6. 分组特征雷达图
    ax6 = fig.add_subplot(gs[2, 1], polar=True)

    # 准备雷达图数据
    features_to_plot = ['平均BMI', '平均年龄', '平均身高', '平均体重']
    stats = group_results[features_to_plot].copy()

    # 标准化数据
    stats_norm = (stats - stats.mean()) / stats.std()

    # 为雷达图闭合曲线准备数据（保持DataFrame格式）
    first_col = stats_norm.iloc[:, 0]
    stats_norm = pd.concat([stats_norm, first_col.rename(first_col.name)], axis=1)

    # 绘制雷达图
    angles = np.linspace(0, 2 * np.pi, len(features_to_plot), endpoint=False).tolist()
    angles += angles[:1]  # 闭合角度
    features_to_plot += features_to_plot[:1]  # 闭合特征列表

    for i, row in stats_norm.iterrows():
        ax6.plot(angles, row.values, 'o-', linewidth=2, label=f'分组 {i}')
        ax6.fill(angles, row.values, alpha=0.1)

    ax6.set_thetagrids(np.degrees(angles), features_to_plot)
    ax6.set_title('各分组特征对比', fontsize=14, fontweight='bold')
    ax6.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))

    plt.suptitle('NIPT多因素分组与最佳时点综合分析报告', fontsize=18, fontweight='bold', y=0.98)
    plt.tight_layout()
    plt.savefig('results/comprehensive_report.png', dpi=300, bbox_inches='tight')
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Random Forest + K-means NIPT timing analysis")
    parser.add_argument("--data", type=Path, required=True,
                        help="Path to the competition workbook (附件.xlsx)")
    args = parser.parse_args()
    file_path = str(args.data.resolve())

    # 运行分析
    results = run_analysis(file_path)

    # 显示主要结果
    if results and 'group_results' in results:
        print("\n=== 主要分析结果摘要 ===")
        print(results['group_results'][['分组ID', '样本数', '最佳检测孕周', '最佳时点达标率', '最佳时点风险值']])
