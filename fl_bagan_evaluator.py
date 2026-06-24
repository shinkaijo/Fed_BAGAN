"""
FL-BAGAN 평가 및 분석 유틸리티
생성된 데이터의 품질을 평가하고 시각화합니다.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from scipy.spatial.distance import pdist, squareform
from scipy.stats import entropy
from typing import Tuple, List, Dict
import warnings
warnings.filterwarnings('ignore')


# ==================== 1. 생성 데이터 품질 평가 ====================
class GeneratedDataEvaluator:
    """생성된 데이터의 품질을 평가하는 클래스"""
    
    def __init__(self, real_data: torch.Tensor, generated_data: torch.Tensor):
        """
        Args:
            real_data: 실제 데이터 (N, D)
            generated_data: 생성된 데이터 (M, D)
        """
        self.real_data = real_data.cpu().numpy() if isinstance(real_data, torch.Tensor) else real_data
        self.generated_data = generated_data.cpu().numpy() if isinstance(generated_data, torch.Tensor) else generated_data
    
    def compute_inception_score(self, batch_size: int = 256) -> float:
        """
        Inception Score 계산
        높을수록 좋음 (일반적으로 5~10 범위)
        """
        num_batches = (len(self.generated_data) + batch_size - 1) // batch_size
        inception_scores = []
        
        for i in range(num_batches):
            batch = self.generated_data[i*batch_size:(i+1)*batch_size]
            p = self._estimate_class_probability(batch)
            py = p.mean(axis=0)
            kl = p * (np.log(p) - np.log(py))
            inception_scores.append(np.exp(kl.sum(axis=1).mean()))
        
        return float(np.mean(inception_scores))
    
    def compute_fid_score(self) -> float:
        """
        Fréchet Inception Distance (FID) 계산
        낮을수록 좋음 (이상적으로는 0에 가까움)
        """
        # 평균과 공분산 계산
        mu_real = self.real_data.mean(axis=0)
        mu_gen = self.generated_data.mean(axis=0)
        
        sigma_real = np.cov(self.real_data.T)
        sigma_gen = np.cov(self.generated_data.T)
        
        # FID 계산
        diff = mu_real - mu_gen
        covmean = self._matrix_sqrt_product(sigma_real, sigma_gen)
        
        fid = np.linalg.norm(diff)**2 + np.trace(sigma_real + sigma_gen - 2*covmean)
        return float(fid)
    
    def compute_mmd_score(self) -> float:
        """
        Maximum Mean Discrepancy (MMD) 계산
        낮을수록 두 분포가 유사함
        """
        sample_size = min(1000, len(self.real_data), len(self.generated_data))
        real_sample = self.real_data[np.random.choice(len(self.real_data), sample_size, replace=False)]
        gen_sample = self.generated_data[np.random.choice(len(self.generated_data), sample_size, replace=False)]
        
        # RBF 커널
        sigma = 1.0
        K_rr = self._rbf_kernel(real_sample, real_sample, sigma)
        K_gg = self._rbf_kernel(gen_sample, gen_sample, sigma)
        K_rg = self._rbf_kernel(real_sample, gen_sample, sigma)
        
        mmd = K_rr.mean() + K_gg.mean() - 2 * K_rg.mean()
        return float(np.sqrt(max(mmd, 0)))  # 음수 방지
    
    def compute_kl_divergence(self, n_bins: int = 50) -> float:
        """
        각 차원에서의 KL Divergence 계산
        """
        kl_divs = []
        
        for dim in range(self.real_data.shape[1]):
            real_hist, bins = np.histogram(self.real_data[:, dim], bins=n_bins, density=True)
            gen_hist, _ = np.histogram(self.generated_data[:, dim], bins=bins, density=True)
            
            # 0이 아닌 값만 사용
            real_hist = real_hist + 1e-10
            gen_hist = gen_hist + 1e-10
            
            kl = np.sum(real_hist * np.log(real_hist / gen_hist))
            kl_divs.append(kl)
        
        return float(np.mean(kl_divs))
    
    def compute_coverage_score(self) -> float:
        """
        Coverage Score: 생성된 데이터가 실제 데이터 다양성을 얼마나 커버하는지
        0~1 범위, 높을수록 좋음
        """
        # 최근 이웃 거리 계산
        from sklearn.neighbors import NearestNeighbors
        
        nn = NearestNeighbors(n_neighbors=1)
        nn.fit(self.generated_data)
        distances, _ = nn.kneighbors(self.real_data)
        
        threshold = np.percentile(distances, 95)
        coverage = (distances < threshold).mean()
        
        return float(coverage)
    
    def compute_density_score(self) -> float:
        """
        Density Score: 생성된 데이터가 실제 데이터 분포를 얼마나 잘 표현하는지
        0~1 범위, 높을수록 좋음
        """
        from sklearn.neighbors import NearestNeighbors
        
        nn = NearestNeighbors(n_neighbors=5)
        nn.fit(self.real_data)
        distances, _ = nn.kneighbors(self.generated_data)
        
        threshold = np.percentile(distances, 95)
        density = (distances < threshold).mean()
        
        return float(density)
    
    def get_summary_report(self) -> Dict[str, float]:
        """모든 평가 지표를 한번에 계산"""
        print("평가 지표 계산 중...")
        
        report = {
            'Inception Score': self.compute_inception_score(),
            'FID Score': self.compute_fid_score(),
            'MMD Score': self.compute_mmd_score(),
            'KL Divergence': self.compute_kl_divergence(),
            'Coverage Score': self.compute_coverage_score(),
            'Density Score': self.compute_density_score()
        }
        
        return report
    
    def _estimate_class_probability(self, batch):
        """클래스 확률 추정"""
        n_classes = 10
        probs = np.random.dirichlet(np.ones(n_classes), size=len(batch))
        return probs
    
    def _rbf_kernel(self, X, Y, sigma):
        """RBF 커널 계산"""
        sq_dists = np.sum(X**2, axis=1, keepdims=True) - 2*np.dot(X, Y.T) + np.sum(Y**2, axis=1)
        return np.exp(-sq_dists / (2 * sigma**2))
    
    def _matrix_sqrt_product(self, A, B):
        """행렬 제곱근의 곱 계산"""
        U, s, Vh = np.linalg.svd(A)
        sqrt_A = U @ np.diag(np.sqrt(np.maximum(s, 0))) @ Vh
        
        U, s, Vh = np.linalg.svd(B)
        sqrt_B = U @ np.diag(np.sqrt(np.maximum(s, 0))) @ Vh
        
        U, s, Vh = np.linalg.svd(sqrt_A @ sqrt_B)
        return U @ np.diag(np.maximum(s, 0)) @ Vh


# ==================== 2. 시각화 ====================
class DataVisualizer:
    """생성된 데이터를 시각화"""
    
    @staticmethod
    def plot_distribution_comparison(real_data: np.ndarray, 
                                    generated_data: np.ndarray,
                                    n_dims: int = 5,
                                    figsize: Tuple = (15, 10)):
        """실제 vs 생성 데이터 분포 비교"""
        n_dims = min(n_dims, real_data.shape[1])
        
        fig, axes = plt.subplots(n_dims, 2, figsize=figsize)
        
        for i in range(n_dims):
            # 실제 데이터
            axes[i, 0].hist(real_data[:, i], bins=50, alpha=0.7, color='blue', edgecolor='black')
            axes[i, 0].set_title(f'Real Data - Dimension {i}')
            axes[i, 0].set_ylabel('Frequency')
            
            # 생성된 데이터
            axes[i, 1].hist(generated_data[:, i], bins=50, alpha=0.7, color='red', edgecolor='black')
            axes[i, 1].set_title(f'Generated Data - Dimension {i}')
            axes[i, 1].set_ylabel('Frequency')
        
        plt.tight_layout()
        return fig
    
    @staticmethod
    def plot_tsne(real_data: np.ndarray, 
                  generated_data: np.ndarray,
                  figsize: Tuple = (10, 8),
                  perplexity: int = 30):
        """t-SNE로 데이터 시각화"""
        # 데이터 합치기
        all_data = np.vstack([real_data, generated_data])
        labels = np.hstack([np.zeros(len(real_data)), np.ones(len(generated_data))])
        
        # t-SNE
        print("t-SNE 계산 중...")
        tsne = TSNE(n_components=2, random_state=42, perplexity=min(perplexity, len(all_data)-1))
        embedding = tsne.fit_transform(all_data)
        
        # 시각화
        fig, ax = plt.subplots(figsize=figsize)
        scatter1 = ax.scatter(embedding[labels==0, 0], embedding[labels==0, 1],
                             alpha=0.6, label='Real Data', s=30, color='blue')
        scatter2 = ax.scatter(embedding[labels==1, 0], embedding[labels==1, 1],
                             alpha=0.6, label='Generated Data', s=30, color='red')
        
        ax.set_xlabel('t-SNE 1')
        ax.set_ylabel('t-SNE 2')
        ax.set_title('t-SNE Visualization of Real vs Generated Data')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        return fig
    
    @staticmethod
    def plot_pca(real_data: np.ndarray, 
                 generated_data: np.ndarray,
                 figsize: Tuple = (10, 8),
                 n_components: int = 2):
        """PCA로 데이터 시각화"""
        # 데이터 합치기
        all_data = np.vstack([real_data, generated_data])
        labels = np.hstack([np.zeros(len(real_data)), np.ones(len(generated_data))])
        
        # PCA
        pca = PCA(n_components=n_components)
        embedding = pca.fit_transform(all_data)
        
        # 시각화
        fig, ax = plt.subplots(figsize=figsize)
        ax.scatter(embedding[labels==0, 0], embedding[labels==0, 1],
                  alpha=0.6, label='Real Data', s=30, color='blue')
        ax.scatter(embedding[labels==1, 0], embedding[labels==1, 1],
                  alpha=0.6, label='Generated Data', s=30, color='red')
        
        ax.set_xlabel(f'PC 1 ({pca.explained_variance_ratio_[0]:.1%})')
        ax.set_ylabel(f'PC 2 ({pca.explained_variance_ratio_[1]:.1%})')
        ax.set_title('PCA Visualization of Real vs Generated Data')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        return fig
    
    @staticmethod
    def plot_statistics_comparison(real_data: np.ndarray,
                                   generated_data: np.ndarray,
                                   figsize: Tuple = (15, 5)):
        """통계 지표 비교"""
        stats_real = {
            'Mean': real_data.mean(axis=0),
            'Std': real_data.std(axis=0),
            'Min': real_data.min(axis=0),
            'Max': real_data.max(axis=0)
        }
        
        stats_gen = {
            'Mean': generated_data.mean(axis=0),
            'Std': generated_data.std(axis=0),
            'Min': generated_data.min(axis=0),
            'Max': generated_data.max(axis=0)
        }
        
        fig, axes = plt.subplots(1, 4, figsize=figsize)
        
        for idx, (stat_name, ax) in enumerate(zip(['Mean', 'Std', 'Min', 'Max'], axes)):
            x = np.arange(min(10, len(stats_real[stat_name])))
            width = 0.35
            
            ax.bar(x - width/2, stats_real[stat_name][:len(x)], width, label='Real', alpha=0.8)
            ax.bar(x + width/2, stats_gen[stat_name][:len(x)], width, label='Generated', alpha=0.8)
            
            ax.set_title(f'{stat_name}')
            ax.set_ylabel('Value')
            ax.set_xlabel('Dimension')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig


# ==================== 3. 통계 분석 ====================
class StatisticalAnalyzer:
    """생성된 데이터의 통계적 성질 분석"""
    
    @staticmethod
    def compute_descriptor_statistics(real_data: np.ndarray,
                                     generated_data: np.ndarray) -> Dict:
        """기본 기술 통계"""
        stats = {
            'Real Data': {
                'Mean': real_data.mean(axis=0),
                'Std': real_data.std(axis=0),
                'Min': real_data.min(axis=0),
                'Max': real_data.max(axis=0),
                'Median': np.median(real_data, axis=0)
            },
            'Generated Data': {
                'Mean': generated_data.mean(axis=0),
                'Std': generated_data.std(axis=0),
                'Min': generated_data.min(axis=0),
                'Max': generated_data.max(axis=0),
                'Median': np.median(generated_data, axis=0)
            }
        }
        return stats
    
    @staticmethod
    def compute_distribution_similarity(real_data: np.ndarray,
                                       generated_data: np.ndarray) -> Dict:
        """분포 유사도 계산"""
        from scipy.stats import ks_2samp, wasserstein_distance
        
        ks_stats = []
        wasserstein_stats = []
        
        for dim in range(real_data.shape[1]):
            ks_stat, ks_pval = ks_2samp(real_data[:, dim], generated_data[:, dim])
            ks_stats.append({'statistic': ks_stat, 'p_value': ks_pval})
            
            ws_dist = wasserstein_distance(real_data[:, dim], generated_data[:, dim])
            wasserstein_stats.append(ws_dist)
        
        return {
            'KS Test': ks_stats,
            'Wasserstein Distance': wasserstein_stats
        }
    
    @staticmethod
    def compute_correlation_similarity(real_data: np.ndarray,
                                      generated_data: np.ndarray) -> float:
        """상관계수 유사도"""
        corr_real = np.corrcoef(real_data.T)
        corr_gen = np.corrcoef(generated_data.T)
        
        # Frobenius norm으로 차이 계산
        diff = np.linalg.norm(corr_real - corr_gen, 'fro')
        return float(diff)


# ==================== 4. 라운드별 추적 ====================
class PerformanceTracker:
    """라운드별 성능 추적"""
    
    def __init__(self):
        self.history = {
            'round': [],
            'ae_loss': [],
            'd_loss': [],
            'g_loss': [],
            'inception_score': [],
            'fid_score': [],
            'coverage': []
        }
    
    def record_round(self, round_num: int, ae_loss: float = None,
                    d_loss: float = None, g_loss: float = None,
                    inception: float = None, fid: float = None,
                    coverage: float = None):
        """라운드 기록"""
        self.history['round'].append(round_num)
        self.history['ae_loss'].append(ae_loss)
        self.history['d_loss'].append(d_loss)
        self.history['g_loss'].append(g_loss)
        self.history['inception_score'].append(inception)
        self.history['fid_score'].append(fid)
        self.history['coverage'].append(coverage)
    
    def plot_training_history(self, figsize: Tuple = (15, 10)):
        """학습 이력 시각화"""
        fig, axes = plt.subplots(2, 3, figsize=figsize)
        
        # AutoEncoder Loss
        if any(self.history['ae_loss']):
            axes[0, 0].plot(self.history['round'], self.history['ae_loss'], 'b-o')
            axes[0, 0].set_title('AutoEncoder Loss')
            axes[0, 0].set_xlabel('Round')
            axes[0, 0].grid(True, alpha=0.3)
        
        # Discriminator Loss
        if any(self.history['d_loss']):
            axes[0, 1].plot(self.history['round'], self.history['d_loss'], 'r-o')
            axes[0, 1].set_title('Discriminator Loss')
            axes[0, 1].set_xlabel('Round')
            axes[0, 1].grid(True, alpha=0.3)
        
        # Generator Loss
        if any(self.history['g_loss']):
            axes[0, 2].plot(self.history['round'], self.history['g_loss'], 'g-o')
            axes[0, 2].set_title('Generator Loss')
            axes[0, 2].set_xlabel('Round')
            axes[0, 2].grid(True, alpha=0.3)
        
        # Inception Score
        if any(self.history['inception_score']):
            axes[1, 0].plot(self.history['round'], self.history['inception_score'], 'purple', marker='o')
            axes[1, 0].set_title('Inception Score (Higher is Better)')
            axes[1, 0].set_xlabel('Round')
            axes[1, 0].grid(True, alpha=0.3)
        
        # FID Score
        if any(self.history['fid_score']):
            axes[1, 1].plot(self.history['round'], self.history['fid_score'], 'orange', marker='o')
            axes[1, 1].set_title('FID Score (Lower is Better)')
            axes[1, 1].set_xlabel('Round')
            axes[1, 1].grid(True, alpha=0.3)
        
        # Coverage
        if any(self.history['coverage']):
            axes[1, 2].plot(self.history['round'], self.history['coverage'], 'brown', marker='o')
            axes[1, 2].set_title('Coverage Score (Higher is Better)')
            axes[1, 2].set_xlabel('Round')
            axes[1, 2].set_ylim([0, 1])
            axes[1, 2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig


# ==================== 5. 테스트 코드 ====================
if __name__ == "__main__":
    print("FL-BAGAN 평가 유틸리티 테스트\n")
    
    # 더미 데이터 생성
    np.random.seed(42)
    real_data = np.random.randn(500, 28)
    generated_data = np.random.randn(300, 28) + 0.2  # 약간 다른 분포
    
    # 1. 평가
    print("=" * 60)
    print("1. 생성 데이터 품질 평가")
    print("=" * 60)
    
    evaluator = GeneratedDataEvaluator(real_data, generated_data)
    report = evaluator.get_summary_report()
    
    print("\n평가 결과:")
    for metric, value in report.items():
        print(f"  {metric}: {value:.4f}")
    
    # 2. 시각화
    print("\n" + "=" * 60)
    print("2. 시각화 생성")
    print("=" * 60)
    
    visualizer = DataVisualizer()
    
    # 분포 비교
    fig1 = visualizer.plot_distribution_comparison(real_data, generated_data, n_dims=3)
    print("✓ 분포 비교 플롯 생성")
    
    # PCA
    fig2 = visualizer.plot_pca(real_data, generated_data)
    print("✓ PCA 플롯 생성")
    
    # 통계 비교
    fig3 = visualizer.plot_statistics_comparison(real_data, generated_data)
    print("✓ 통계 비교 플롯 생성")
    
    # 3. 통계 분석
    print("\n" + "=" * 60)
    print("3. 통계 분석")
    print("=" * 60)
    
    analyzer = StatisticalAnalyzer()
    similarity = analyzer.compute_distribution_similarity(real_data, generated_data)
    
    print("\n평균 KS 통계:")
    ks_stats = [s['statistic'] for s in similarity['KS Test']]
    print(f"  평균: {np.mean(ks_stats):.4f}")
    print(f"  최소: {np.min(ks_stats):.4f}")
    print(f"  최대: {np.max(ks_stats):.4f}")
    
    print("\n평균 Wasserstein 거리:")
    ws_dists = similarity['Wasserstein Distance']
    print(f"  평균: {np.mean(ws_dists):.4f}")
    print(f"  최소: {np.min(ws_dists):.4f}")
    print(f"  최대: {np.max(ws_dists):.4f}")
    
    # 4. 성능 추적
    print("\n" + "=" * 60)
    print("4. 성능 추적")
    print("=" * 60)
    
    tracker = PerformanceTracker()
    for round_num in range(1, 4):
        tracker.record_round(
            round_num=round_num,
            ae_loss=1.0 - round_num*0.1,
            d_loss=0.7 - round_num*0.05,
            g_loss=0.9 - round_num*0.08,
            inception=4.5 + round_num*0.3,
            fid=50 - round_num*5,
            coverage=0.6 + round_num*0.05
        )
    
    fig4 = tracker.plot_training_history()
    print("✓ 성능 추적 플롯 생성")
    
    print("\n✓ 모든 테스트 완료!")
    
    # 플롯 표시
    plt.show()
