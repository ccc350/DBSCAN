import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import kurtosis, skew
from scipy.fft import rfft, rfftfreq
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA

# ----- 1. 特征提取函数 -----

# 提取时域特征
def extract_time_features(signal):
    # 计算信号的均值
    mean_val = np.mean(signal)
    # 计算信号的标准差
    std_val = np.std(signal)
    # 计算信号的峭度（kurtosis），表示信号分布的尾部特征
    kurt_val = kurtosis(signal)
    # 计算信号的偏度（skewness），表示信号分布的对称性
    skew_val = skew(signal)
    # 计算信号的峰峰值，即最大值与最小值的差
    peak_to_peak = np.ptp(signal)
    # 计算信号的均方根（RMS）
    rms_val = np.sqrt(np.mean(signal**2))
    # 返回所有时域特征
    return [mean_val, std_val, kurt_val, skew_val, peak_to_peak, rms_val]

# 提取频域特征
def extract_freq_features(signal, fs):
    N = len(signal)  # 获取信号的长度
    # 计算信号的频率范围
    freqs = rfftfreq(N, d=1/fs)
    # 计算信号的快速傅里叶变换（FFT）
    fft_vals = np.abs(rfft(signal))
    # 计算频谱的功率
    fft_power = fft_vals**2

    # 计算信号的主频，即最大功率对应的频率
    main_freq = freqs[np.argmax(fft_power)]
    # 计算频谱质心，表示频谱的重心位置
    spectral_centroid = np.sum(freqs * fft_power) / np.sum(fft_power)
    # 计算带宽，表示频谱的宽度
    bandwidth = np.sqrt(np.sum(((freqs - spectral_centroid)**2) * fft_power) / np.sum(fft_power))
    # 计算频谱熵，反映信号的复杂度
    psd_norm = fft_power / np.sum(fft_power)
    spectral_entropy = -np.sum(psd_norm * np.log2(psd_norm + 1e-12))
    # 返回频域特征
    return [main_freq, spectral_centroid, bandwidth, spectral_entropy]

# 提取dB值特征
def extract_db_features(signal):
    # 计算信号的功率
    power = np.mean(signal**2)
    # 将功率转换为dB值
    db_val = 10 * np.log10(power + 1e-12)
    # 返回dB特征
    return [db_val]

# ----- 2. DBSCAN 聚类函数 -----

# DBSCAN 聚类
def dbscan_clustering(X, eps=0.5, min_samples=5):
    # 初始化 DBSCAN 聚类算法
    dbscan = DBSCAN(eps=eps, min_samples=min_samples)
    # 进行聚类分析
    labels = dbscan.fit_predict(X)
    # 返回聚类标签
    return labels

# ----- 3. 数据处理 -----

# 假设有多个通道数据
# all_channels: 每个元素是一个代表信号通道的 NumPy 数组
# fs: 采样率
fs = 1000  # 示例采样率

# 假设的信号数据，生成 10 个通道，每个通道 1000 个采样点
N = 10  # 10个通道
T = 1000  # 每个通道的数据长度
np.random.seed(42)  # 固定随机种子确保结果可复现
# 生成信号数据，包含高斯噪声和 50Hz 正弦波
all_channels = [np.random.randn(T) + np.sin(2 * np.pi * 50 * np.linspace(0, T/fs, T)) for _ in range(N)]

# 提取所有通道的时域、频域和dB值特征
features = []
for ch in all_channels:
    # 提取每个通道的时域特征
    time_f = extract_time_features(ch)
    # 提取每个通道的频域特征
    freq_f = extract_freq_features(ch, fs)
    # 提取每个通道的dB特征
    db_f = extract_db_features(ch)
    # 将所有特征拼接到一起
    features.append(time_f + freq_f + db_f)

# 特征标准化
X = StandardScaler().fit_transform(features)  # 标准化特征

# ----- 4. DBSCAN 聚类分析 -----

# 设置 DBSCAN 聚类的邻域参数 eps 和最小样本数 min_samples
labels_dbscan = dbscan_clustering(X, eps=1.5, min_samples=2)

# ----- 5. 可视化聚类结果 -----

# 使用PCA降维到二维，方便可视化
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)  # 将特征降到二维

# DBSCAN 聚类结果可视化
plt.figure(figsize=(8, 6))
# 绘制二维散点图，点的颜色表示聚类标签
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=labels_dbscan, cmap='rainbow')
plt.title('DBSCAN Clustering Results')
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.colorbar(label='Cluster Label')
plt.show()  

# ----- 6. 聚类结果输出 -----
# 输出 DBSCAN 聚类标签
print("DBSCAN Clustering Labels:", labels_dbscan)
