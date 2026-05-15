import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from SVM import SVM

plt.rcParams.update({
    'font.size': 12,
    'axes.titlesize': 13,
    'axes.labelsize': 11,
    'legend.fontsize': 9,
    'figure.dpi': 150,
})

# 设置随机种子，结果可复现
np.random.seed(42)

# 总样本数
n_samples = 1000
# 每类500个
n = n_samples // 2

#生成类别0：直线 y = x 下方样本 + 少量噪声
x0 = np.random.uniform(-5, 5, n)
y0 = x0 - 2 + np.random.normal(0, 0.3, n)  # 偏移+高斯噪声
label0 = np.zeros(n)

#生成类别1：直线 y = x 上方样本 + 少量噪声
x1 = np.random.uniform(-5, 5, n)
y1 = x1 + 2 + np.random.normal(0, 0.3, n)
label1 = np.ones(n)

# 拼接数据 + 生成标签
X_0 = np.column_stack([x0, y0])  # 形状: (500, 2)
X_1 = np.column_stack([x1, y1])
X = np.vstack([X_0, X_1])

y = np.hstack([label0, label1])  # 标签：-1 / +1

y = np.where(y <= 0, -1, +1)
#打乱数据
idx = np.random.permutation(n_samples)
X = X[idx, :]
y = y[idx]



model_linear = SVM(X, y, is_soft=True, kernel='linear', C=1.0, tol=1e-3)
model_linear.fit()
model_rbf = SVM(X, y, is_soft=True, kernel='rbf', C=1.0,
                gamma=1.0, tol=1e-3)
model_rbf.fit()

model_linear.plot_decision_boundary(save_path="./outputs/linear_kernel_decision_boundary.png")
model_rbf.plot_decision_boundary(save_path="./outputs/rbf_kernel_decision_boundary.png")

