#!/usr/bin/env python3

import numpy as np
import matplotlib.pyplot as plt
import polars as pl
from SVM import SVM
from utils.n_fold import n_fold
from utils.Normalization import normalize

Data_Path = "data/australian.csv"

# 读取LibSVM格式数据
def load_libsvm_data(filepath):
    X = []
    y = []
    max_feature_idx = 0
    
    with open(filepath, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            
            # 第一个是标签
            label = float(parts[0])
            y.append(label)
            
            # 解析特征
            features = {}
            for part in parts[1:]:
                if ':' in part:
                    idx, val = part.split(':')
                    idx = int(idx)
                    val = float(val)
                    features[idx] = val
                    if idx > max_feature_idx:
                        max_feature_idx = idx
            
            # 转换为稠密向量
            x_row = [features.get(i, 0.0) for i in range(1, max_feature_idx + 1)]
            X.append(x_row)
    
    return np.array(X), np.array(y)

# 加载数据
X, y = load_libsvm_data(Data_Path)
#前50条数据
X = X[:50, 1:]
y = y[:50]
#归一化到 [0, 1]
X = normalize(X)

cv = 5
folds = n_fold(X, y, cv=cv)


import os

# 创建输出目录
os.makedirs("./outputs_task3", exist_ok=True)
result_linear = []
result_rbf = []

for i in range(cv):
    val = folds[i]
    train = np.concatenate([folds[j] for j in range(cv) if j != i])
    model_linear = SVM(X[train], y[train], is_soft=True, kernel='linear', C=1.0, tol=1e-3)
    model_linear.fit()
    result_linear.append(model_linear.get_performance(X[val], y[val]))
    model_linear.plot_decision_boundary(save_path=f"./outputs_task3/linear_kernel_decision_boundary_{i}.png")
    model_rbf = SVM(X[train], y[train], is_soft=True, kernel='rbf', C=1.0,  
                gamma=1.0, tol=1e-3)
    model_rbf.fit()
    result_rbf.append(model_rbf.get_performance(X[val], y[val]))
    model_rbf.plot_decision_boundary(save_path=f"./outputs_task3/rbf_kernel_decision_boundary_{i}.png")

print(result_linear)
print(result_rbf)
average_linear = np.mean([float(result_linear[i]["测试精度"]) for i in range(cv)])
average_rbf = np.mean([float(result_rbf[i]["测试精度"]) for i in range(cv)])
print(average_linear)
print(average_rbf)

result_linear_sklearn = []
result_rbf_sklearn = []
#以下是用sklearn标准的SVM的实现
from sklearn.svm import SVC
for i in range(cv):
    val = folds[i]
    train = np.concatenate([folds[j] for j in range(cv) if j != i])
    model_linear = SVC(kernel='linear', C=1.0, tol=1e-3)
    model_linear.fit(X[train], y[train])
    result_linear_sklearn.append(model_linear.score(X[val], y[val]))
    model_rbf = SVC(kernel='rbf', C=1.0, tol=1e-3)
    model_rbf.fit(X[train], y[train])
    result_rbf_sklearn.append(model_rbf.score(X[val], y[val]))
print("-----------------")
print("sklearn_linear_kernel_decision_boundary")
print(result_linear_sklearn)
print(result_rbf_sklearn)
