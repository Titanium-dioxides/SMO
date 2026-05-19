import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from mul_SVM import MultiClassSVM
# 假设上面的代码已经运行或导入

# 1. 生成 3D 数值数据
X, Y_int = make_blobs(n_samples=300, centers=3, random_state=42, cluster_std=1.5)

# 2. 模拟真实业务数据：加一列字符串枚举特征，把Y变成字符串
X_raw = np.hstack([X, np.random.choice(['Type_A', 'Type_B'], size=(len(X), 1))])
Y_raw = np.array(['Cat' if y==0 else 'Dog' if y==1 else 'Bird' for y in Y_int])

X_train, X_test, Y_train, Y_test = train_test_split(X_raw, Y_raw, test_size=0.3, random_state=42)

# ==========================================
# 测试 1：软投票与硬投票对比
# ==========================================
print("Training Soft Voting SVM...")
svm_soft = MultiClassSVM(voting='soft', kernel='rbf', C=10.0, gamma=0.5)
svm_soft.fit(X_train, Y_train, verbose=False)

print("Training Hard Voting SVM...")
svm_hard = MultiClassSVM(voting='hard', kernel='rbf', C=10.0, gamma=0.5)
svm_hard.fit(X_train, Y_train, verbose=False)

# 预测并计算精度
pred_soft = svm_soft.predict(X_test)
pred_hard = svm_hard.predict(X_test)

print(f"Soft Voting Accuracy: {accuracy_score(Y_test, pred_soft):.4f}")
print(f"Hard Voting Accuracy: {accuracy_score(Y_test, pred_hard):.4f}")

# ==========================================
# 测试 2：绘图对比
# ==========================================
fig, axs = plt.subplots(1, 2, figsize=(16, 6))

# 绘图函数会自动取前两列数值特征画坐标轴，第3列字符串特征参与编码计算但不参与画轴
svm_soft.plot_decision_boundary(X_train, Y_train, ax=axs[0], title="Soft Voting (RBF)")
svm_hard.plot_decision_boundary(X_train, Y_train, ax=axs[1], title="Hard Voting (RBF)")

plt.tight_layout()
plt.show()

# ==========================================
# 测试 3：JSON 保存与加载
# ==========================================
print("\nSaving model to JSON...")
svm_soft.save("multi_svm_test.json")

print("Loading model from JSON...")
loaded_svm = MultiClassSVM.load("multi_svm_test.json")

pred_loaded = loaded_svm.predict(X_test)
print(f"Loaded Model Accuracy: {accuracy_score(Y_test, pred_loaded):.4f}")

# 画图验证加载后的模型决策边界是否一致
fig, ax = plt.subplots(figsize=(8, 6))
loaded_svm.plot_decision_boundary(X_train, Y_train, ax=ax, title="Loaded Model from JSON")
plt.show()