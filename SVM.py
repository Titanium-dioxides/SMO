from tkinter import NO
import numpy as np
import matplotlib.pyplot as plt
import polars as pl
import json

class SVM:
    def __init__(self, X, Y, is_soft=True, kernel='linear', C=1.0, gamma=0.10, coef0=0.0,
                 kernel_fun=lambda x,y: np.dot(x,y), degree=2, tol=0.001,max_iter=10000) -> None:
        self.X = X
        self.Y = Y
        self.n, self.m = self.X.shape # n:样本数 m:特征数
        self.max_iter = max_iter # 最大迭代次数

        self.b = 0.0
        self.is_soft = is_soft # 是否软间隔
        self.C = C if is_soft else np.inf # 软间隔参数
        self.coef0 =  coef0 # 核函数常数项(coef0)
        self.kernel = kernel # 核函数
        self.alpha = np.zeros(self.n)
        self.tol = tol
        self.support_vector_indices= None
        self.gamma = gamma
        self.degree = degree

        if kernel == 'linear':
            self.kernel_function = lambda x,y: np.dot(x,y)
        elif kernel == 'rbf':
            self.kernel_function = lambda x,y: np.exp(-gamma*np.linalg.norm(x-y)**2)
        elif kernel == 'sigmoid':
            self.kernel_function = lambda x,y: np.tanh(gamma*np.dot(x,y)+coef0)
        elif kernel == 'poly':
            self.kernel_function = lambda x,y: (gamma*np.dot(x,y)+coef0)**degree
        else:
            self.kernel_function = kernel_fun
    def _precompute_gram_matrix_(self):

        # 计算Gram矩阵
        self.K = np.zeros((self.n, self.n))
        for i in range(self.n):
            for j in range(i, self.n):
                self.K[i, j] = self.kernel_function(self.X[i], self.X[j])
                self.K[j, i] = self.K[i, j]
        
        
    def select_j(self, index_i, E_list):
        #启发式选择第二个样本，使 |E_i - E_j| 最大
        # 优先遍历选择非边界样本 (0 < alpha < C)
        # 若无非边界样本或未找到，遍历所有样本
        n = len(E_list)
        max_step = -1  # 存储最大的 |E_i - E_j|
        best_j = -1    # 存储最优j
        
        # 优先遍历选择非边界样本 (0 < alpha < C)
        non_bound_indices = [j for j in range(n) if j != index_i and 0 < self.alpha[j] < self.C]
        
        if non_bound_indices:
            for j in non_bound_indices:
                current_step = abs(E_list[index_i] - E_list[j])  
                if current_step > max_step:
                    max_step = current_step
                    best_j = j
            if best_j != -1:
                return best_j

        # 若无非边界样本或未找到，遍历所有样本
        all_indices = [j for j in range(n) if j != index_i]
        for j in all_indices:
            current_step = abs(E_list[index_i] - E_list[j])
            if current_step > max_step:
                max_step = current_step
                best_j = j
        return best_j

    def E(self, idx):
        f = 0
        for j in range(self.n):
            f += self.alpha[j] * self.Y[j] * self.K[j, idx]
        f += self.b
        # 标准SVM误差定义 E = f(x) - y
        return f - self.Y[idx]

    def KKT_tolerance(self, index):
        y_i = self.Y[index]
        f_i = 0.0
        for j in range(self.n):
            f_i += self.alpha[j] * self.Y[j] * self.K[j, index]
        f_i += self.b
        r = y_i * f_i  # y_i * f_i 的值
        
        # 计算KKT条件的违反程度，而非强行计算 |y_i*f_i - 1|
        if self.alpha[index] <= 0:
            # alpha = 0 时，要求 y_i*f_i >= 1。若满足则违反度为0，否则为 1 - r
            return max(0, 1 - r)
        elif self.alpha[index] >= self.C:
            # alpha = C 时，要求 y_i*f_i <= 1。若满足则违反度为0，否则为 r - 1
            return max(0, r - 1)
        else:
            # 0 < alpha < C 时，要求 y_i*f_i = 1。违反度为 |r - 1|
            return abs(r - 1)

    def SMO(self, max_iter=1000):
        for iteration in range(max_iter):
            kkt_list = [self.KKT_tolerance(i) for i in range(self.n)]
            
            # 所有样本的KKT违反程度都小于容忍度，算法收敛
            if np.max(kkt_list) < self.tol:
                print(f"在 {iteration}代收敛")
                break
                
            E_list = [self.E(i) for i in range(self.n)]
            sorted_index = np.argsort(kkt_list)
            index_i = sorted_index[-1] # 选取违反KKT条件最严重的作为第一个变量
            
            index_j = self.select_j(index_i, E_list)
            if index_j == -1:
                continue # 找不到合适的第二个变量

            Y_i = self.Y[index_i]
            Y_j = self.Y[index_j]
            
            # 计算上下界 L 和 H
            if Y_i * Y_j > 0:
                L = max(0, self.alpha[index_i] + self.alpha[index_j] - self.C)
                H = min(self.C, self.alpha[index_i] + self.alpha[index_j])
            else:
                L = max(0, self.alpha[index_j] - self.alpha[index_i])
                H = min(self.C, self.alpha[index_j] - self.alpha[index_i] + self.C)
            
            if L >= H:
                continue # 上下界异常，无法优化此对

            Kii = self.kernel_function(self.X[index_i], self.X[index_i])
            Kjj = self.kernel_function(self.X[index_j], self.X[index_j])
            Kij = self.kernel_function(self.X[index_i], self.X[index_j])
            
            #利用二次函数性质求解极大点，即目标函数二阶导数为0的点
            eta = Kii + Kjj - 2 * Kij
            if eta <= 0:
                continue # eta必须大于0，否则跳过

            alpha_i_old = self.alpha[index_i]
            alpha_j_old = self.alpha[index_j]

            # 使用标准SMO解析解公式更新 alpha_j
            temp = alpha_j_old + Y_j * (E_list[index_i] - E_list[index_j]) / eta
            new_alphaj = np.clip(temp, L, H)

            # 根据等式约束更新 alpha_i (不需要用L,H裁剪，只需保证在[0,C]之间防止浮点溢出)
            new_alphaai = alpha_i_old + Y_i * Y_j * (alpha_j_old - new_alphaj)
            new_alphaai = np.clip(new_alphaai, 0, self.C)

            delta_alpha_i = new_alphaai - alpha_i_old
            delta_alpha_j = new_alphaj - alpha_j_old

            # 根据支持向量位置决定偏置b的更新方式
            b1_new = self.b - E_list[index_i] - Y_i * delta_alpha_i * Kii - Y_j * delta_alpha_j * Kij
            b2_new = self.b - E_list[index_j] - Y_i * delta_alpha_i * Kij - Y_j * delta_alpha_j * Kjj

            if 0 < new_alphaai < self.C:
                self.b = b1_new
            elif 0 < new_alphaj < self.C:
                self.b = b2_new
            else:
                self.b = (b1_new + b2_new) / 2

            self.alpha[index_i] = new_alphaai
            self.alpha[index_j] = new_alphaj
            
        else:
            print(f"在 {max_iter}次迭代后未收敛，终止")
            
    def fit(self):
        self._precompute_gram_matrix_()
        self.SMO(max_iter=self.max_iter)
        kkt_list = [self.KKT_tolerance(i) for i in range(self.n)]
        print(f"最终最大KKT违反程度:", np.max(kkt_list))
        #存储关于每一个样本的alpha值，如果alpha值为0，说明该样本不是支持向量，否则是支持向量
        self.alpha_list = self.alpha.tolist()
        self.support_vector_indices = [i for i in range(self.n) if self.alpha_list[i] > self.tol]

    def predict(self, X_test):
        # 提取支持向量（alpha > 0 的点）
            
        sv_alphas = self.alpha[self.support_vector_indices]
        sv_Y = self.Y[self.support_vector_indices]
        sv_X = self.X[self.support_vector_indices]

        m_test = X_test.shape[0]
        predictions = np.zeros(m_test)
        
        for i in range(m_test):
            f = 0
            for j in range(len(sv_alphas)):
                # 只需用支持向量计算核函数
                f += sv_alphas[j] * sv_Y[j] * self.kernel_function(sv_X[j], X_test[i])
            f += self.b
            predictions[i] = 1 if f >= 0 else -1
            
        return predictions

    def save(self, filepath: str):
        """将模型参数保存为 JSON 文件"""
        if self.X is None:
            raise RuntimeError("模型未训练，无法保存")

        sv_idx = [i for i in range(self.n) if self.alpha[i] > self.tol]
        
        # 构建可序列化的字典 (关键：将 numpy 类型转为 python 原生类型)
        model_data = {
            "hyperparams": {
                "C": float(self.C) if self.is_soft else float(self.C), 
                "kernel": self.kernel,
                "gamma": float(self.gamma),
                "coef0": float(self.coef0),
                "degree": int(self.degree),
                "is_soft": bool(self.is_soft)
            },
            "trained_params": {
                "b": float(self.b),
                "alphas": self.alpha[sv_idx].tolist(), # ndarray -> list
                "Y_sv": self.Y[sv_idx].tolist(),
                "X_sv": self.X[sv_idx].tolist()        # 2D ndarray -> list of lists
            }
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(model_data, f, indent=4)
        print(f"Model 保存到 {filepath}")
    @classmethod
    def load(cls, X, Y, filepath: str) -> 'SVM':
        """从 JSON 文件加载模型参数"""
        with open(filepath, 'r', encoding='utf-8') as f:
            model_data = json.load(f)
            
        hp = model_data["hyperparams"]
        tp = model_data["trained_params"]
        
        # 将列表转回 numpy 数组
        X_sv = np.array(tp["X_sv"])
        Y_sv = np.array(tp["Y_sv"])
        
        # 实例化 SVM (用支持向量代替全量数据，这样预测时计算量小)
        instance = cls(
            X=X_sv, Y=Y_sv, 
            is_soft=hp["is_soft"], 
            kernel=hp["kernel"],
            C=hp["C"], 
            gamma=hp["gamma"], 
            coef0=hp["coef0"], 
            degree=hp["degree"]
        )
        
        # 恢复训练得到的参数
        instance.b = float(tp["b"])
        instance.alpha = np.array(tp["alphas"])

        # 必须重新计算支持向量间的 Gram 矩阵，predict 中的 E 计算依赖它
        instance._precompute_gram_matrix_()
        
        return instance
    def decision(self, X_test):
        sv_idx = self.support_vector_indices
        sv_alphas = self.alpha[sv_idx]
        sv_Y = self.Y[sv_idx]
        sv_X = self.X[sv_idx]
        m_test = X_test.shape[0]
        decision_values = np.zeros(m_test)
        
        for i in range(m_test):
            f = 0
            for j in range(len(sv_alphas)):
                f += sv_alphas[j] * sv_Y[j] * self.kernel_function(sv_X[j], X_test[i])
            f += self.b
            decision_values[i] = f
            
        return decision_values
    def get_support_vector(self):
        return self.X[self.support_vector_indices]
    def plot_decision_boundary(self, ax=None, save_path: str|None = None, title="SVM Decision Boundary"):
        # 绘制 SVM 的决策边界、间隔边界和支持向量
        if self.X is None:
            raise RuntimeError("模型未训练，无法绘图")
        X = self.X
        Y = self.Y
        m = self.m

        # 区分两类样本
        class_pos = X[Y == 1]
        class_neg = X[Y == -1]

        # 获取支持向量索引
        sv_idx = self.alpha > 1e-7

        if ax is None:
            fig, ax = plt.subplots(1, 1, figsize=(8, 6))

   
        # 一维数据 

        if m == 1:
            ax.scatter(class_pos[:, 0], np.zeros(len(class_pos)), marker='o', c='b', label='Class +1', zorder=3)
            ax.scatter(class_neg[:, 0], np.zeros(len(class_neg)), marker='s', c='r', label='Class -1', zorder=3)
            ax.scatter(X[sv_idx, 0], np.zeros(np.sum(sv_idx)), s=150, facecolors='none', edgecolors='k', linewidths=2, label='Support Vectors', zorder=4)

            # 画决策函数曲线
            x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
            x_plot = np.linspace(x_min, x_max, 200).reshape(-1, 1)
            f_plot = self.decision(x_plot)

            ax.plot(x_plot, f_plot, 'g-', label='f(x)')
            ax.axhline(0, color='k', linestyle='-', linewidth=1) # f(x) = 0
            ax.axhline(1, color='gray', linestyle='--', linewidth=1) # f(x) = +1
            ax.axhline(-1, color='gray', linestyle='--', linewidth=1) # f(x) = -1
            
            ax.set_xlabel("Feature x")
            ax.set_ylabel("Decision Value f(x)")
            ax.set_title(title)
            ax.legend()
            if save_path is not None:
                plt.savefig(save_path)
                plt.close()


        # 二维及以上数据

        else:
            if m > 2:
                print(" 数据维度 > 2，正在绘制前两个特征的 2D 切片 (其余特征固定为均值)。")
            
            # 提取前两维用于绘图
            x0_min, x0_max = X[:, 0].min() - 1, X[:, 0].max() + 1
            x1_min, x1_max = X[:, 1].min() - 1, X[:, 1].max() + 1
            
            # 生成网格
            xx0, xx1 = np.meshgrid(np.arange(x0_min, x0_max, 0.05),
                                   np.arange(x1_min, x1_max, 0.05))
            
            # 构造预测用的网格点矩阵
            grid_points_2d = np.c_[xx0.ravel(), xx1.ravel()]
            
            # 如果是多维数据，需要补齐其余维度的均值
            if m > 2:
                other_dims_mean = X[:, 2:].mean(axis=0)
                other_dims_grid = np.tile(other_dims_mean, (grid_points_2d.shape[0], 1))
                grid_points_full = np.hstack([grid_points_2d, other_dims_grid])
            else:
                grid_points_full = grid_points_2d

            # 计算网格上的决策函数值
            Z = self.decision(grid_points_full)
            Z = Z.reshape(xx0.shape)

            # 1. 画背景颜色 (分类区域)
            ax.contourf(xx0, xx1, Z, levels=[-100, 0, 100], colors=['#FFAAAA', '#AAAAFF'], alpha=0.4)

            # 2. 画决策超平面 (f(x) = 0) 和 间隔边界 (f(x) = ±1)
            ax.contour(xx0, xx1, Z, levels=[0], colors='k', linestyles='-', linewidths=2)
            ax.contour(xx0, xx1, Z, levels=[-1, 1], colors='gray', linestyles='--', linewidths=1.5)

            # 3. 画两类样本点
            ax.scatter(class_pos[:, 0], class_pos[:, 1], marker='o', c='b', label='Class +1', zorder=3)
            ax.scatter(class_neg[:, 0], class_neg[:, 1], marker='s', c='r', label='Class -1', zorder=3)

            # 4. 标记支持向量 (用空心圆圈出)
            ax.scatter(X[sv_idx, 0], X[sv_idx, 1], s=150, facecolors='none', edgecolors='k', linewidths=2, label='Support Vectors', zorder=4)

            ax.set_xlabel("Feature 0")
            ax.set_ylabel("Feature 1")
            ax.set_title(title)
            ax.legend()
            if save_path is not None:
                plt.savefig(save_path)
                plt.close()

        return ax
    def get_support_vector_count(self) -> int:
        """获取支持向量的个数"""
        if self.alpha is None:
            return 0
        # alpha 大于一个极小值的样本即为支持向量
        return int(np.sum(self.alpha > self.tol))

    def get_training_accuracy(self) -> float:
        """计算模型在训练集上的精度"""
        if self.X is None:
            raise RuntimeError("模型未训练，无法计算训练精度")
        predictions = self.predict(self.X)
        return float(np.mean(predictions == self.Y))

    def get_testing_accuracy(self, X_test: np.ndarray, Y_test: np.ndarray) -> float:
        """计算模型在测试集上的精度"""
        if self.X is None:
            raise RuntimeError("模型未训练，无法计算测试精度")
        predictions = self.predict(X_test)
        return float(np.mean(predictions == Y_test))

    def get_performance(self, X_test = None, Y_test = None) -> dict:
        """
        综合获取模型性能指标，并打印报告
        如果提供了 X_test 和 Y_test，则会计算并包含测试精度
        """
        sv_count = self.get_support_vector_count()
        train_acc = self.get_training_accuracy()
        total_samples = self.n

        performance = {
            "总样本数": total_samples,
            "支持向量数": sv_count,
            "支持向量占比": f"{sv_count/total_samples:.2%}" if total_samples > 0 else "N/A",
            "训练精度": f"{train_acc:.4f}"
        }
        print("       SVM Model Performance       ")

        print(f"总样本数 : {total_samples}")    
        print(f"支持向量数 : {sv_count} ({performance['支持向量占比']})")
        print(f"训练精度      : {train_acc:.4f}")

        if X_test is not None and Y_test is not None:
            test_acc = self.get_testing_accuracy(X_test, Y_test)
            performance["测试精度"] = f"{test_acc:.4f}"
            print(f"测试精度       : {test_acc:.4f}")
        
        return performance

if __name__ == "__main__":
    import polars as pl
    df = pl.read_csv("wine_qulity/winequality-red.csv", separator=";")
    #取前50条数据
    df = df.head(50)
    X = df[:, :-1].to_numpy()
    Y = df[:, -1].to_numpy().astype(float)
    
    # 划分数据集,Y中大于6为1，小于等于6为-1
    Y = np.where(Y > 6, 1, -1)
    
    # 划分数据集
    from utils.train_test_split import train_test_split

    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)
    
    # 实例化 SVM
    svm = SVM(X_train, Y_train, C=1.0, kernel="rbf",max_iter=10000)
    # 训练模型
    svm.fit()
    # 预测测试集
    Y_pred = svm.predict(X_test)
    svm.save("SVM_MODEL/ wine_model.json")
    # 评估模型
    accuracy = np.mean(Y_pred == Y_test)
    print(f"测试集准确率: {accuracy:.4f}")