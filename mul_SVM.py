import numpy as np
from SVM import SVM as SVMClassifier
import json
import matplotlib.pyplot as plt
def svm_encode_X(X, encodings=None):
    X = np.asarray(X, dtype=object)
    if X.ndim == 1: X = X.reshape(-1, 1)
    is_train = encodings is None
    if is_train: encodings = {}
    new_cols = []
    for i in range(X.shape[1]):
        col = X[:, i]
        try:
            new_cols.append(col.astype(float).reshape(-1, 1))
        except ValueError:
            unique_vals = np.sort(np.unique(col)) if is_train else encodings.get(i, np.array([]))
            if is_train: encodings[i] = unique_vals
            one_hot = np.zeros((len(col), len(unique_vals)), dtype=float)
            for j, val in enumerate(unique_vals):
                one_hot[:, j] = (col == val).astype(float)
            new_cols.append(one_hot)
    X_encoded = np.hstack(new_cols)
    return (X_encoded, encodings) if is_train else X_encoded
class LabelEncoder:
    def __init__(self):
        self.classes_ = None
        self.map_ = None
        self.inv_map_ = None

    def fit_transform(self, y):
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        # 映射为自然数 0, 1, 2... K-1
        self.map_ = {c: i for i, c in enumerate(self.classes_)}
        self.inv_map_ = {i: c for c, i in self.map_.items()}
        return self.transform(y)

    def transform(self, y):
        return np.array([self.map_[yi] for yi in np.asarray(y)], dtype=int)

    def inverse_transform(self, y):
        return np.array([self.inv_map_[yi] for yi in np.asarray(y)], dtype=object)
class MultiClassSVM:
    def __init__(self, voting='soft', **svm_params):
        """
        voting: 'hard' (少数服从多数) 或 'soft' (决策值加权，推荐)
        svm_params: 传递给底层 SVM 的参数 (如 C, kernel, gamma)
        """
        self.voting = voting
        self.svm_params = svm_params
        self.classifiers = []
        self.x_encodings = None
        self.y_encoder = LabelEncoder()
        self.n_classes_ = 0

    def fit(self, X, Y, verbose=True):
        # 1. 特征编码 (处理枚举特征 -> 独热)
        X_enc, self.x_encodings = svm_encode_X(X)
        # 2. 标签编码 (处理枚举标签 -> 自然数 0~K-1)
        Y_enc = self.y_encoder.fit_transform(Y)
        self.n_classes_ = len(self.y_encoder.classes_)

        # 3. OvO 训练：遍历所有类别对
        for i in range(self.n_classes_):
            for j in range(i + 1, self.n_classes_):
                # 抽取属于 i 和 j 的样本
                mask = (Y_enc == i) | (Y_enc == j)
                X_pair = X_enc[mask]
                Y_pair_enc = Y_enc[mask]

                # 核心改进：不用 np.where，用布尔索引直接赋值生成 +1/-1
                Y_binary = np.ones(len(Y_pair_enc))
                Y_binary[Y_pair_enc == j] = -1

                if verbose:
                    print(f"Training OvO: Class {self.y_encoder.inv_map_[i]} vs {self.y_encoder.inv_map_[j]}")
                
                clf = SVMClassifier(X_pair, Y_binary, **self.svm_params)
                clf.fit()
                self.classifiers.append((clf, i, j))
                
        return self

    def predict(self, X):
        # 1. 特征编码 (使用训练时的规则)
        X_enc = svm_encode_X(X, self.x_encodings)
        n_samples = X_enc.shape[0]
        
        # 2. 初始化投票板
        votes = np.zeros((n_samples, self.n_classes_))

        # 3. 遍历所有分类器进行投票
        for clf, i, j in self.classifiers:
            dec_values = clf.decision(X_enc)

            if self.voting == 'hard':
                # 硬投票：只看符号，得一票加 1
                mask_i_win = dec_values >= 0
                votes[mask_i_win, i] += 1
                votes[~mask_i_win, j] += 1
            else:
                # 软投票：用决策值的绝对值作为置信度权重
                abs_dec = np.abs(dec_values)
                mask_i_win = dec_values >= 0
                votes[mask_i_win, i] += abs_dec[mask_i_win]
                votes[~mask_i_win, j] += abs_dec[~mask_i_win]

        # 4. 找出得票/权重最高的自然数索引
        Y_pred_enc = np.argmax(votes, axis=1)
        
        # 5. 映射回原始枚举标签
        return self.y_encoder.inverse_transform(Y_pred_enc)

    def plot_decision_boundary(self, X_raw, Y_raw, ax=None, title="Multi-Class SVM"):
        """
        绘制多分类决策边界。
        
        """
        X_raw = np.asarray(X_raw, dtype=object)
        if X_raw.shape[1] < 2:
            raise ValueError("绘图至少需要2个特征")
        if X_raw.shape[1] > 2:
            print("警告: 数据维度 > 2，正在绘制前两个特征的 2D 切片 (其余特征固定为均值)。")

        # 尝试将前两列转为 float，如果不成功说明含有字符串枚举，无法画等高线
        try:
            X_plot = X_raw[:, :2].astype(float)
        except ValueError:
            raise TypeError("绘图仅支持前两列为数值型特征！如果含有枚举特征，请将其放在第3列及之后。")

        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 6))

        Y_enc = self.y_encoder.transform(Y_raw)
        classes = self.y_encoder.classes_

        # 1. 生成网格
        x_min, x_max = X_plot[:, 0].min() - 1, X_plot[:, 0].max() + 1
        y_min, y_max = X_plot[:, 1].min() - 1, X_plot[:, 1].max() + 1
        xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.05),
                             np.arange(y_min, y_max, 0.05))
        
        # 2. 构造预测用的网格矩阵
        grid_2d = np.c_[xx.ravel(), yy.ravel()]
        if X_raw.shape[1] > 2:
            # 如果有更多特征，用它们的均值填充
            other_means = np.mean(X_raw[:, 2:].astype(float), axis=0)
            other_dims = np.tile(other_means, (grid_2d.shape[0], 1))
            grid_full = np.hstack([grid_2d, other_dims])
        else:
            grid_full = grid_2d

        # 3. 预测网格点 (predict内部会自动进行X的编码)
        Z = self.predict(grid_full)
        Z_enc = self.y_encoder.transform(Z).reshape(xx.shape)

        # 4. 画背景等高线
        cmap = plt.cm.get_cmap('Set1', len(classes))
        ax.contourf(xx, yy, Z_enc, alpha=0.4, levels=len(classes), cmap=cmap)

        # 5. 画原始样本散点
        for i, cls in enumerate(classes):
            mask = Y_enc == i
            ax.scatter(X_plot[mask, 0], X_plot[mask, 1], label=f'Class {cls}', 
                       edgecolors='k', s=30, zorder=3)

        # 6. 画支持向量 (空心黄圈)
        if len(self.raw_support_vectors_) > 0:
            sv_plot = self.raw_support_vectors_[:, :2].astype(float)
            ax.scatter(sv_plot[:, 0], sv_plot[:, 1], s=150, facecolors='none', 
                       edgecolors='y', linewidths=2.5, label='Support Vectors', zorder=4)

        ax.set_xlabel("Feature 0")
        ax.set_ylabel("Feature 1")
        ax.set_title(f"{title} (Voting: {self.voting})")
        ax.legend()
        return ax
    def save(self, filepath: str):
        model_data = {
            "voting": self.voting,
            "svm_params": self.svm_params,
            "n_classes": self.n_classes_,
            "x_encodings": {k: v.tolist() for k, v in self.x_encodings.items()},
            "y_classes": self.y_encoder.classes_.tolist(),
            "classifiers": []
        }
        
        for clf, i, j in self.classifiers:
            sv_idx = clf.alpha > 1e-7
            model_data["classifiers"].append({
                "c_pos_enc": i, "c_neg_enc": j,
                "hyperparams": {k: float(v) if isinstance(v, (np.floating, float)) else v for k, v in clf.svm_params.items()},
                "trained_params": {
                    "b": float(clf.b),
                    "alphas": clf.alpha[sv_idx].tolist(),
                    "Y_sv": clf.Y[sv_idx].tolist(),
                    "X_sv": clf.X[sv_idx].tolist()
                }
            })
            
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(model_data, f, indent=4)

    @classmethod
    def load(cls, filepath: str) -> 'MultiClassSVM':
        with open(filepath, 'r', encoding='utf-8') as f:
            model_data = json.load(f)
            
        instance = cls(voting=model_data["voting"], **model_data["svm_params"])
        instance.n_classes_ = model_data["n_classes"]
        instance.x_encodings = {int(k): np.array(v) for k, v in model_data["x_encodings"].items()}
        
        # 恢复标签编码器
        instance.y_encoder = LabelEncoder()
        instance.y_encoder.classes_ = np.array(model_data["y_classes"])
        instance.y_encoder.map_ = {c: i for i, c in enumerate(instance.y_encoder.classes_)}
        instance.y_encoder.inv_map_ = {i: c for c, i in instance.y_encoder.map_.items()}
        
        instance.classifiers = []
        for clf_data in model_data["classifiers"]:
            hp = clf_data["hyperparams"]
            tp = clf_data["trained_params"]
            clf = SVMClassifier(np.array(tp["X_sv"]), np.array(tp["Y_sv"]), **hp)
            clf.b = tp["b"]
            clf.alpha = np.array(tp["alphas"])
            clf._precompute_gram_matrix_()
            instance.classifiers.append((clf, clf_data["c_pos_enc"], clf_data["c_neg_enc"]))
            
        return instance