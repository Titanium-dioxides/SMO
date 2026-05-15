import numpy as np
from SVM import SVM

class MultiClassSVM:
    def __init__(self, **svm_params):
        """
        svm_params: 传递给底层 SVM 的参数 (如 C, kernel, gamma 等)
        """
        self.svm_params = svm_params
        self.classifiers = []  # 存储所有的二分类器及其对应的类别对
        self.classes_ = None   # 存储所有的类别标签
        
    def fit(self, X, Y,):
        self.classes_ = np.unique(Y)
        n_classes = len(self.classes_)
        
        if n_classes < 2:
            raise ValueError("需要至少2个类别才能进行分类")
        if n_classes == 2:
            # 如果只有2个类，直接退化用基础SVM
            y_binary = np.where(Y == self.classes_[0], 1, -1)
            clf = SVM(X, y_binary, **self.svm_params)
            clf.fit()
            self.classifiers.append((clf, self.classes_[0], self.classes_[1]))
        else:
            # OvO: 遍历所有类别对
            for i, c_pos in enumerate(self.classes_):
                for c_neg in self.classes_[i+1:]:
                    # 提取属于当前两个类的样本
                    idx = np.where((Y == c_pos) | (Y == c_neg))[0]
                    X_pair = X[idx]
                    Y_pair = Y[idx]
                    
                    # 转换为基础SVM需要的 +1 和 -1 标签
                    Y_binary = np.where(Y_pair == c_pos, 1, -1)
                    
                    # 训练二分类器
                  
                    print(f"Training OvO classifier: Class {c_pos} vs Class {c_neg}")
                    clf = SVM(X_pair, Y_binary, **self.svm_params)
                    clf.fit() 
                    # 保存分类器及其对应的正负类映射
                    self.classifiers.append((clf, c_pos, c_neg))
                    
    def predict(self, X_test):
        if not self.classifiers:
            raise RuntimeError("模型尚未训练，请先调用 fit 方法")
            
        n_samples = X_test.shape[0]
        n_classes = len(self.classes_)
        
        # 初始化投票板
        votes = np.zeros((n_samples, n_classes))
        
        for clf, c_pos, c_neg in self.classifiers:
            # 获取连续决策值，用于平票时的置信度判断
            dec_values = clf.decision_function(X_test)
            
            # 找到正负类在 classes_ 中的索引
            idx_pos = np.where(self.classes_ == c_pos)[0][0]
            idx_neg = np.where(self.classes_ == c_neg)[0][0]
            
            # 基础SVM认为 dec_values >= 0 为正类(+1)
            # 投票：正类得票加上的决策值权重，负类反之 (这里简单使用+1票硬投票)
            # 为了更鲁棒，我们采用硬投票
            pred_pos = dec_values >= 0
            
            votes[pred_pos, idx_pos] += 1      # 投给正类一票
            votes[~pred_pos, idx_neg] += 1     # 投给负类一票
            
            # 进阶：为了处理平票问题，可以用决策值作为权重（软投票）
            # votes[pred_pos, idx_pos] += np.abs(dec_values[pred_pos])
            # votes[~pred_pos, idx_neg] += np.abs(dec_values[~pred_pos])
            
        # 取得票最多的类别索引
        max_vote_idx = np.argmax(votes, axis=1)
        
        # 映射回原始的类别标签
        return self.classes_[max_vote_idx]
