#讲枚举数据编码为数值
import numpy as np

def svm_encode_X(X, encodings=None):
    """
    自动识别 X 中的枚举(字符串)列并转为独热编码，数值列保持不变。
    专为 SVM 设计，避免引入虚假的序数距离关系。
    
    参数:
        X : 原始特征矩阵 (2D array-like)
        encodings : 
            - None: 在训练时使用，函数会计算并返回编码规则。
            - dict: 在测试时使用，传入训练时返回的规则，保证维度一致。
    
    返回:
        如果 encodings 为 None (训练阶段):
            返回 (X_encoded, encodings)
        如果 encodings 不为 None (测试阶段):
            返回 X_encoded
    """
    X = np.asarray(X, dtype=object)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
        
    is_train = encodings is None
    if is_train:
        encodings = {}
        
    new_cols = []
    
    for i in range(X.shape[1]):
        col = X[:, i]
        
        # 尝试将整列转为 float，如果成功则认为是数值列
        try:
            # 强制转换，如果全为数字则不会报错
            numeric_col = col.astype(float)
            new_cols.append(numeric_col.reshape(-1, 1))
        except ValueError:
            # 转换失败，说明包含字符串/枚举，需要进行独热编码
            if is_train:
                # 训练阶段：获取所有唯一值并排序，确保列顺序固定
                unique_vals = np.sort(np.unique(col))
                encodings[i] = unique_vals
            else:
                # 测试阶段：使用训练阶段传过来的唯一值规则
                unique_vals = encodings.get(i, np.array([]))
            
            # 构建独热编码矩阵
            one_hot_matrix = np.zeros((len(col), len(unique_vals)), dtype=float)
            for j, val in enumerate(unique_vals):
                one_hot_matrix[:, j] = (col == val).astype(float)
                
            # 如果测试集出现了训练集没见过的新类别，上面的行全为0，SVM也能自然处理
            new_cols.append(one_hot_matrix)
            
    # 横向拼接所有处理后的列
    X_encoded = np.hstack(new_cols)
    
    if is_train:
        return X_encoded, encodings
    else:
        return X_encoded
