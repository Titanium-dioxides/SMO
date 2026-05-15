# n折交叉验证
import numpy as np
def n_fold(X, y, cv=5):
    n_samples = X.shape[0]
    indices = np.arange(n_samples)
    np.random.shuffle(indices)
    fold_sizes = np.full(cv, n_samples // cv, dtype=int)
    # 例如[6,6,5,5,5]
    fold_sizes[:n_samples % cv] += 1
    current = 0
    folds = []
    for fold_size in fold_sizes:
        folds.append(indices[current:current + fold_size])
        current += fold_size
    return folds
