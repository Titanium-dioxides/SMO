import numpy as np
def train_test_split(X, Y, test_size=0.2, random_state=42):
    n_samples = X.shape[0]
    indices = np.arange(n_samples)
    np.random.shuffle(indices)
    split_idx = int(n_samples * (1 - test_size))
    return X[indices[:split_idx]], X[indices[split_idx:]], Y[indices[:split_idx]], Y[indices[split_idx:]]