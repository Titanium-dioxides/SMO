import itertools
import numpy as np
class GridSearchCV:
    def __init__(self, estimator_class, param_grid, cv=5, **estimator_base_params):
        """
        estimator_class: 模型类 
        param_grid: 字典，键为超参数名，值为待搜索的参数列表 {'C': [1, 10], 'gamma': [0.1, 1]}
        cv: 交叉验证折数
        estimator_base_params: 模型固定的基础参数 (如 kernel='rbf', is_soft=True)
        """
        self.estimator_class = estimator_class
        self.param_grid = param_grid
        self.cv = cv
        self.base_params = estimator_base_params

        self.record = []
        
               # 搜索结果属性
        self.best_params_ = None
        self.best_score_ = -1.0
        self.best_estimator_ = None  # 用最佳参数在全量数据上训练好的模型实例

    def fit(self, X, Y):
        # 1. 生成所有参数组合
        keys = self.param_grid.keys()
        values = self.param_grid.values()
        combinations = [dict(zip(keys, v)) for v in itertools.product(*values)]
        
        # 2. 划分 K 折数据
        n_samples = X.shape[0]
        indices = np.arange(n_samples)
        np.random.shuffle(indices)
        fold_sizes = np.full(self.cv, n_samples // self.cv, dtype=int)
        fold_sizes[:n_samples % self.cv] += 1
        current = 0
        folds = []
        for fold_size in fold_sizes:
            folds.append(indices[current:current + fold_size])
            current += fold_size


        print(f"训练 {len(combinations)*self.cv} 个模型组合")

        # 3. 遍历搜索
        for i, params in enumerate(combinations):
            acc_list = []
            
            for j in range(self.cv):
                val_idx = folds[j]
                train_idx = np.concatenate([folds[k] for k in range(self.cv) if k != j])
                
                X_train, Y_train = X[train_idx], Y[train_idx]
                X_val, Y_val = X[val_idx], Y[val_idx]
                
                # 合并基础参数和当前搜索的参数
                current_params = {**self.base_params, **params}
                
                try:
                    # 实例化并训练模型 (关闭内部打印)
                    model = self.estimator_class(X_train, Y_train, **current_params)
                    model.fit()
                    preds = model.predict(X_val)
                    acc = np.mean(preds == Y_val)
                    acc_list.append(acc)

                    self.record.append((params, acc))
                except Exception as e:
                    # 如果参数导致数值溢出报错，准确率记为0
                    print(f"Error with params {params}: {e}")
                    acc_list.append(0.0)
            
            mean_acc = np.mean(acc_list)
            

            print(f"[{i+1}/{len(combinations)}] Params: {params} => Mean Accuracy: {mean_acc:.4f}")
            
            # 更新最佳参数
            if mean_acc > self.best_score_:
                self.best_score_ = mean_acc
                self.best_params_ = params
        
        # 4. 使用最佳参数在全量数据上重新训练最终模型
        print("\n" + "="*40)
        print(f"Grid Search Finished!")
        print(f"Best Params: {self.best_params_}")
        print(f"Best CV Score: {self.best_score_:.4f}")
        print("Retraining on full dataset with best params...")
        print("="*40)
            
        best_params_full = {**self.base_params, **self.best_params_}
        self.best_estimator_ = self.estimator_class(X, Y, **best_params_full)
        self.best_estimator_.fit()
        
        return self

    def predict(self, X_test):
        """直接调用最佳模型的 predict 方法"""
        if self.best_estimator_ is None:
            raise RuntimeError("You must call fit() before predict()!")
        return self.best_estimator_.predict(X_test)
    def save_record(self, filename="grid_search_record.csv"):
        """保存搜索记录到 CSV 文件"""
        pl.DataFrame(self.record).write_csv(filename)
        print(f"Search record saved to {filename}")
if __name__ == "__main__":
    from SVM import SVM
    import polars as pl

    # 加载wine数据集
    df = pl.read_csv("wine_qulity/winequality-red.csv", separator=";")
    #前100条数据
    df = df.head(100)

    X = df[:, :-1].to_numpy()
    Y = df[:, -1].to_numpy()
    
    # 划分数据集,Y中大于6为1，小于等于6为-1
    Y = np.where(Y > 6, 1, -1)
    
    # 划分数据集
    from utils.train_test_split import train_test_split
    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)
    
    # 实例化 GridSearchCV
    grid_search = GridSearchCV(SVM, param_grid={'C': [1, 5, 10], 'gamma': [0.1, 1]}, cv=5)
    
    # 训练模型
    grid_search.fit(X_train, Y_train)
    
    # 评估模型
    Y_pred = grid_search.predict(X_test)
    acc = np.mean(Y_test == Y_pred)
    grid_search.save_record("target/grid_search_record.csv")

    print(f"Test Accuracy: {acc:.4f}")