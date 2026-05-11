import numpy as np

class SVM:
    def __init__(self,X,Y,is_soft=True,kernel='linear',C=1.0,xi=0.001,gamma=0.10,kernel_fun = lambda x,y: np.dot(x,y),degree=2) -> None:
        self.X = X
        self.Y = Y
        self.n,self.m = self.X.shape # n:样本数 m:特征数
        self.omega = np.zeros(self.m)
        self.b = 0
        self.is_soft = is_soft # 是否软间隔
        self.C = C if is_soft else np.inf # 软间隔参数
        self.xi = xi if is_soft else 0.0 # 松弛变量
        self.kernel = kernel # 核函数
        self.alpha = np.zeros(self.n)
        self.kernel_function = None
        if kernel == 'linear':
            self.kernel_function = lambda x,y: np.dot(x,y)
        elif kernel == 'rbf':
            self.kernel_function = lambda x,y: np.exp(-gamma*np.linalg.norm(x-y)**2)
        elif kernel == 'sigmoid':
            self.kernel_function = lambda x,y: np.tanh(gamma*np.dot(x,y)+xi)
        elif kernel == 'poly':
            self.kernel_function = lambda x,y: (gamma*np.dot(x,y)+xi)**degree
        else:
            self.kernel_function = kernel_fun
        


    def KKT(self,index):
        return (1-self.xi-self.Y[index]*np.dot(self.omega,self.X[index]))
    def SMO(self):
        kkt_list = [self.KKT(i) for i in range(self.n)]
        sorted_index = np.argsort(kkt_list)
        index_i = sorted_index[-1]
        index_j = sorted_index[-2]
        if self.Y[index_i]*self.Y[index_j] > 0:
            
        else:
            self.alpha[index_i] = self.KKT(index_i)
            self.alpha[index_j] = self.KKT(index_j)
    def fit(self):