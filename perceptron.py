import numpy as np


class Perceptron:
    def __init__(self, lr = 0.1, epochs = 20):
        self.lr = lr
        self.epochs = epochs

    def fit(self, X, y):
        n_features = X.shape[1]
        self.w = np.zeros(n_features)
        self.b = 0
        for _ in range(self.epochs):
            for xi, yi in zip(X,y):
                y_hat = 1 if xi @ self.w + self.b >= 0 else 0
                error = yi - y_hat
                self.w += self.lr*error*xi
                self.b += self.lr*error

    def predict(self, X):
        return np.where(X @ self.w + self.b >= 0, 1, 0)


X = np.array([[0,0],[0,1],[1,0],[1,1]])
y_and = np.array([0,0,0,1])
y_xor = np.array([0,1,1,0])

p = Perceptron(0.1,20)

# AND
p.fit(X,y_and)
print(p.predict(X))

# XOR
p.fit(X,y_xor)
print(p.predict(X))