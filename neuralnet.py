#lets build a super simple neural network from scratch without help.


#let's go through a couple of definitions. A neural network is just a simplified algorithms that tweak/optimized parameters so that it could run fast.

import numpy as np


def ReLU(x):
    return np.maximum(0,x)

class Forward1():
    def __init__(self, X, W1, W2, b):
        self.X = X
        self.W = W
        self.b = b
    def compute_forward(self):
        return ReLU(self.X @ self.W + self.b)

neural1 = Forward1(np.random.rand(3, 2) , np.random.rand(2,2), np.random.rand(2,))


x1 = np.random.rand(3,3)
w1 = np.random.rand(3,1)
b1 = np.random.rand(1,)
z1 = x1 @ w1 + b1
a1 = ReLU(z1)

w2 = np.random.rand(1,3)
b2 = np.random.rand(3,)
z2 = a1 @ w2 + b2
a2 = ReLU(z2)

print(neural1.compute_forward())
