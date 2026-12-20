"""Этапы 1–2. От одного нейрона к полносвязному слою."""

import numpy as np


def relu(z):
    """Применяет ReLU поэлементно к скаляру или массиву."""
    return np.maximum(0, z)


class Neuron:
    def __init__(self, weights, bias):
        self.weights = np.asarray(weights)
        self.bias = bias

    def forward(self, x):
        """Вход x формы (D,), выход — скаляр после ReLU."""
        # raise NotImplementedError("Этап 1: Neuron.forward")
        
        z = np.dot(self.weights, x) + self.bias
        return relu(z)

class Dense:
    def __init__(self, n_inputs, n_outputs, rng):
        """Создаёт weights (D, H) и bias (H,); rng — np.random.Generator."""
        # raise NotImplementedError("Этап 2: Dense.__init__")
        std = np.sqrt(2.0 / n_inputs)
        self.weights = rng.normal(0.0, std, size=(n_inputs, n_outputs)).astype(np.float32)
        self.bias = np.zeros(n_outputs, dtype=np.float32)
        self.d_weights = np.zeros_like(self.weights)
        self.d_bias = np.zeros_like(self.bias)
        self.x = None

    def forward(self, x):
        """Преобразует (B, D) в (B, H) и запоминает x для backward."""
        #raise NotImplementedError("Этап 2: Dense.forward")
        self.x = x
        return x @ self.weights + self.bias
    
    def backward(self, d_z):
        """По d_z (B, H) вычисляет self.d_weights, self.d_bias и возвращает d_x (B, D)."""
        #raise NotImplementedError("Этап 2: Dense.backward")
        self.d_weights = self.x.T @ d_z
        self.d_bias = d_z.sum(axis=0)
        return d_z @ self.weights.T

class ReLU:
    def forward(self, z):
        """Применяет relu и сохраняет информацию, нужную backward."""
        #raise NotImplementedError("Этап 2: ReLU.forward")
        self.mask = z > 0
        return relu(z)

    def backward(self, d_a):
        """Возвращает d_z той же формы, что и d_a. Производная в нуле равна 0."""
        #raise NotImplementedError("Этап 2: ReLU.backward")
        return d_a * self.mask