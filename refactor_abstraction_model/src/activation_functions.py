import numpy as np

class ActivationFunctions:
    @staticmethod
    def sigmoid(activation_matrix,derivative=False):
        if derivative:
            return activation_matrix * (1 - activation_matrix)
        return 1 / (1 + np.exp(-activation_matrix))
    @staticmethod
    def relu(pre_activation_matrix,derivative=False):
        if derivative:
            return np.where(pre_activation_matrix>0,1,0)
        return np.where(pre_activation_matrix>0,pre_activation_matrix,0)
    @staticmethod
    def leaky_relu(pre_activation_matrix,alpha=0.01,derivative=False):
        if derivative:
            return np.where(pre_activation_matrix>0,1,alpha)
        return np.where(pre_activation_matrix>0,pre_activation_matrix,pre_activation_matrix*alpha)