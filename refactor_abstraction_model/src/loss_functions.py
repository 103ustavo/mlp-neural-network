import numpy as np

class LossFunctions:
    @staticmethod
    def MSE(predicted_output,expected_output,samples=2):
        return (1/samples)*(predicted_output-expected_output)**2
    @staticmethod
    def derivative_MSE(predicted_output,expected_output):
        return (predicted_output-expected_output)
    @staticmethod
    def binary_cross_entropy(predicted_output,expected_output):
        return (expected_output*np.log(predicted_output)+(1-expected_output)*np.log(1-predicted_output))
    @staticmethod
    def derivative_binary_cross_entropy(predicted_output,expected_output):
        return (predicted_output-expected_output)/predicted_output*(1-predicted_output)