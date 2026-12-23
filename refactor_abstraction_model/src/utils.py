# import numpy as np
from numpy import random,zeros,savez,ndarray
from .activation_functions import ActivationFunctions

class Utils:
    @staticmethod
    def randomize_weight(input_neurons,neurons):
        """Randomize weights given the shape of the layer
        
        (m x n) => (input neurons x layer neurons), because the input neurons will dictate the weights of each neuron of the layer
        
        3 input neurons = 3 weights for each neuron"""
        if (neurons is None or neurons<=0) and (input_neurons is None or input_neurons<=0):
            raise TypeError("Given neurons cannot be None, negatives or equal to 0")
        return random.uniform(size=(input_neurons,neurons))
    @staticmethod
    def set_bias(neurons):
        "Set biases to zero, with each bias having its own neuron"
        if neurons is None or neurons<=0:
            raise TypeError("Given neurons cannot be None, negatives or equal to 0")
        return zeros((1,neurons))
    @staticmethod
    def get_list_as_layer_numbers(list:list):
        "Return the shapes of the layers"
        if list is None:
            raise TypeError("Given list is none")
        return zip(list[:-1],list[1:])
    @staticmethod
    def search_activation_function(name:str,class_of_activation_function=ActivationFunctions):
        # this is a basic function, it still lacks of searching query not giving the right results, improve to REGEX next time
        "Return the function, given the function's name"
        name=name.strip().lower()
        for i in dir(class_of_activation_function):
            if callable(getattr(class_of_activation_function,i)) and not i.startswith("__"):
                if name in i:
                    return getattr(class_of_activation_function,i)
        raise ValueError(f'Activation function {name} not found in the class {class_of_activation_function.__name__}')
    @staticmethod
    def make_dataset(input:ndarray,output:ndarray,dataset_filename:str):
        "Save a .npz file containing input and expected output"
        if input is None or output is None or dataset_filename is None:
            raise TypeError("Arguments shouldn't be None")
        savez(dataset_filename,input_data=input,expected_output=output)