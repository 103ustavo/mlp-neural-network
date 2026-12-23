import numpy as np
from .activation_functions import ActivationFunctions
from .loss_functions import LossFunctions
from .utils import Utils

class Layer:
    "Neural network layer abstraction with its own properties, weights, biases, activation function etc."

    count = 0

    def __init__(
        self,
        shape,
        activation_function=ActivationFunctions.leaky_relu,
        weight=None,
        bias=None,
    ):
        Layer.count += 1
        self.instance_number = Layer.count
        self.weight = Utils.randomize_weight(shape[0], shape[1]) if weight is None else weight
        self.bias = Utils.set_bias(shape[1]) if bias is None else bias
        self.input_neurons = shape[0]
        self.neurons = shape[1]
        self.activation_function = activation_function
        self.d_activation_function = lambda x: self.activation_function(x, derivative=True)
        self.shape = shape
        self.uses_activation_for_backpropagate = False
        self.input = None
        self.output = None
        self.d_weight = None
        self.d_bias = None
        self.pre_activation = None
        self.d_pre_activation = None
        self.loss_cost = None
        self.backpropagate = None

    def __str__(self):
        return (
            f"Layer {self.instance_number}\n"
            f"Input neurons: {self.input_neurons}\n"
            f"Neurons: {self.neurons}\n"
            f"Weights: {self.weight}\n"
            f"Biases: {self.bias}\n"
            f"Activation function: {self.activation_function}\n"
            f"Derivative of Activation function: {self.d_activation_function}\n"
        )

    def forward(self, input):
        self.input = input
        self.pre_activation = (self.input @ self.weight) + self.bias
        self.output = self.activation_function(self.pre_activation)

    def backward(self, gradient):
        # derivative of sigmoid (activation matrix)
        # derivative of leaky relu (pre activation matrix)
        if self.uses_activation_for_backpropagate:
            self.d_pre_activation = gradient * self.d_activation_function(self.output)
        else:
            self.d_pre_activation = gradient * self.d_activation_function(
                self.pre_activation
            )
        self.d_weight = self.input.T @ self.d_pre_activation
        self.d_bias = np.sum(self.d_pre_activation, axis=0, keepdims=True)
        self.backpropagate = self.d_pre_activation @ self.weight.T

    def update_parameters(self, learning_rate):
        self.weight -= learning_rate * self.d_weight
        self.bias -= learning_rate * self.d_bias

class Model:
    "Model abstraction with its own number of layers, setting layers, perfoming training and inferencing"

    def __init__(
        self,
        input,
        expected_output=None,
        number_of_layers=None,
        activation_function=None,
        output_activation_function=None,
    ):
        self.layers = []
        self.learning_rate = 0.0
        self.epochs = 0
        self.activation_function = ActivationFunctions.leaky_relu if activation_function is None else activation_function
        self.d_activation_function = lambda x: self.activation_function(x, derivative=True)
        self.output_activation_function = ActivationFunctions.sigmoid if output_activation_function is None else output_activation_function
        self.output_d_activation_function = lambda x: self.output_activation_function(x, derivative=True)
        self.input = input
        self.number_of_layers = number_of_layers
        self.expected_output = expected_output
        self.predicted_output = None
        self.has_been_trained = False
        self.imported_parameters = False
        self.loss_cost = None
        self.d_loss_cost = None

    def set_layer(self, shape, activation_function, weight=None, bias=None):
        "Append an layer to a list of layers of the model"
        self.layers.append(Layer(shape, activation_function, weight, bias))

    def set_multiple_layers(
        self, list_of_layers, activation_function, output_activation_function
    ):
        "Append n-layer with n-neurons to a list of layers of the model"
        if not (callable(activation_function)):
            raise ValueError("A activation function must be defined for all the layers")
        for i in list(Utils.get_list_as_layer_numbers(list_of_layers)):
            self.set_layer(i, activation_function)
        if callable(output_activation_function):
            self.layers[-1].activation_function = output_activation_function
            self.layers[-1].uses_activation_for_backpropagate = True

    def forward(self):
        "Iterate through the list of layers, performing forward propagation"
        gradient_buffer = self.input
        for i in range(len(self.layers)):
            self.layers[i].forward(gradient_buffer)
            gradient_buffer = self.layers[i].output
        self.predicted_output = gradient_buffer

    def backward(self):
        "Iterate through the list of layers, with each layer doing its own backpropagation"
        self.d_loss_cost = LossFunctions.derivative_MSE(
            self.predicted_output, self.expected_output
        )
        gradient_buffer = self.d_loss_cost
        for i in reversed(range(len(self.layers))):
            self.layers[i].backward(gradient_buffer)
            gradient_buffer = self.layers[i].backpropagate

    def update_parameters(self):
        "Iterate across the list of layers updating each layer's parameters"
        for i in range(len(self.layers)):
            self.layers[i].update_parameters(self.learning_rate)

    def train(self, learning_rate, epochs):
        "Train the network with random parameters"
        print("\nTraining network...\n")
        self.has_been_trained = False
        self.layers = []
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.set_multiple_layers(
            self.number_of_layers,
            self.activation_function,
            self.output_activation_function,
        )
        for _ in range(self.epochs):
            self.forward()
            self.backward()
            self.update_parameters()
        self.has_been_trained = True

    def save_parameters(self,filename:str='default_model_params.npz'):
            "Save parameters as .npz"
            if not self.has_been_trained:
                raise Warning('Not possible save parameters while the model hasn\'t trained')
            params = {}
            for i in range(len(self.layers)):
                params[f"layer_{i}"] = {}
                params[f"layer_{i}"][f"w_{i}"] = self.layers[i].weight
                params[f"layer_{i}"][f"b_{i}"] = self.layers[i].bias
                params[f"layer_{i}"][f"shape"] = self.layers[i].shape
                params[f"layer_{i}"][f"activation_function"] = str(
                    self.layers[i].activation_function.__name__
                )
            np.savez(filename, **params)

    def load_parameters(self, path_to_parameters: str):
        "Load parameters, shapes and activation functions from layers given a .npz file"
        self.imported_parameters = False
        self.layers = []
        loaded_parameters = dict(np.load(path_to_parameters, allow_pickle=True).items())
        for i in range(len(loaded_parameters)):
            self.set_layer(
                loaded_parameters[f"layer_{i}"].item()["shape"],
                Utils.search_activation_function(
                    loaded_parameters[f"layer_{i}"].item()["activation_function"]
                ),
                loaded_parameters[f"layer_{i}"].item()[f"w_{i}"],
                loaded_parameters[f"layer_{i}"].item()[f"b_{i}"],
            )
        self.imported_parameters = True

    def predict(self, path_to_parameters):
        "Perform inference given the parameters"
        self.load_parameters(path_to_parameters)
        self.forward()

    def get_layers_flow(self):
        "Return the shapes and activation functions of all connected layers"
        shapes = []
        ac_functions = []
        for i in self.layers:
            shapes.append(i.shape)
            ac_functions.append(i.activation_function.__name__)
        return f"{shapes}\n{ac_functions}"