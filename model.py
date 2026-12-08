import numpy as np

# 2 input nodes, 4 hidden nodes and 1 output node
# 1 input layer, 1 hidden layer and 1 output layer
# parameters (weights and biases) only for hidden and output layer
# x = input data
# y = expected output
# w1 = weight of the hidden layer 
# b1 = bias of the hidden layer
# w2 = weight of the output layer 
# b2 = bias of the output layer
# z1 = weighted sum of product of weights and input, with bias being added at the end
# a1 = activation of z1
# z2 = same as z1, but for the output layer
# a2 = same as a1, but for the output layer
# the only trainable parameters in the network are in the hidden and output layers.
# IMPORTANT! on the product of matrices (be with @ or np.dot) the factors order MATTER, multiply the matrix from left to the matrix of the right, that is, the columns of the first matrix by the rows of the second matrix 

def leaky_relu_derivative(x,alpha=0.01):
    return np.where(x>0,1,alpha)
def leaky_relu(x,alpha=0.01):
    # Leaky ReLU only to get complex patterns without losing its gradient
    return np.where(x>0,x,x*alpha)
def sigmoid(x):
    # combine with ReLU, use sigmoid in the output layer to get a probability (for binary classification)
    return 1 / (1 + np.exp(-x))
def sigmoid_derivative(x):
    return x * (1 - x)

class Model:
    def __init__(self,input_neurons:int,hidden_neurons:int,output_neurons:int,input_data:np.ndarray,correct_output:np.ndarray):
        self.input_neurons=input_neurons
        self.hidden_neurons=hidden_neurons
        self.output_neurons=output_neurons
        self.input_data=input_data
        self.correct_output=correct_output
        self.epochs=0
        self.learning_rate=0.0
        self.w1:np.ndarray=None
        self.b1:np.ndarray=None
        self.w2:np.ndarray=None
        self.b2:np.ndarray=None
        self.a1:np.ndarray=None
        self.z1:np.ndarray=None
        self.a2:np.ndarray=None
        self.z2:np.ndarray=None
        self.d_w1:np.ndarray=None
        self.d_b1:np.ndarray=None
        self.d_w2:np.ndarray=None
        self.d_b2:np.ndarray=None
        self.d_z2:np.ndarray=None
        self.d_z1:np.ndarray=None
        self.d_a2:np.ndarray=None
    def __str__(self):
        return (
            f"input neurons: {self.input_neurons}\n"
            f"hidden neurons: {self.hidden_neurons}\n"
            f"output neurons: {self.output_neurons}\n"
            f"input data shape: {self.input_data.shape}\n"
            f"expected output shape: {self.correct_output.shape}"
            )
    def set_random_weights(self):
        self.w1=np.random.uniform(size=(self.input_neurons,self.hidden_neurons))
        self.w2=np.random.uniform(size=(self.hidden_neurons,self.output_neurons))
    def set_random_bias(self):
        self.b1=np.zeros((1,self.hidden_neurons))
        self.b2=np.zeros((1,self.output_neurons))
    def loss_function(self,x):
        # for metric purposes, only its derivative is necessary for backpropagation
        return 1/2*(self.a2-x)**2
    def print_parameters(self) -> None:
        print(f"learning rate: {self.learning_rate}")
        print(f"epochs: {self.epochs}")
        print(f"total weights: {np.size(self.w1)+np.size(self.w2)} = w1({np.size(self.w1)}) + w2({np.size(self.w2)})")
        print(f"total biases: {np.size(self.b1)+np.size(self.b2)} = b1({np.size(self.b1)}) + b2({np.size(self.b2)})")
    def print_matrices_order(self) -> None:
        print("\nFORWARD PROPAGATION")
        print(f"input layer: {self.input_data.shape} -> hidden layer: {self.w1.shape} + bias: {self.b1.shape} -> output layer: {self.w2.shape} + bias: {self.b2.shape}")
        print("\nBACKPROPAGATION")
        print(f"prediction error gradient: {self.d_a2.shape} -> output layer nodes gradient: {self.d_z2.shape} -> output layer weight gradient: {self.d_w2.shape} + output layer bias gradient: {self.d_b2.shape} -> hidden layer nodes gradient: {self.d_z1.shape} -> hidden layer weight gradient: {self.d_w1.shape} + hidden layer bias gradient: {self.d_b1.shape}\n")
    def forward(self):
        self.z1=(self.input_data@self.w1)+self.b1
        self.a1=leaky_relu(self.z1)
        self.z2=(self.a1@self.w2)+self.b2
        self.a2=sigmoid(self.z2)
    def backward(self):
        self.d_a2=self.a2-self.correct_output # compute prediction gradient
        self.d_z2=self.d_a2*sigmoid_derivative(self.a2) # compute output layer pre-activation gradient using Hadamard product
        self.d_w2=self.a1.T@self.d_z2 # compute output layer weight gradient

        self.d_a1=self.d_z2@self.w2.T # backpropagate error to hidden layer
        self.d_z1=self.d_a1*leaky_relu_derivative(self.z1) # compute hidden layer pre-activation gradient, using Hadamard product
        self.d_w1=self.input_data.T@self.d_z1 # compute hidden layer weight gradient

        self.d_b2=np.sum(self.d_z2,axis=0,keepdims=True) # sum output layer gradient vertically to compute bias gradient
        self.d_b1=np.sum(self.d_z1,axis=0,keepdims=True) # sum hidden layer gradient vertically to compute bias gradient
    def update_parameters(self):
        self.w1-=self.learning_rate*self.d_w1
        self.b1-=self.learning_rate*self.d_b1
        self.w2-=self.learning_rate*self.d_w2
        self.b2-=self.learning_rate*self.d_b2
        # given (predicted output - expected output) updates are applied by subtracting gradients

x = np.array([[0,0],[1,0],[0,1],[1,1]])
y = np.array([[0],[1],[1],[0]])

input_neurons=2
hidden_neurons=4
output_neurons=1
epochs=5000
learning_rate=0.4

test = Model(input_neurons,hidden_neurons,output_neurons,x,y)
print(test)
test.set_random_weights()
test.set_random_bias()
test.learning_rate=learning_rate
test.epochs=epochs

for epoch in range(test.epochs):
    test.forward()
    test.backward()
    test.update_parameters()
print(test.a2)

test.print_parameters()
test.print_matrices_order()