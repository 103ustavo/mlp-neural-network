# An MLP Neural Network from scratch

This project uses only Python and NumPy to implement the Multilayer Perceptron, built from scratch to understand how each component of a neural network works and talk to each other.

## Overview

- **Problem:** Solve the XOR logic gate
- **Frameworks/Libraries:** Only NumPy
- **Keywords:** Forward Propagation, Backpropagation, Gradient Descent, Activation Functions, Leaky ReLU, Sigmoid, Derivatives

## Pre-considerations

Willing to expand this project in the future, with layer abstractions etc. The neurons and layers were set on the following way:

- **Input neurons:** 2
- **Hidden neurons:** 4
- **Output neurons:** 1
- **1** input layer, **1** hidden layer and **1** output layer

With respect to the parameters (weights, biases, learning rate and epochs) they are defined by:

- **Weights:** Set randomly
- **Biases:** Set of zeros
- **Learning rate:** 0.4
- **Epochs:** 5000

## First steps

Given 1 batch of 4 examples of input:

$$x=\begin{bmatrix}
0 & 0 \\ 
0 & 1 \\
1 & 0 \\ 
1 & 1
\end{bmatrix}$$

Expected output:

$$y=\begin{bmatrix}
0 \\
1 \\
1 \\ 
0
\end{bmatrix}$$

Each neuron will compute: $$z=(x*w)+b$$

After setting the input data and expected output, the forward propagation begins.

## Forward Propagation

- **$w$** = weights;
- **$b$** = biases;
- **$z_1$** = pre-activation of hidden layer;
- **$z_2$** = pre-activation of output layer;
- **$w_1$** = weight of hidden layer;
- **$w_2$** = weight of output layer;
- **$b_1$** = bias of hidden layer;
- **$b_2$** = bias of output layer;
- **$a_1$** = activation of hidden layer;
- **$a_2$** = activation of output layer

$$z_1=
\begin{bmatrix}
0 & 0 \\
0 & 1 \\
1 & 0 \\
1 & 1
\end{bmatrix}_{x} *
\begin{bmatrix}w_{11} & w_{12} & w_{13} & w_{14}\\
w_{21} & w_{22} & w_{23} & w_{24}
\end{bmatrix}_{w_1} +
\begin{bmatrix} b_{11} & b_{12} & b_{13} & b_{14} \end{bmatrix}_{b_1}
$$

$$z_1=
\begin{bmatrix}
({0}*w_{11})+({0}*w_{21}) & ({0}*w_{12})+({0}*w_{22}) & ({0}*w_{13})+({0}*w_{23}) & ({0}*w_{14})+({0}*w_{24})\\ 
({0}*w_{11})+({1}*w_{21}) & ({0}*w_{12})+({1}*w_{22}) & ({0}*w_{13})+({1}*w_{23}) & ({0}*w_{14})+({1}*w_{24})\\
({1}*w_{11})+({0}*w_{21}) & ({1}*w_{12})+({0}*w_{22}) & ({1}*w_{13})+({0}*w_{23}) & ({1}*w_{14})+({0}*w_{24})\\ 
({1}*w_{11})+({1}*w_{21}) & ({1}*w_{12})+({1}*w_{22}) & ({1}*w_{13})+({1}*w_{23}) & ({1}*w_{14})+({1}*w_{24})\\
\end{bmatrix} + 
\begin{bmatrix}b_{11} & b_{12} & b_{13} & b_{14} \end{bmatrix}_{b_1}
$$

$$a_1=\text{Leaky ReLU}(z_1)$$
$$z_2=\begin{bmatrix}
a_{11} & a_{12} & a_{13} & a_{14}\\
a_{21} & a_{22} & a_{23} & a_{24}\\ 
a_{31} & a_{32} & a_{33} & a_{34}\\ 
a_{41} & a_{42} & a_{43} & a_{44}\\
\end{bmatrix}_{a_1} *
\begin{bmatrix}w_{11} \\ 
w_{21} \\
w_{31} \\ 
w_{41}
\end{bmatrix}_{w_2} +
\begin{bmatrix}b_{11}
\end{bmatrix}_{b_2}$$

$$z_2=
\begin{bmatrix}
((a_{11}*w_{11})+(a_{12}*w_{21})+(a_{13}*w_{31})+(a_{14}*w_{41})) \\ 
((a_{21}*w_{11})+(a_{22}*w_{21})+(a_{23}*w_{31})+(a_{24}*w_{41})) \\ 
((a_{31}*w_{11})+(a_{32}*w_{21})+(a_{33}*w_{31})+(a_{34}*w_{41})) \\ 
((a_{41}*w_{11})+(a_{42}*w_{21})+(a_{43}*w_{31})+(a_{44}*w_{41}))
\end{bmatrix}+
\begin{bmatrix}b_{11}
\end{bmatrix}_{b_2}$$
$$a_2=\text{Sigmoid}(z_2)$$

Once forward propagation is done, $a_2$ is the predicted output given by the neural network.

I know the denotation for activation function is called by $\sigma$, but I prefer to explicitly denote the activation function name itself.

## Loss function

The next step is get how much the network has missed from the expected output, with a loss function that computes this.

On this network, we will use the MSE (Mean Squared Error) given by the following formula:
$$\text{MSE}=\frac{1}{n}\sum_{i=1}^{n}{(\hat{y}_i-y_i)^2}$$
But on our problem with XOR we will use $\frac{1}{2}$ instead of $\frac{1}{n}$ to facilitate the derivative.

The loss function is not used neither in forward propagation nor backpropagation, but it's used for metrics purposes.

Its derivative is important for the backpropagation computation, once is with the derivative that is possible to know the rate of change, in other words, was the network going towards or getting away from the correct output.

Derivative of MSE: $(\hat{y}-y)$

## Backpropagation

What we want to know is how much each node, weight and bias has carried the fault for the final error on the prediction.

Using partial derivatives, it is possible to know how each node/weight/bias carried the error by isolating one variable at time and treating the rest as fixed constants.

- Derivative of loss function: $\partial{L}$
- Expected output: $y$
- Predicted output: $\hat{y}$ ($\hat{y}=a_2$)

$$\frac{\partial{L}}{\partial{a_2}}\rightarrow\frac{\partial{L}}{\begin{array}{}\partial{z_2} \\ 
\downarrow \\
\Large{\frac{\partial{L}}{\partial{w_2}}}\end{array}}\rightarrow\frac{\partial{L}}{\partial{a_1}}\rightarrow\frac{\partial{L}}{\partial{z_1}}\rightarrow\frac{\partial{L}}{\partial{w_1}}$$

"Note: computing the gradients of pre-activation with respect of the layer's input (this case, the output layer) we get the output layer's weights gradient, not being necessary for backpropagate to the hidden layer."

The calculations:

$$\frac{\partial{L}}{\partial{a_2}}=(\hat{y}-y)$$
$$\frac{\partial{L}}{\partial{z_2}}=\frac{\partial{L}}{\partial{a_2}}\bigodot\text{Derivative Sigmoid}(\hat{y})$$
$$\frac{\partial{L}}{\partial{w_2}}={a_1^T}@\frac{\partial{L}}{\partial{z_2}}$$
$$\frac{\partial{L}}{\partial{b_2}}=\sum_{rows}\frac{\partial{L}}{\partial{z_2}}$$
$$\frac{\partial{L}}{\partial{a_1}}=\frac{\partial{L}}{\partial{z_2}}@{w_2^T}$$
$$\frac{\partial{L}}{\partial{z_1}}=\frac{\partial{L}}{\partial{a_1}}\bigodot\text{Derivative Leaky ReLU}(z_1)$$
$$\frac{\partial{L}}{\partial{w_1}}=x^T@\frac{\partial{L}}{\partial{z_1}}$$
$$\frac{\partial{L}}{\partial{b_1}}=\sum_{rows}\frac{\partial{L}}{\partial{z_1}}$$

The shape of the matrices:

$$\frac{\partial{L}}{\partial{a_2}}\Rightarrow(4x1)$$
$$\frac{\partial{L}}{\partial{z_2}}\Rightarrow(4x1)\bigodot(4x1)$$
$$\frac{\partial{L}}{\partial{w_2}}\Rightarrow(4x4)@(4x1)$$
$$\frac{\partial{L}}{\partial{b_2}}\Rightarrow(1x1)$$
$$\frac{\partial{L}}{\partial{a_1}}\Rightarrow(4x1)@(1x4)$$
$$\frac{\partial{L}}{\partial{z_1}}\Rightarrow(4x4)\bigodot(4x4)$$
$$\frac{\partial{L}}{\partial{w_1}}\Rightarrow(2x4)@(4x4)$$
$$\frac{\partial{L}}{\partial{b_1}}\Rightarrow(1x4)$$

Once finished the backpropagation we've got the gradients, now we can apply the gradient descendent to tweak the parameters of the neural network.

## Gradient descent
The process of training the neural network happens in this section.

- $\eta$ = learning rate

$$w_{new}=w_{old}-\eta*\frac{\partial{L}}{\partial{w}}$$
$$b_{new}=b_{old}-\eta*\frac{\partial{L}}{\partial{b}}$$

Apply these formulas respectively to the weights and biases of the layers.

Hidden layer:

$$w_1=w_1-\eta*\frac{\partial{L}}{\partial{w_1}}$$
$$b_1=b_1-\eta*\frac{\partial{L}}{\partial{b_1}}$$

Output layer:

$$w_2=w_2-\eta*\frac{\partial{L}}{\partial{w_2}}$$
$$b_2=b_2-\eta*\frac{\partial{L}}{\partial{b_2}}$$

## Conclusion

Setting the initial parameters and data in the neural network, we forward propagate giving an prediction, on basis of that prediction we apply the loss function to know how much the network missed from the expected output, with this loss cost we backpropagate across the layers the lost function result to know how much each weight and bias contributed to the final loss cost, once with the gradients in hands we tweak the old parameters to new ones, concluding the network's train.

This process happens based on epochs, meaning it can iterate hundreds, thousands, millions of times...

The process of neural network training is not easy, with factors like number of epochs, learning rate for example if you set a higher number the network gives large steps, being not able to get close to the minimum error, or if you set a small number the network will in fact get very close to the minimum error valley, but this come with a trade-off being too slow to get in there, costing time, processing and a higher number of epochs, not being worthy.

## Final considerations

As I said before this repository is for study purposes, I know I've maybe comitted some mistakes, mismatched terms/concepts, strange or bad english, I don't want to look like a smart-aleck, I started searching more about machine learning, deep learning, AI etc in mid-early November of this year, before that I didn't pay too much attention on this area but now things changed.

I'm willing to know more about this field, at the same time I improve my english whether be writing either listening, I've changed my interests of backend, PHP development... To AI and similarities, I still like PHP and backend but AI, deep learning, machine learning... Called my attention with much more strength.

I've used Gemini to review some words, concepts, calculations just to make sure that I'm on the right way explaining this neural network, I didn't copied and pasted anything, I asked for his help, read his answer, and then I try to figure out and write/explain with my own words, I've may be doing this wrong, yes, but if someone with time, patience and much more experience and knowledge tells me what I'm doing wrong, giving advices, critics, I'll accept them.

I appreciate it if you read until here, thanks for your time :)
