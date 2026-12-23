import numpy as np
import sys

if len(sys.argv)<=1:
    print(f"[Usage]: python generate_dataset.py [input shape (m x n)] [output shape (m x n)]")
    sys.exit(1)

input_neurons=int(sys.argv[1])
output_neurons=int(sys.argv[2])

rng=np.random.default_rng()

std_deviation=np.sqrt(2/input_neurons)
result=rng.normal(loc=0,scale=std_deviation,size=(input_neurons,output_neurons))
np.save('default_weights',result)