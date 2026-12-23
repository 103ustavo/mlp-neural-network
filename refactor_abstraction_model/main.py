import argparse
import numpy as np
from sys import exit,argv
from src.abstraction_model import Model
from src.utils import Utils

version='v0.1.0'

def parse_args()->tuple[argparse.Namespace,argparse.ArgumentParser]:
    parser = argparse.ArgumentParser(prog='Abstraction Model MLP',description='An refactor of the fixed layers MLP, with this program being able to set n-layer with n-neurons, setting loss and activation functions',formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    subparser=parser.add_subparsers(required=False,dest='command')

    subparser_predict=subparser.add_parser('predict',help='Perform inference with parameters set',formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    subparser_predict.add_argument('-L','--load',help='Load the parameters of a .npz file',type=str,required=True,metavar='parameters .npz file')
    subparser_predict.add_argument('input',help='.npy file containing input data',type=str)
    
    subparser_train=subparser.add_parser('train',help='Train the model with learning rate, epochs and parameters set',formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    subparser_train.add_argument('dataset',help='.npz file containing input data and expected output')
    subparser_train.add_argument('-lr','--learning-rate',help='Set the learning rate of the model',type=float,default=0.4,metavar='float number')
    subparser_train.add_argument('-e','--epochs',help='Set how many epochs the model will run',type=int,default=5000,metavar='integer number')
    subparser_train.add_argument('-p','--parameters',help='Set manually parameters (weights and biases) by a .npz file',type=str,default=None,metavar='.npz file')
    subparser_train.add_argument('-l','--layers',help='Set number of layers and neurons',nargs='+',type=int,default=[2,4,1],metavar='2 4 1')
    subparser_train.add_argument('-af','--activation-function',help='Set a activation function for all the layers',type=str,default='leaky_relu',metavar='activation function name')
    subparser_train.add_argument('-of','--output-activation-function',help='Set a activation function for the output layer',type=str,default='sigmoid',metavar='activation function name')
    subparser_train.add_argument('-s','--save',help='Save the parameters into a .npz file',type=str,nargs='?',const='data/default_model_params.npz',metavar='filename')
    parser.add_argument('-V','--version',action='version',version=f'%(prog)s {version}')

    return parser.parse_args(),parser

def print_model_details(args: argparse.Namespace)->None:
    print(f"\33[1;34mLayers:\033[0m {args.layers}\n"
    f"\33[1;34mLearning rate:\033[0m {args.learning_rate}\n"
    f"\33[1;34mEpochs:\033[0m {args.epochs}\n"
    f"\33[1;34mHidden layer's activation function:\033[0m {Utils.search_activation_function(args.activation_function).__name__}\n"
    f"\33[1;34mOutput layer activation function:\033[0m {Utils.search_activation_function(args.output_activation_function).__name__}"
        )

def load_input_data(args: argparse.Namespace)->np.ndarray:
    return np.load(args.input)

def load_dataset(args: argparse.Namespace)->tuple[np.ndarray,np.ndarray]:
    dataset=np.load(args.dataset)
    input_data=dataset['input_data']
    expected_output=dataset['expected_output']
    return input_data,expected_output

def main()->None:
    args,parser=parse_args()

    if len(argv)==1:
        parser.print_help()
        exit(0)

    if args.command=='train':
        if not args.epochs > 0 or not args.learning_rate > 0:
            parser.error("arguments: flags or learning rate must be greater than 0")
        if len(args.layers) <= 1:
            parser.error("arguments: number of layers must be above 1")

        x,y=load_dataset(args)
        activation_function=Utils.search_activation_function(args.activation_function)
        output_activation_function=Utils.search_activation_function(args.output_activation_function)
        m = Model(x,y,args.layers,activation_function,output_activation_function)

        print_model_details(args)
        if not args.parameters is None:
            m.load_parameters(args.parameters)
        if m.imported_parameters:
            print("\33[33mTraining model with imported parameters\033[0m...")
        m.train(args.learning_rate,args.epochs)
        print("\33[1;32mPrediction:\033[0m\n",m.predicted_output)

        if args.save:
            m.save_parameters(args.save)
            if '.npz' not in args.save:
                print(f"Parameters saved as {args.save}.npz")
            else:
                print(f"Parameters saved as {args.save}")

    if args.command=='predict':
        input_data=load_input_data(args)
        m = Model(input_data,None,None,None,None)
        print(f"\33[33mInput data: \033[0m{args.input}")
        print(f"\33[33mRunning inference with loaded parameters from: \033[0m{args.load}")
        m.predict(args.load)
        print("\33[1;32mPrediction:\033[0m\n",m.predicted_output)

if __name__ == '__main__':
    main()