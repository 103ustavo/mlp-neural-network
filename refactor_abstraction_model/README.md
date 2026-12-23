# MLP Abstraction

Creating models with n-layers, n-neurons, with selection of activation and loss functions without rewriting the code everytime.

## What changed?
Now it is possible to make models with any layers you want, choosing a number of neurons, which activation and loss functions you'd use without changing the code everytime, just using classes abstracting the model, the same core principle remains.

## Classes

`Layer(shape, activation function, weight, bias)`

`Model(input data, expected output, number of layers, activation function of all layers, activation function of output layer)`

The classes and its methods/attributes has been documented, describing the methods/properties.

## Installing & Running
Creating a Python virtual environment named .venv: `python -m venv .venv`

Or using the make command: `make venv` for Linux/MacOS

After creating the venv, you activate and install all the dependencies in the virtual environment.

Activating the virtual environment:
- For Windows:
    - Powershell `.\.venv\Scripts\Activate.ps1`
    - CMD `.\.venv\Scripts\activate.bat`
    - Or just `.\.venv\Scripts\activate`
- For Linux/MacOS: `source .venv/bin/activate`

Once within the virtual environment

For Linux/MacOS users, `make help` show the available commands

For Linux/MacOS the commands are:
- Install requirements: `make install`
- Train: `make train`
- Predict: `make predict`

For Windows:
- Install requirements: `pip install -r requirements.txt`
- Train (with default parameters and dataset set before): `python main.py train data/default_dataset.npz`
- Predict (with parameters saved after training): `python main.py predict data/default_input_data.npy -L data/default_model_params.npz`

For more info: `python main.py -h`

Cleaning temp files and cache: `make clean`

Or:
- on Powershell `rm __pycache__ src/__pycache__`
- on CMD `del __pycache__ src/__pycache__`

Deactivating the virtual environment:
`deactivate`

## Using the tools
Generate datasets, inputs or weights to put into the main.py as parameters, without passing them by hand.

For now they do not accept arguments like the main.py, you'll need to change the code to what you want generate.

On directory `utils`, all the files with the prefix `generate_` are the ones you can change to generate new data.

You can run rather in the root directory using: `python -m utils.[filename code]`.

Or inside `utils`: the command `python [filename code]`.

But you'll need to move the generated files to `data` directory.

This is a early version, expect bugs and improvements.