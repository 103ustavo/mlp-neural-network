PYTHON ?= python3
VENV ?= .venv
BIN := $(VENV)/bin
DATA_DIR ?= data

.PHONY: help venv install train predict clean
help:
	@echo "Available commands:"
	@echo "  make venv - create virtual environment in $(VENV)"
	@echo "  make install - install the dependencies from requirements.txt"
	@echo "  make train - perform training with random weights and zeroed biases"
	@echo "  make predict - perform inference given a input"
	@echo "  make clean - remove cache and temp files"

venv:
	$(PYTHON) -m venv $(VENV)

install: venv
	$(BIN)/pip install --upgrade pip
	$(BIN)/pip install -r requirements.txt

train:
	$(BIN)/python main.py train $(DATA_DIR)/default_dataset.npz -s $(DATA_DIR)/default_model_params.npz

predict:
	$(BIN)/python main.py predict $(DATA_DIR)/default_input_data.npy -L $(DATA_DIR)/default_model_params.npz

clean:
	rm -rf __pycache__ src/__pycache__