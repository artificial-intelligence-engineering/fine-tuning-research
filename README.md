# Neural Networks Research

Foundations of Neural Networks, from a single perceptron to Fine-Tuning and Adaptation of Foundation LLMs.

## Neural Network Fundamentals

| Module | Topic | Description |
| :--- | :--- | :--- |
| [`001-neuron-basic`](./001-neuron-basic/README.md) | **Artificial Neuron (Perceptron)** | Explains inputs, weights, bias, weighted sum, and sigmoid activation with a hand-drawn diagram and pure Python implementation ([`neuron.py`](./001-neuron-basic/neuron.py)). |
| [`002-neuron-training-basic`](./002-neuron-training-basic/README.md) | **Perceptron Training** | Breaks down the 8-step training loop (dataset, initialization, loss, Batch Gradient Descent, epochs) in [`main.py`](./002-neuron-training-basic/main.py) and persists the learned checkpoint to [`model.json`](./002-neuron-training-basic/model.json). |
| [`003-neuron-serving-basic`](./003-neuron-serving-basic/README.md) | **Model Serving (REST API)** | Serves the trained `model.json` checkpoint over HTTP (`GET /health`, `POST /predict`) in pure Python ([`server.py`](./003-neuron-serving-basic/server.py)) with [`client.py`](./003-neuron-serving-basic/client.py) and [`test.sh`](./003-neuron-serving-basic/test.sh). |
| [`004-neural-network-basic`](./004-neural-network-basic/README.md) | **Multi-Layer Neural Network (MLP)** | Shows why a single neuron hits a linear-separability wall (XOR/combined rules) and solves it with a `3 → 4 → 3 → 1` network trained via backpropagation in pure Python. |

## Fine-Tuning Techniques

This repository explores the core practical fine-tuning techniques for Large Language Models, grounded in *Build a Large Language Model (From Scratch)* by Sebastian Raschka and broader AI engineering practices:

- **[Classification Fine-Tuning](./fine-tuning-classification/README.md)** (`fine-tuning-classification/`): Adapts a pre-trained GPT model (`gpt2-small`, 124M) for discrete sequence classification by replacing the vocabulary output head with a task-specific linear head, freezing earlier layers, and computing loss on the final causal token.
- **[Supervised Instruction Fine-Tuning (SFT)](./fine-tuning-SFT/README.md)** (`fine-tuning-SFT/`): Teaches a pre-trained model (`gpt2-medium`, 355M) to follow natural-language instructions using Alpaca/Phi-3 prompt templates, dynamic batch padding, `-100` target masking, and automated LLM-as-a-judge evaluation.
- **[PEFT with LoRA](./fine-tuning-PEFT-LORA/README.md)** (`fine-tuning-PEFT-LORA/`): Implements Low-Rank Adaptation (`LoRALayer`, `LinearWithLoRA`) from scratch in PyTorch, freezing base weights and training low-rank adapter matrices (`~50x` fewer trainable parameters) with zero added inference latency when merged.
