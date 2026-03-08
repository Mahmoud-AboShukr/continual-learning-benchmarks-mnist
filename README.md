# Continual Learning on Split-MNIST

This repository presents a **continual learning** project built in PyTorch on the **Split-MNIST** benchmark. The project studies how neural networks behave when tasks are learned **sequentially** rather than all at once, and compares several strategies designed to reduce **catastrophic forgetting**.

The workflow includes:
- **Naive sequential training** as a baseline
- **Joint training** as an upper-bound reference
- **Elastic Weight Consolidation (EWC)**
- **Replay-based learning**
- **Parameter-isolation style learning**
- Experiments with both **MLP** and **CNN** backbones

The project is organized as a clean experimental pipeline with configuration management, reproducibility utilities, checkpointing, task-wise training loops, evaluation, logging, and plotting.

## Project Overview

Continual learning aims to train models on a sequence of tasks while preserving performance on earlier ones. In this project, MNIST is divided into multiple tasks and learned incrementally. The goal is to analyze how different continual learning methods balance **plasticity** (learning new tasks) and **stability** (retaining old knowledge).

The notebook covers:
- data preparation and task splitting
- model definition
- training and evaluation utilities
- sequential and joint training protocols
- continual learning methods
- experiment logging and result visualization

## Methods Implemented

### Baselines
- **Naive Sequential Training**  
  Trains the model task by task with no protection against forgetting.

- **Joint Training**  
  Trains on all tasks together and serves as an approximate upper bound.

### Continual Learning Methods
- **Elastic Weight Consolidation (EWC)**  
  Regularizes updates to preserve parameters that are important for previous tasks.

- **Replay-Based Learning**  
  Revisits samples from earlier tasks while learning new ones.

- **Parameter Isolation**  
  Separates parts of the model or parameter usage across tasks to reduce interference.

## Models
The project includes two backbone families:
- **MLP**
- **CNN**

This allows a direct comparison between simpler fully connected models and convolutional architectures under the same continual learning setup.

## Repository Structure

```text
continual-learning-split-mnist/
├── continual-learning-benchmarks-mnist.ipynb
├── README.md
├── requirements.txt
└── .gitignore
```

If you later expand the project, a more scalable structure would be:

```text
continual-learning-split-mnist/
├── notebooks/
│   └── continual-learning-benchmarks-mnist.ipynb
├── checkpoints/
├── logs/
├── plots/
├── README.md
├── requirements.txt
└── .gitignore
```

## Installation

Create and activate a virtual environment, then install dependencies:

```bash
pip install -r requirements.txt
```

## How to Run

Open the notebook and run it sequentially:

```bash
jupyter notebook TP2.ipynb
```

or:

```bash
jupyter lab TP2.ipynb
```

The notebook is structured to support:
- reproducible experiments via seed configuration
- experiment logging
- checkpoint saving
- per-task and aggregate evaluation
- result plotting for later comparison

## Outputs

Depending on the configuration, the project can generate:
- saved checkpoints
- log files
- metrics for each task
- plots comparing continual learning methods
- summaries for MLP and CNN experiments

## Key Concepts Explored

- continual learning
- catastrophic forgetting
- sequential task learning
- regularization-based approaches
- replay methods
- parameter isolation
- comparison between baselines and continual learning strategies

## Tech Stack

- Python
- PyTorch
- Torchvision
- NumPy
- Matplotlib

## Notes

This repository is shared as a personal project showcasing experimental work in **continual learning** and **incremental neural network training**. It is presented as a portfolio project rather than a coursework submission.

## License

You can add an MIT License if you want the repository to be openly reusable.
