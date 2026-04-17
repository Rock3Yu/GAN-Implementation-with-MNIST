# LSTM and GAN Implementations in PyTorch

This repository is a compact deep learning project built around two classic modeling tasks:

- implementing an LSTM cell manually for sequence prediction on a palindrome dataset
- training a fully connected GAN on MNIST and exploring latent-space interpolation

Although the project originated as a course assignment, the core value of the work is the hands-on implementation depth: recurrent gating logic, custom training loops, adversarial optimization, experiment tracking, and result analysis.

## What This Project Demonstrates

- Reproducing core deep learning components instead of relying only on high-level APIs
- Building PyTorch training pipelines for both supervised sequence modeling and adversarial learning
- Understanding how optimization choices affect learning stability and sample quality
- Communicating experimental results through saved artifacts and a written technical report

## Technical Highlights

### Part 1: Manual LSTM for Sequence Modeling

In `Part 1/`, the LSTM is implemented without using `torch.nn.LSTM`. The model defines the input, forget, cell, and output gates explicitly with linear layers and manually updates hidden and cell states across time steps.

Key points:

- custom LSTM gate equations implemented in [`Part 1/lstm.py`](Part%201/lstm.py)
- palindrome sequence dataset generation in [`Part 1/dataset.py`](Part%201/dataset.py)
- training loop with gradient clipping and evaluation tracking in [`Part 1/train.py`](Part%201/train.py)
- training / evaluation visualization utilities in [`Part 1/utils.py`](Part%201/utils.py)

The experiments show that the model handles shorter and medium-length palindromes reliably and begins to degrade more gradually than a basic RNN when sequence length increases.

### Part 2: Fully Connected GAN for MNIST

In `Part 2/`, the project trains a multilayer perceptron GAN on MNIST using a generator-discriminator setup.

Key points:

- generator with stacked linear layers, BatchNorm, LeakyReLU, and `Tanh`
- discriminator with linear layers, LeakyReLU, and sigmoid output
- adversarial training loop with alternating generator / discriminator updates
- saved sample grids during training and a serialized generator checkpoint
- latent interpolation experiments to inspect continuity in the learned representation

The GAN implementation is intentionally simple and uses fully connected layers rather than convolutional blocks, which makes the training objective and model behavior easier to inspect.

## Results

### LSTM Learning Curves

| Sequence Length | Loss | Accuracy |
| --- | --- | --- |
| 10 | ![](report/pics/lstm_10_1.png) | ![](report/pics/lstm_10_2.png) |
| 20 | ![](report/pics/lstm_20_1.png) | ![](report/pics/lstm_20_2.png) |
| 25 | ![](report/pics/lstm_25_1.png) | ![](report/pics/lstm_25_2.png) |
| 30 | ![](report/pics/lstm_30_1.png) | ![](report/pics/lstm_30_2.png) |

### GAN Training Samples

| Stage | Sample |
| --- | --- |
| Early training | ![](report/pics/gan_2_1.png) |
| Mid training | ![](report/pics/gan_2_2.png) |
| Final stage | ![](report/pics/gan_2_3.png) |

### Latent-Space Interpolation

![](report/pics/gan_3_1.png)
![](report/pics/gan_3_2.png)

## Repository Structure

```text
.
├── Part 1/
│   ├── dataset.py
│   ├── lstm.py
│   ├── train.py
│   ├── utils.py
│   └── main.ipynb
├── Part 2/
│   ├── my_gan.py
│   ├── task2.ipynb
│   ├── task3.ipynb
│   ├── mnist_generator.pt
│   ├── data/
│   ├── task2/
│   └── task3/
├── report/
│   ├── report.md
│   ├── report.pdf
│   └── pics/
└── Assignment3_2024.pdf
```

## How To Run

Environment:

- Python 3
- PyTorch
- torchvision
- numpy
- matplotlib

Run the LSTM training script:

```bash
python "Part 1/train.py" --input_length 19 --max_epoch 2000
```

Run the GAN training script:

```bash
python "Part 2/my_gan.py" --n_epochs 200 --batch_size 64
```

## Portfolio Framing

This is not a large production system, and it is not presented as one. Its value is that it shows solid hands-on deep learning fundamentals:

- implementing model internals rather than only wiring libraries together
- reasoning about training objectives and optimization behavior
- organizing experiments and preserving outputs for inspection
- turning class concepts into working PyTorch code with reproducible artifacts

## Report

The full write-up is available in:

- [`report/report.md`](report/report.md)
- [`report/report.pdf`](report/report.pdf)
