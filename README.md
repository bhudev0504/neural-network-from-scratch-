# Neural Network from Scratch

I built this because I wanted to actually understand how neural networks work — not just call `model.fit()` and hope for the best.

So I wrote everything myself. No TensorFlow, no PyTorch, no Keras. Just **NumPy, Pandas, and a lot of math.**

It trains on the classic **MNIST handwritten digits** dataset and learns to recognize digits 0–9 from 28×28 pixel images — all from scratch.

---

## What's Inside

A two-layer feedforward neural network that:
- Loads and preprocesses 42,000 handwritten digit images using Pandas
- Trains entirely via manually implemented forward prop, backprop, and gradient descent
- Predicts digit classes and visualizes individual test images with Matplotlib

---

## Network Architecture

```
Input Layer       Hidden Layer        Output Layer
(784 neurons)  →  (10 neurons, ReLU)  →  (10 neurons, Softmax)
```

Each image is 28×28 pixels = 784 input features. The hidden layer uses ReLU, and the output layer uses Softmax to give probabilities across the 10 digit classes.

---

## Training Setup

| What | Value |
|---|---|
| Weight initialization | Random uniform in [-0.5, 0.5] |
| Hidden activation | ReLU |
| Output activation | Softmax |
| Loss function | Cross-entropy |
| Optimizer | SGD (gradient descent) |
| Learning rate | 0.10 |
| Iterations | 1500 |
| Training samples | 41,000 |
| Validation samples | 1,000 |

---

## The Math (Written Out Explicitly)

**Forward pass:**
```
Z1 = W1 · X + b1       # linear transform
A1 = ReLU(Z1)          # hidden layer activation
Z2 = W2 · A1 + b2      # second linear transform
A2 = Softmax(Z2)       # output probabilities
```

**Backward pass:** gradients computed analytically via the chain rule — no autograd involved.

**Weight update:**
```
W = W - α · dW
b = b - α · db
```

---

## Stack

- **Python 3**
- **NumPy** — every matrix operation, activation, and gradient
- **Pandas** — data loading and preprocessing
- **Matplotlib** — visualizing predictions

---

## Getting Started

**1. Clone the repo**
```bash
git clone https://github.com/bhudev0504/neural-network-from-scratch.git
cd neural-network-from-scratch
```

**2. Install dependencies**
```bash
pip install numpy pandas matplotlib
```

**3. Get the dataset**

Download `train.csv` from the [Kaggle Digit Recognizer competition](https://www.kaggle.com/competitions/digit-recognizer/data) and place it in the project folder. Then update this line in the notebook:
```python
data = pd.read_csv('train.csv')
```

**4. Run the notebook**
```bash
jupyter notebook neural-network-from-scratch.ipynb
```

---

## Why Build This?

Frameworks are great — but they make it really easy to never understand what's actually happening. I wanted to know exactly what a weight update looks like, why we initialize weights randomly, what ReLU is actually doing, and how gradients flow backward through a network.
Writing it from scratch forced me to understand all of it. 
