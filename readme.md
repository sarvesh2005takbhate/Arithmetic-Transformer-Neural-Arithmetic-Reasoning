#  Arithmetic Transformer  
*A Transformer-based Neural Network for Learning Addition and Subtraction*


## Overview

This project implements a Transformer-based sequence-to-sequence model inspired by the paper **“Attention Is All You Need”** to perform arithmetic operations such as addition and subtraction.

Instead of using symbolic rules or hard-coded logic, the model learns arithmetic patterns from data by training on thousands of synthetic examples. The goal is to analyze whether a Transformer can:

- Learn digit-level arithmetic  
- Handle carry propagation  
- Generalize to unseen number ranges  
- Exhibit algorithmic reasoning behavior  


## Motivation

Arithmetic is a structured, rule-based problem that requires:

- Long-range dependencies (carry propagation)
- Sequential reasoning
- Digit alignment and positional awareness

This project explores whether a Transformer — originally designed for language modeling and translation — can learn structured arithmetic reasoning purely from data.


##  Model Architecture

The implementation follows the standard Encoder–Decoder Transformer architecture:

Multi-head attention is **implemented from scratch** (no `nn.MultiheadAttention` or `nn.Transformer`): the `MultiHeadAttention` module in `code.ipynb` has its own Q/K/V projections, head splitting, scaled dot-product attention `softmax(QKᵀ / √d_k)V` with attention dropout, padding and causal masks, and an output projection. It is used for encoder self-attention, masked decoder self-attention, and encoder–decoder cross-attention.

### 🔹 Encoder
- Token Embedding  
- Positional Encoding  
- Multi-Head Self-Attention  
- Feedforward Network (Linear → ReLU → Linear)  
- Residual Connections + Layer Normalization  

### 🔹 Decoder
- Masked Self-Attention  
- Encoder–Decoder Cross-Attention  
- Feedforward Network  
- Residual Connections + Layer Normalization  
- Final Linear Layer + Softmax  


## Data Pipeline

### Example Input

23 + 58 = 81



### Pipeline Steps
1. Character-level tokenization  
2. Convert tokens to token IDs  
3. Embedding lookup  
4. Add positional encoding  
5. Encoder–decoder forward pass  
6. Cross-entropy loss computation  
7. Backpropagation & weight updates  


## Training Details

- **Loss Function:** Cross-Entropy Loss  
- **Optimizer:** Adam  
- **Decoding:** Autoregressive  
- **Training Strategy:** Teacher Forcing  
- **Masking:** Future tokens masked in decoder  

The model predicts one output token at a time while preventing access to future tokens during training.


##  Key Concepts Demonstrated

- Self-attention mechanism  
- Multi-head attention  
- Positional encoding  
- Masked decoding  
- Residual learning  
- Generalization vs memorization  


##  Experimental Observations

Main model: 1,394,319 parameters, 10 epochs, seed 42.

| Set | Exact match | Digit accuracy |
|---|---|---|
| Test (operands of 1–5 digits, as in training) | 95.67% | 98.68% |
| Generalization | 9.54% | 18.81% |

- The model does not extrapolate to longer numbers. 4,500 of the 5,000 generalization problems have 6–8 digit operands; the other 500 are special cases with operands of at most 5 digits.
- Each of the 10 test errors shown in the notebook is a single missed or spurious carry/borrow (e.g. `246+554` → 700 instead of 800).

### Ablations

| Config | Test exact match | Generalization exact match |
|---|---|---|
| Baseline (d_model 128, FF 512, 3+3 layers, 8 heads, dropout 0.1) | 82.60% | 8.16% |
| Smaller (d_model 64, FF 256) | 54.14% | 4.18% |
| Larger (d_model 256, FF 1024) | 95.85% | 9.38% |
| 2+2 layers | 82.28% | 7.50% |
| 4+4 layers | 82.82% | 8.12% |
| 4 heads | 83.15% | 8.44% |
| 16 heads | 84.76% | 8.06% |
| Dropout 0.3 | 14.97% | 0.84% |
| No dropout | 89.23% | 8.90% |

These were run with `nn.MultiheadAttention` for 5 epochs each, as single unseeded runs, before the switch to from-scratch attention.

**Takeaway:** width (d_model 64 → 256, with FF scaled alongside) mattered far more than depth or number of heads.


##  Limitations

- Attention complexity is O(n²)  
- Performance degrades for much longer sequences  
- No explicit symbolic reasoning — learning is data-driven  


##  How to Run

### Clone Repository

git clone https://github.com/sarvesh2005takbhate/Arithmetic-Transformer-Neural-Arithmetic-Reasoning.git
