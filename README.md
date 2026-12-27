# MLP Gradient Derivation, NumPy Implementation & PyTorch Regression

End-to-end implementation of a 2-layer Multilayer Perceptron (3 → 2 tanh → 1) with MSE loss.

## Contents

- `ex1_01_pen_and_paper.ipynb` — manual forward pass, loss, element-wise backpropagation, and gradient descent update
- `ex1_02_numpy_gradient.ipynb` — NumPy implementation of Linear and Tanh layers, MLP architecture, MSE loss, and numerical gradient checks
- `ex1_03_torch_regression.ipynb` — PyTorch MLP training loop for synthetic 2D regression (\(y = x_1^2 + x_2^2 + \text{noise}\))
- `assets/mlp_graph.png` — computational graph and gradient flow diagram

## Run

```bash
pip install -r requirements.txt
jupyter notebook