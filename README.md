# JAX ML Tutorials

Classic machine-learning models implemented from scratch in [JAX](https://github.com/jax-ml/jax).
No high-level libraries such as Flax or Haiku: parameters are plain pytrees, gradients come from
`jax.grad` / `jax.value_and_grad`, recurrence from `jax.lax.scan`, and optimisation from
[Optax](https://github.com/google-deepmind/optax).

The notebooks build up in order, from automatic differentiation to recurrent sequence models.

## Contents

| # | Notebook | Model | Dataset |
|---|----------|-------|---------|
| 01 | [auto_diff](01_auto_diff.ipynb) | Automatic differentiation, gradient descent | toy functions |
| 02 | [linear_regression](02_linear_regression.ipynb) | Linear regression (MSE) | synthetic |
| 03a | [logistic_regression](03a_logistic_regression.ipynb) | Binary logistic regression | scikit-learn |
| 03b | [logistic_regression_multi](03b_logistic_regression_multi.ipynb) | Softmax regression | Iris |
| 04 | [batched_logistic_regression_multi](04_batched_logistic_regression_multi.ipynb) | Mini-batch softmax regression | MNIST |
| 05a | [cnn](05a_cnn.ipynb) | Convolutional neural network | CIFAR-10 |
| 05b | [cnn_residual](05b_cnn_residual.ipynb) | CNN with residual connections | CIFAR-10 |
| 06 | [autoencoder](06_autoencoder.ipynb) | Autoencoder | MNIST |
| 07 | [variational_autoencoder](07_variational_autoencoder.ipynb) | Variational autoencoder (β-annealing) | MNIST |
| 08 | [rnn](08_rnn.ipynb) | Character-level RNN | Tiny Shakespeare |
| 09 | [rnn_gru](09_rnn_gru.ipynb) | Character-level GRU | Tiny Shakespeare |
| 10 | [rnn_gru_imdb](10_rnn_gru_imdb.ipynb) | GRU sentiment classifier (work in progress) | IMDB |

## JAX concepts covered

`grad` / `value_and_grad` · `jit` · `vmap` · `lax.scan` · explicit PRNG key handling ·
parameter pytrees · Optax optimisers

## Setup

```bash
pip install jax optax numpy matplotlib seaborn scikit-learn torch torchvision datasets
jupyter lab
```

PyTorch / torchvision and Hugging Face `datasets` are used only to download and batch data;
all models and training are in JAX. For GPU support, install JAX following the
[official instructions](https://docs.jax.dev/en/latest/installation.html).

## License

[MIT](LICENSE)
