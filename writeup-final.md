```
Name : Upayan Chatterjee
Roll : 21EC10092
```
# Gaussian Process Regression

## Introduction

Gaussian process regression (GPR) is a non-parametric Bayesian approach for performing probabilistic regression. We assume our observations $\mathbf{y}$ are noisy samples from an underlying latent function $f(\mathbf{x})$:

$$ \mathbf{y} = f(\mathbf{x}) + \varepsilon, \quad \varepsilon \sim \mathcal{N}(0, \sigma_n^2) $$

We place a Gaussian process (GP) prior on the function:

$$ f(\mathbf{x}) \sim \mathcal{GP}(m(\mathbf{x}), k(\mathbf{x}, \mathbf{x'})) $$

The mean $m(\mathbf{x})$ is typically taken to be zero. The covariance function or kernel $k(\mathbf{x}, \mathbf{x'})$ encodes assumptions about the function properties - e.g. smoothness, periodicity.

Given a dataset $\mathcal{D} = \{X, \mathbf{y}\}$ of $N$ input-output pairs, we can make predictions at new inputs $\mathbf{x_*}$ by conditioning the GP on the observations. The key equations are:

$$
\begin{align}
\mu(\mathbf{x_*}) &= \mathbf{k}_{\mathbf{x_*}, X}[K(X, X) + \sigma_n^2 I]^{-1}\mathbf{y} \\
\sigma^2(\mathbf{x_*}) &= k(\mathbf{x_*}, \mathbf{x_*}) - \mathbf{k}_{\mathbf{x_*}, X}[K(X, X) + \sigma_n^2 I]^{-1}\mathbf{k}_{X, \mathbf{x_*}}
\end{align}
$$

Where $\mu(\mathbf{x_*}), \sigma^2(\mathbf{x_*})$ are the predicted mean and variance at $\mathbf{x_*}$, $K(X, X)$ is the kernel matrix for the dataset, and $\mathbf{k}_{X, \mathbf{x_*}}$ gives cross-covariances between the inputs.

In this report, we implement GP regression in Python and analyze its performance on a real-world energy prediction dataset.

## Data

The dataset contains 768 examples with 8 features related to building heating and cooling loads, along with 2 target variables.

![Training data distribution](training_data.png)

## Kernel Function

We use the squared exponential kernel:

$$ k_{SE}(\mathbf{x}, \mathbf{x'}) = \sigma_f^2 \exp\left(-\frac{1}{2l^2}||\mathbf{x} - \mathbf{x'}||^2\right) $$

This encodes an infinite number of smooth, infinitely differentiable functions:

![SE kernel sample](kernel_sample.png)

The lengthscale $l$ controls how quickly the correlations decay with distance. The signal variance $\sigma_f^2$ scales the overall variability.

## Implementation

We implement the core GP class in Python along with utility functions for the SE kernel.

Key steps include computing the kernel matrix $K(X, X)$, adding noise, inverting via Cholesky decomposition, and using the equations above to predict mean and variance at new points.

## Results

We train the GP model on the dataset and generate predictions for a held-out test set. The figure below shows sample predictions with 95% confidence intervals:

![GP predictions](predictions.png)

We can see the GP is able to model the variability and complex patterns in the data. Plotting the predicted vs actual values:

![Predicted vs actual](predicted_vs_actual.png)

The predictions align closely with the true values with minimal bias.

## Conclusion

In this report, we implemented Gaussian process regression in Python and analyzed its performance an energy prediction task. The flexible Bayesian modeling provided by GPs allowed the model to capture the intricacies of this real-world problem. Extensions could explore Bayesian hyperparameter optimization and more advanced kernels.
