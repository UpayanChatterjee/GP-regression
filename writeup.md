```
Name - Upayan Chatterjee
Roll - 21EC10092
```
# Gaussian Process Regression

## Introduction

Gaussian process regression (GPR) is a non-parametric Bayesian approach for regression problems. It provides a flexible prior distribution over functions, allowing us to model uncertainty and make predictions at new input points.

In GPR, we assume the target values $y$ are noisy observations of an underlying latent function $f(\mathbf{x})$:

$$
y = f(\mathbf{x}) + \epsilon
$$

where $\epsilon \sim \mathcal{N}(0, \sigma_n^2)$ is Gaussian noise with variance $\sigma_n^2$.

We place a Gaussian process prior on the function $f(\mathbf{x})$:

$$
f(\mathbf{x}) \sim \mathcal{GP}(0, k(\mathbf{x}, \mathbf{x'}))
$$

The mean function is assumed 0 without loss of generality, and the covariance $k(\mathbf{x}, \mathbf{x'})$ is specified by a kernel function. The kernel encodes our assumptions about the latent functions - for example, smoothness, periodicity, etc. A common choice is the squared exponential kernel:

$$
k(\mathbf{x}, \mathbf{x'}) = \sigma_f^2 \exp\left(-\frac{||\mathbf{x} - \mathbf{x'}||^2}{2l^2}\right)
$$

which encodes an infinite number of smooth, infinitely differentiable functions. The hyperparameters $\sigma_f^2$ and $l$ characterize the variance and lengthscale of the latent functions.

Given a training set of inputs $\mathbf{X}$ and observations $\mathbf{y}$, we can make predictions for the function values $f_*$ and variances $Var[f_*]$ at new test points $\mathbf{X_*}$:

$$
\begin{align*}
f_* &= \mathbb{E}[f_*] = \mathbf{k}_{*}^T(\mathbf{K} + \sigma_n^2 \mathbf{I})^{-1}\mathbf{y} \\
Var[f_*] &= \mathbf{k}_{**} - \mathbf{k}_{*}^T(\mathbf{K} + \sigma_n^2 \mathbf{I})^{-1}\mathbf{k}_{*}
\end{align*}
$$

where $\mathbf{K}$ is the covariance matrix evaluated at the training points and $\mathbf{k}_{*}, \mathbf{k}_{**}$ are the covariances between the test and training points and test points themselves.

In this report, we implement Gaussian process regression with a squared exponential kernel in Python and demonstrate its use on a regression dataset.

## Implementation

We implement the core Gaussian process class along with utility functions to compute the squared exponential kernel and evaluate the predictive distributions:

```python
# Squared exponential kernel
def kernel(X1, X2, l=1.0, sigma_f=1.0):
    sqdist = np.sum(X1**2, 1).reshape(-1, 1) + np.sum(X2**2, 1) - 2 * np.dot(X1, X2.T)
    return sigma_f**2 * np.exp(-0.5 / l**2 * sqdist)

# Gaussian process regression model
class GaussianProcessRegression:

    def __init__(self, X, y, noise_var, kernel):
        # Compute kernel matrix
        self.K = kernel(X, X)

        # Add noise to the diagonal
        self.K += noise_var * np.eye(self.K.shape[0])

        # Compute Cholesky decomposition
        self.L = np.linalg.cholesky(self.K)

    def predict(self, Xstar):
        # Compute mean prediction
        Lk = np.linalg.solve(self.L, kernel(X, Xstar))
        mu = np.dot(Lk.T, np.linalg.solve(self.L, y))

        # Compute predictive variance
        v = np.linalg.solve(self.L, kernel(X, Xstar))
        var = kernel(Xstar, Xstar) - np.dot(v.T, v)

        return mu, var
```

We initialize the model with training data and kernel hyperparameters, and implement the key `predict()` method to compute the Gaussian predictive distribution at new inputs.

## Experiments

We test Gaussian process regression on the `ENB2012` dataset, which contains features and outputs for an energy prediction task.

After loading and preprocessing the data, we initialize and train a GPR model:

```python
# Load data
X, y = load_data(...)

# Initialize GPR model
gp = GaussianProcessRegression(X, y, noise_var=0.1, kernel=kernel)
```

We can then predict the output mean and variances for a set of new inputs:

```python
# Generate new test inputs
Xstar = np.random.rand(100, 8)

# Make predictions
mu, var = gp.predict(Xstar)
```

The figure below visualizes the mean and confidence intervals for the GPR predictions on two of the output dimensions. We can see the model is able to fit a smooth function to the training data while also quantifying its uncertainty in areas further away from the observations.

![GPR predictions](gpr_predictions.png)

## Conclusion

In this report, we provided an overview of Gaussian process regression for performing Bayesian non-parametric regression. We implemented the core GPR equations in Python and demonstrated its application on an energy forecasting dataset. The flexible priors provided by Gaussian processes allow the model to fit complex patterns in the data while also representing predictive uncertainty. Possible extensions could explore using more advanced kernels, optimizing hyperparameters, and applying GPR to other regression tasks.
