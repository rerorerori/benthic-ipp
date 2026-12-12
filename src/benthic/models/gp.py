"""Sparse variational Gaussian process (SVGP) multi-class classifier.

Reference:
    - Hensman, Matthews & Ghahramani (2015), "Scalable Variational Gaussian
      Process Classification", AISTATS.
"""

from __future__ import annotations

from typing import Any

import gpytorch
import numpy as np
import torch
from sklearn.cluster import KMeans

from benthic.common.seed import make_rng, make_torch_generator

_MIN_STD: float = 1e-12
_MIN_VARIANCE: float = 1e-9
_CHOLESKY_JITTER: float = 1e-4
_PRED_SEED_SALT: int = 0x517CC1B7


class _SafeSoftmaxLikelihood(gpytorch.likelihoods.SoftmaxLikelihood):
    """SoftmaxLikelihood without GPyTorch's legacy ``num_data == K`` transpose quirk.

    In GPyTorch 1.15.2, ``SoftmaxLikelihood.forward`` transposes ``function_samples``
    whenever ``function_samples.shape[-2] == num_features`` to support a deprecated
    ``(K, N)`` layout. With ``IndependentMultitaskVariationalStrategy`` the input is
    always ``(..., N, K)``; overriding ``forward`` avoids silently transposing
    minibatches whose size happens to equal ``K``.
    """

    def __init__(self, num_classes: int) -> None:
        super().__init__(num_classes=num_classes, mixing_weights=False)

    def forward(
        self,
        function_samples: torch.Tensor,
        *params: Any,
        **kwargs: Any,
    ) -> torch.distributions.Categorical:
        if function_samples.shape[-1] != self.num_classes:
            raise RuntimeError(
                f"Expected last dimension {self.num_classes}, got {function_samples.shape[-1]}."
            )
        return torch.distributions.Categorical(logits=function_samples)


class _MultiClassSVGP(gpytorch.models.ApproximateGP):
    """Independent per-class latent SVGP with ARD RBF kernel.

    # Hensman, Matthews & Ghahramani 2015 (scalable variational GP classification)
    """

    def __init__(
        self,
        inducing_points: torch.Tensor,
        num_classes: int,
        *,
        learn_inducing_locations: bool = True,
    ) -> None:
        num_inducing = inducing_points.shape[-2]
        n_features = inducing_points.shape[-1]
        batch_shape = torch.Size([num_classes])

        variational_distribution = gpytorch.variational.CholeskyVariationalDistribution(
            num_inducing_points=num_inducing,
            batch_shape=batch_shape,
        )
        base_strategy = gpytorch.variational.VariationalStrategy(
            self,
            inducing_points,
            variational_distribution,
            learn_inducing_locations=learn_inducing_locations,
        )
        variational_strategy = gpytorch.variational.IndependentMultitaskVariationalStrategy(
            base_strategy,
            num_tasks=num_classes,
        )
        super().__init__(variational_strategy)

        self.mean_module = gpytorch.means.ConstantMean(batch_shape=batch_shape)
        self.covar_module = gpytorch.kernels.ScaleKernel(
            gpytorch.kernels.RBFKernel(
                ard_num_dims=n_features,
                batch_shape=batch_shape,
            ),
            batch_shape=batch_shape,
        )

    def forward(self, x: torch.Tensor) -> gpytorch.distributions.MultivariateNormal:
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)


def _stable_softmax_last_axis(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax along the last axis in float64."""
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


class SparseGPClassifier:
    """Sparse variational multi-class GP with per-class independent ARD RBF GPs.

    Inducing points are initialized with k-means (or all training points when
    ``N < n_inducing``) and trained by maximizing the Variational ELBO via Adam.
    Predictive probabilities average ``n_mc_samples`` softmax draws from the
    marginal latent posterior ``q(f(x))``. Sampling uses a point-major NumPy
    Generator stream so batched and unbatched predictions are identical.

    # Hensman, Matthews & Ghahramani 2015 (scalable variational GP classification)
    # docs/specs/03-prob-classifier.md, Sec. 3.3
    """

    def __init__(
        self,
        n_classes: int,
        *,
        n_inducing: int = 64,
        epochs: int = 150,
        lr: float = 5e-2,
        train_batch_size: int = 256,
        n_mc_samples: int = 64,
        num_likelihood_samples: int = 16,
        learn_inducing_locations: bool = True,
        kmeans_n_init: int = 3,
        batch_size: int = 8192,
        device: str = "cpu",
        seed: int = 0,
    ) -> None:
        if n_classes < 2:
            raise ValueError(f"n_classes must be >= 2, got {n_classes}.")
        if n_inducing < 1:
            raise ValueError(f"n_inducing must be >= 1, got {n_inducing}.")
        if epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {epochs}.")
        if lr <= 0.0:
            raise ValueError(f"lr must be > 0, got {lr}.")
        if train_batch_size < 1 or batch_size < 1:
            raise ValueError("train_batch_size and batch_size must be >= 1.")
        if n_mc_samples < 1 or num_likelihood_samples < 1:
            raise ValueError("n_mc_samples and num_likelihood_samples must be >= 1.")
        if kmeans_n_init < 1:
            raise ValueError(f"kmeans_n_init must be >= 1, got {kmeans_n_init}.")

        self.n_classes: int = int(n_classes)
        self.n_inducing: int = int(n_inducing)
        self.epochs: int = int(epochs)
        self.lr: float = float(lr)
        self.train_batch_size: int = int(train_batch_size)
        self.n_mc_samples: int = int(n_mc_samples)
        self.num_likelihood_samples: int = int(num_likelihood_samples)
        self.learn_inducing_locations: bool = bool(learn_inducing_locations)
        self.kmeans_n_init: int = int(kmeans_n_init)
        self.batch_size: int = int(batch_size)
        self.device: torch.device = torch.device(device)
        self.seed: int = int(seed)

        self._mean: np.ndarray | None = None
        self._std: np.ndarray | None = None
        self._n_features: int = 0
        self._actual_n_inducing: int = 0
        self._model: _MultiClassSVGP | None = None
        self._likelihood: _SafeSoftmaxLikelihood | None = None

    def _validate_X(self, X: np.ndarray, *, check_fitted: bool) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] == 0:
            raise ValueError(f"Expected non-empty 2D feature array X, got shape {arr.shape}.")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Feature array X must contain only finite values.")
        if check_fitted:
            if self._model is None or self._mean is None or self._std is None:
                raise RuntimeError("Model must be fitted before calling predict.")
            if arr.shape[1] != self._n_features:
                raise ValueError(
                    f"Expected {self._n_features} features, got {arr.shape[1]}."
                )
        return arr

    def _validate_y(self, y: np.ndarray, n_samples: int) -> np.ndarray:
        targets = np.asarray(y)
        if targets.ndim != 1 or targets.shape[0] != n_samples:
            raise ValueError(
                f"Expected 1D label array y of length {n_samples}, got shape {targets.shape}."
            )
        if targets.dtype == np.bool_ or not np.issubdtype(targets.dtype, np.integer):
            raise ValueError(f"Labels y must have integer dtype, got {targets.dtype}.")
        y_i64 = targets.astype(np.int64, copy=False)
        if np.any((y_i64 < 0) | (y_i64 >= self.n_classes)):
            raise ValueError(f"Labels y must be in [0, {self.n_classes - 1}].")
        return y_i64

    def _standardize(self, X: np.ndarray) -> np.ndarray:
        assert self._mean is not None and self._std is not None
        return (X - self._mean) / self._std

    def _select_inducing_points(self, x_std: np.ndarray) -> np.ndarray:
        """Select ``min(n_inducing, N)`` inducing points via k-means (or all points)."""
        n_samples = x_std.shape[0]
        m = min(self.n_inducing, n_samples)
        if n_samples <= m:
            centers = x_std.copy()
        else:
            km = KMeans(
                n_clusters=m,
                random_state=self.seed,
                n_init=self.kmeans_n_init,
            )
            km.fit(x_std)
            centers = np.asarray(km.cluster_centers_, dtype=np.float64)
        self._actual_n_inducing = centers.shape[0]
        return centers

    def fit(self, X: np.ndarray, y: np.ndarray) -> SparseGPClassifier:
        """Fit the sparse variational GP from scratch via Adam on Variational ELBO."""
        x_arr = self._validate_X(X, check_fitted=False)
        y_arr = self._validate_y(y, n_samples=x_arr.shape[0])

        mean = np.mean(x_arr, axis=0)
        std = np.std(x_arr, axis=0)
        std = np.where(std > _MIN_STD, std, 1.0)
        self._mean = mean
        self._std = std
        self._n_features = x_arr.shape[1]

        x_std = self._standardize(x_arr)
        centers = self._select_inducing_points(x_std)
        inducing_np = np.broadcast_to(
            centers[None, :, :],
            (self.n_classes, centers.shape[0], self._n_features),
        ).copy()

        inducing_t = torch.as_tensor(inducing_np, dtype=torch.float32, device=self.device)
        x_t = torch.as_tensor(x_std, dtype=torch.float32, device=self.device)
        y_t = torch.as_tensor(y_arr, dtype=torch.long, device=self.device)
        n_samples = x_t.shape[0]

        devices = [self.device] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(self.seed)
            if self.device.type == "cuda":
                torch.cuda.manual_seed(self.seed)

            model = _MultiClassSVGP(
                inducing_points=inducing_t,
                num_classes=self.n_classes,
                learn_inducing_locations=self.learn_inducing_locations,
            ).to(self.device)
            likelihood = _SafeSoftmaxLikelihood(num_classes=self.n_classes).to(self.device)

            model.train()
            likelihood.train()

            mll = gpytorch.mlls.VariationalELBO(likelihood, model, num_data=n_samples)
            optimizer = torch.optim.Adam(
                [
                    {"params": model.parameters()},
                    {"params": likelihood.parameters()},
                ],
                lr=self.lr,
            )
            shuffle_gen = make_torch_generator(self.seed ^ 0x9E3779B9, device="cpu")

            with (
                gpytorch.settings.num_likelihood_samples(self.num_likelihood_samples),
                gpytorch.settings.cholesky_jitter(_CHOLESKY_JITTER),
            ):
                for _ in range(self.epochs):
                    if n_samples <= self.train_batch_size:
                        optimizer.zero_grad(set_to_none=True)
                        output = model(x_t)
                        loss = -mll(output, y_t)
                        loss.backward()
                        optimizer.step()
                    else:
                        perm = torch.randperm(n_samples, generator=shuffle_gen)
                        for start in range(0, n_samples, self.train_batch_size):
                            idx = perm[start : start + self.train_batch_size].to(self.device)
                            optimizer.zero_grad(set_to_none=True)
                            output = model(x_t[idx])
                            loss = -mll(output, y_t[idx])
                            loss.backward()
                            optimizer.step()

            model.eval()
            likelihood.eval()

        self._model = model
        self._likelihood = likelihood
        return self

    def _latent_marginal_moments(self, x_batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute marginal latent posterior mean and std of shape ``(batch_N, K)``."""
        assert self._model is not None
        x_std = self._standardize(x_batch)
        x_t = torch.as_tensor(x_std, dtype=torch.float32, device=self.device)
        with (
            torch.no_grad(),
            gpytorch.settings.fast_pred_var(),
            gpytorch.settings.cholesky_jitter(_CHOLESKY_JITTER),
        ):
            dist = self._model(x_t)
            mean = dist.mean.detach().to(dtype=torch.float64).cpu().numpy()
            var = (
                dist.variance.detach()
                .clamp_min(_MIN_VARIANCE)
                .to(dtype=torch.float64)
                .cpu()
                .numpy()
            )
        return mean, np.sqrt(var)

    def _sample_batch_probs(
        self,
        x_batch: np.ndarray,
        n_samples: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Draw ``(batch_N, n_samples, K)`` softmax probabilities using point-major RNG."""
        mean, std = self._latent_marginal_moments(x_batch)
        eps = rng.standard_normal(size=(x_batch.shape[0], n_samples, self.n_classes))
        f_samples = mean[:, None, :] + std[:, None, :] * eps
        return _stable_softmax_last_axis(f_samples)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict Monte Carlo marginal class probabilities, shape ``(N, K)``."""
        x_arr = self._validate_X(X, check_fitted=True)
        n_points = x_arr.shape[0]
        out = np.empty((n_points, self.n_classes), dtype=np.float64)
        rng = make_rng(self.seed ^ _PRED_SEED_SALT)

        for start in range(0, n_points, self.batch_size):
            end = min(start + self.batch_size, n_points)
            probs_batch = self._sample_batch_probs(x_arr[start:end], self.n_mc_samples, rng)
            mean_probs = np.mean(probs_batch, axis=1)
            mean_probs /= np.sum(mean_probs, axis=1, keepdims=True)
            out[start:end] = mean_probs
        return out

    def predict_proba_samples(self, X: np.ndarray, n_samples: int) -> np.ndarray:
        """Draw ``n_samples`` posterior probability samples, shape ``(n_samples, N, K)``."""
        if n_samples < 1:
            raise ValueError(f"n_samples must be >= 1, got {n_samples}.")
        x_arr = self._validate_X(X, check_fitted=True)
        n_points = x_arr.shape[0]
        out = np.empty((n_samples, n_points, self.n_classes), dtype=np.float64)
        rng = make_rng(self.seed ^ _PRED_SEED_SALT)

        for start in range(0, n_points, self.batch_size):
            end = min(start + self.batch_size, n_points)
            probs_batch = self._sample_batch_probs(x_arr[start:end], n_samples, rng)
            out[:, start:end, :] = np.transpose(probs_batch, (1, 0, 2))
        return out
