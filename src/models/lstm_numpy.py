"""Pure-NumPy Long Short-Term Memory (LSTM) network with BPTT and Adam optimizer."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid activation."""
    clipped = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-clipped))


class NumpyLSTM:
    """Single-layer LSTM with dense output head for sequence regression or binary classification.

    Implemented cleanly in NumPy with full Backpropagation Through Time (BPTT),
    gradient norm clipping, forget-gate bias initialization (+1.0), and Adam optimization.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 24,
        task: Literal["regression", "classification"] = "regression",
        lr: float = 0.008,
        seed: int = 42,
    ) -> None:
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.task = task
        self.lr = lr
        self.seed = seed

        rng = np.random.default_rng(seed)
        concat_dim = hidden_dim + input_dim

        # Xavier/Glorot initialization for combined gate matrix [f, i, g, o]
        scale = np.sqrt(2.0 / (concat_dim + hidden_dim))
        self.W = rng.normal(0.0, scale, size=(concat_dim, 4 * hidden_dim))
        self.b = np.zeros((1, 4 * hidden_dim), dtype=float)
        # Initialize forget gate bias to 1.0 to preserve long-range gradient flow
        self.b[0, :hidden_dim] = 1.0

        out_scale = np.sqrt(2.0 / (hidden_dim + 1))
        self.W_out = rng.normal(0.0, out_scale, size=(hidden_dim, 1))
        self.b_out = np.zeros((1,), dtype=float)

        # Adam state
        self._adam_t = 0
        self._m: Dict[str, np.ndarray] = {}
        self._v: Dict[str, np.ndarray] = {}
        for name, param in self._params().items():
            self._m[name] = np.zeros_like(param)
            self._v[name] = np.zeros_like(param)

        self.train_losses: List[float] = []
        self.val_losses: List[float] = []

    def _params(self) -> Dict[str, np.ndarray]:
        return {
            "W": self.W,
            "b": self.b,
            "W_out": self.W_out,
            "b_out": self.b_out,
        }

    def forward(
        self, X: np.ndarray
    ) -> Tuple[np.ndarray, Dict[str, object]]:
        """Run forward pass over sequences X of shape (N, T, D)."""
        n_batch, seq_len, _ = X.shape
        h_prev = np.zeros((n_batch, self.hidden_dim), dtype=float)
        c_prev = np.zeros((n_batch, self.hidden_dim), dtype=float)

        steps = []
        for t in range(seq_len):
            x_t = X[:, t, :]
            z_t = np.hstack([h_prev, x_t])
            gates = z_t @ self.W + self.b

            h_dim = self.hidden_dim
            f_t = _sigmoid(gates[:, :h_dim])
            i_t = _sigmoid(gates[:, h_dim : 2 * h_dim])
            g_t = np.tanh(gates[:, 2 * h_dim : 3 * h_dim])
            o_t = _sigmoid(gates[:, 3 * h_dim :])

            c_t = f_t * c_prev + i_t * g_t
            tanh_c = np.tanh(c_t)
            h_t = o_t * tanh_c

            steps.append((z_t, f_t, i_t, g_t, o_t, c_prev, tanh_c))
            h_prev, c_prev = h_t, c_t

        logits = h_prev @ self.W_out + self.b_out
        if self.task == "classification":
            y_pred = _sigmoid(logits)
        else:
            y_pred = logits

        cache = {"steps": steps, "h_last": h_prev, "y_pred": y_pred}
        return y_pred, cache

    def compute_loss(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        """Compute MSE (regression) or Binary Cross-Entropy (classification) loss."""
        y_col = y_true.reshape(-1, 1)
        if self.task == "classification":
            eps = 1e-7
            p = np.clip(y_pred, eps, 1.0 - eps)
            return float(-np.mean(y_col * np.log(p) + (1.0 - y_col) * np.log(1.0 - p)))
        return float(np.mean((y_pred - y_col) ** 2))

    def backward(
        self, y_true: np.ndarray, cache: Dict[str, object]
    ) -> Dict[str, np.ndarray]:
        """Compute exact BPTT gradients with respect to all model parameters."""
        y_col = y_true.reshape(-1, 1)
        y_pred: np.ndarray = cache["y_pred"]  # type: ignore[assignment]
        h_last: np.ndarray = cache["h_last"]  # type: ignore[assignment]
        steps: list = cache["steps"]  # type: ignore[assignment]
        n_batch = y_col.shape[0]

        if self.task == "classification":
            d_logits = (y_pred - y_col) / n_batch
        else:
            d_logits = (2.0 / n_batch) * (y_pred - y_col)

        dW_out = h_last.T @ d_logits
        db_out = np.sum(d_logits, axis=0)

        dh_next = d_logits @ self.W_out.T
        dc_next = np.zeros_like(dh_next)

        dW = np.zeros_like(self.W)
        db = np.zeros_like(self.b)

        for z_t, f_t, i_t, g_t, o_t, c_prev, tanh_c in reversed(steps):
            dh = dh_next
            do = dh * tanh_c
            dc = dc_next + dh * o_t * (1.0 - tanh_c**2)

            df = dc * c_prev
            di = dc * g_t
            dg = dc * i_t
            dc_next = dc * f_t

            d_f_pre = df * f_t * (1.0 - f_t)
            d_i_pre = di * i_t * (1.0 - i_t)
            d_g_pre = dg * (1.0 - g_t**2)
            d_o_pre = do * o_t * (1.0 - o_t)

            d_gates = np.hstack([d_f_pre, d_i_pre, d_g_pre, d_o_pre])
            dW += z_t.T @ d_gates
            db += np.sum(d_gates, axis=0, keepdims=True)

            dz = d_gates @ self.W.T
            dh_next = dz[:, : self.hidden_dim]

        return {"W": dW, "b": db, "W_out": dW_out, "b_out": db_out}

    def _adam_step(
        self, grads: Dict[str, np.ndarray], clip_norm: float = 5.0
    ) -> None:
        """Apply global norm gradient clipping and an Adam parameter update."""
        total_sq = sum(float(np.sum(g**2)) for g in grads.values())
        norm = np.sqrt(total_sq)
        if norm > clip_norm:
            scale = clip_norm / (norm + 1e-12)
            grads = {k: v * scale for k, v in grads.items()}

        self._adam_t += 1
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        params = self._params()

        for name, grad in grads.items():
            self._m[name] = beta1 * self._m[name] + (1.0 - beta1) * grad
            self._v[name] = beta2 * self._v[name] + (1.0 - beta2) * (grad**2)
            m_hat = self._m[name] / (1.0 - beta1**self._adam_t)
            v_hat = self._v[name] / (1.0 - beta2**self._adam_t)
            params[name] -= self.lr * m_hat / (np.sqrt(v_hat) + eps)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        epochs: int = 80,
        batch_size: int = 32,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> Dict[str, List[float]]:
        """Train the LSTM using mini-batch Adam and restore the best weights."""
        rng = np.random.default_rng(self.seed)
        n_samples = len(X_train)
        self.train_losses = []
        self.val_losses = []

        best_loss = float("inf")
        best_state = {k: v.copy() for k, v in self._params().items()}

        for _ in range(epochs):
            perm = rng.permutation(n_samples)
            epoch_losses = []
            for start in range(0, n_samples, batch_size):
                idx = perm[start : start + batch_size]
                y_pred, cache = self.forward(X_train[idx])
                loss = self.compute_loss(y_pred, y_train[idx])
                epoch_losses.append(loss)
                grads = self.backward(y_train[idx], cache)
                self._adam_step(grads)

            train_loss = float(np.mean(epoch_losses))
            self.train_losses.append(train_loss)

            if X_val is not None and y_val is not None and len(X_val) > 0:
                val_pred, _ = self.forward(X_val)
                val_loss = self.compute_loss(val_pred, y_val)
                self.val_losses.append(val_loss)
                monitored = val_loss
            else:
                monitored = train_loss

            if monitored < best_loss:
                best_loss = monitored
                best_state = {k: v.copy() for k, v in self._params().items()}

        # Restore best observed checkpoint
        self.W[...] = best_state["W"]
        self.b[...] = best_state["b"]
        self.W_out[...] = best_state["W_out"]
        self.b_out[...] = best_state["b_out"]

        return {"train_losses": self.train_losses, "val_losses": self.val_losses}

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Generate predictions (continuous values or probabilities) for sequences X."""
        y_pred, _ = self.forward(X)
        return y_pred.ravel()

    def save(self, path: Path) -> None:
        """Persist LSTM weights and hyperparameters to an .npz file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            W=self.W,
            b=self.b,
            W_out=self.W_out,
            b_out=self.b_out,
            meta=np.array([self.input_dim, self.hidden_dim, self.lr, self.seed], dtype=float),
            task=np.array([self.task]),
            train_losses=np.array(self.train_losses, dtype=float),
            val_losses=np.array(self.val_losses, dtype=float),
        )

    @classmethod
    def load(cls, path: Path) -> "NumpyLSTM":
        """Load a saved NumpyLSTM checkpoint from .npz."""
        data = np.load(path, allow_pickle=False)
        meta = data["meta"]
        task = str(data["task"][0])
        model = cls(
            input_dim=int(meta[0]),
            hidden_dim=int(meta[1]),
            task=task,  # type: ignore[arg-type]
            lr=float(meta[2]),
            seed=int(meta[3]),
        )
        model.W[...] = data["W"]
        model.b[...] = data["b"]
        model.W_out[...] = data["W_out"]
        model.b_out[...] = data["b_out"]
        model.train_losses = data["train_losses"].tolist()
        model.val_losses = data["val_losses"].tolist()
        return model
