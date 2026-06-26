"""A small Gaussian Hidden Markov Model, written from scratch.

WHY NOT JUST IMPORT hmmlearn?
-----------------------------
Two reasons. First, the whole pitch of this project is "do regime detection
*honestly*", and you can't claim that while treating the model as a black box.
Second, the walk-forward loop needs to update today's regime belief from a frozen
model using only the *forward* pass (no peeking at the future) — that's the
`forward_filter` method below, and it's exactly the piece a Viterbi-on-the-whole
-series shortcut hides.

WHAT AN HMM IS, IN ONE PARAGRAPH
--------------------------------
The market is assumed to sit in one of K hidden "moods" (regimes). Each mood emits
daily observations (here: return + volatility) from its own Gaussian. Moods are
sticky — there's a transition matrix giving the odds of staying vs switching. We
never see the mood directly; we infer it from the observations.

Three classic algorithms, all implemented here in log-space for stability:
  - forward-backward  -> smoothed state probabilities (uses the whole window)
  - Baum-Welch (EM)   -> learns means, covariances, and the transition matrix
  - Viterbi           -> the single most likely state path
  - forward_filter    -> ONLINE state belief using only data up to "now"
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp
from scipy.stats import multivariate_normal
from sklearn.cluster import KMeans


class GaussianHMM:
    """A full-covariance Gaussian HMM fitted with Baum-Welch (EM).

    Parameters
    ----------
    n_states : number of hidden regimes.
    n_iter   : max EM iterations.
    tol      : stop when the log-likelihood improves by less than this.
    reg      : ridge added to each covariance diagonal (keeps them invertible
               on small or degenerate windows).
    seed     : makes the KMeans init and EM reproducible.
    """

    def __init__(self, n_states: int = 3, n_iter: int = 100, tol: float = 1e-4,
                 reg: float = 1e-4, seed: int = 42) -> None:
        self.n_states = n_states
        self.n_iter = n_iter
        self.tol = tol
        self.reg = reg
        self.seed = seed
        # Learned parameters (set by fit):
        self.startprob_: np.ndarray | None = None
        self.transmat_: np.ndarray | None = None
        self.means_: np.ndarray | None = None
        self.covars_: np.ndarray | None = None
        self.loglik_: float = -np.inf

    # ----------------------------------------------------------------- init -- #
    def _init_params(self, X: np.ndarray) -> None:
        n, d = X.shape
        k = self.n_states
        km = KMeans(n_clusters=k, n_init=10, random_state=self.seed).fit(X)
        self.means_ = km.cluster_centers_.copy()
        glob_cov = np.cov(X.T) + self.reg * np.eye(d)
        self.covars_ = np.array([glob_cov.copy() for _ in range(k)])
        # Start uniform; make the transition matrix sticky (regimes persist).
        self.startprob_ = np.full(k, 1.0 / k)
        self.transmat_ = np.full((k, k), 0.1 / max(k - 1, 1))
        np.fill_diagonal(self.transmat_, 0.9)

    # ------------------------------------------------------------- emissions -- #
    def _log_emission(self, X: np.ndarray) -> np.ndarray:
        """(T, K) matrix of log N(x_t | mu_k, Sigma_k)."""
        n = len(X)
        logB = np.empty((n, self.n_states))
        for k in range(self.n_states):
            logB[:, k] = multivariate_normal.logpdf(
                X, mean=self.means_[k], cov=self.covars_[k], allow_singular=True)
        return logB

    # --------------------------------------------------------- forward/back -- #
    def _forward(self, logB: np.ndarray) -> tuple[np.ndarray, float]:
        n, k = logB.shape
        log_t = np.log(self.transmat_ + 1e-300)
        log_a = np.empty((n, k))
        log_a[0] = np.log(self.startprob_ + 1e-300) + logB[0]
        for t in range(1, n):
            log_a[t] = logB[t] + logsumexp(log_a[t - 1][:, None] + log_t, axis=0)
        return log_a, float(logsumexp(log_a[-1]))

    def _backward(self, logB: np.ndarray) -> np.ndarray:
        n, k = logB.shape
        log_t = np.log(self.transmat_ + 1e-300)
        log_b = np.zeros((n, k))
        for t in range(n - 2, -1, -1):
            log_b[t] = logsumexp(
                log_t + (logB[t + 1] + log_b[t + 1])[None, :], axis=1)
        return log_b

    # -------------------------------------------------------------- fit (EM) -- #
    def fit(self, X: np.ndarray) -> "GaussianHMM":
        X = np.asarray(X, dtype=float)
        self._init_params(X)
        n, d = X.shape
        prev_ll = -np.inf

        for _ in range(self.n_iter):
            logB = self._log_emission(X)
            log_a, ll = self._forward(logB)
            log_b = self._backward(logB)

            # Posterior state probs gamma[t, k] and pair-probs xi[t, j, k].
            log_gamma = log_a + log_b
            log_gamma -= logsumexp(log_gamma, axis=1, keepdims=True)
            gamma = np.exp(log_gamma)

            log_t = np.log(self.transmat_ + 1e-300)
            log_xi = (log_a[:-1, :, None] + log_t[None, :, :]
                      + (logB[1:] + log_b[1:])[:, None, :] - ll)
            xi = np.exp(log_xi)

            # ---- M-step -------------------------------------------------- #
            self.startprob_ = gamma[0] / gamma[0].sum()

            trans = xi.sum(axis=0)
            trans /= trans.sum(axis=1, keepdims=True) + 1e-300
            self.transmat_ = trans

            nk = gamma.sum(axis=0) + 1e-300
            self.means_ = (gamma.T @ X) / nk[:, None]
            for k in range(self.n_states):
                diff = X - self.means_[k]
                cov = (gamma[:, k, None] * diff).T @ diff / nk[k]
                self.covars_[k] = cov + self.reg * np.eye(d)

            if ll - prev_ll < self.tol:
                prev_ll = ll
                break
            prev_ll = ll

        self.loglik_ = prev_ll
        return self

    # ---------------------------------------------------------- inference --- #
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Most likely state path over the whole sequence (Viterbi).

        NOTE: Viterbi looks at the *entire* sequence, so the label at time t can be
        influenced by observations after t. That's the right tool for describing
        history, and exactly the wrong tool for a live decision — use
        `forward_filter` for that.
        """
        X = np.asarray(X, dtype=float)
        logB = self._log_emission(X)
        n, k = logB.shape
        log_t = np.log(self.transmat_ + 1e-300)

        delta = np.empty((n, k))
        psi = np.zeros((n, k), dtype=int)
        delta[0] = np.log(self.startprob_ + 1e-300) + logB[0]
        for t in range(1, n):
            scores = delta[t - 1][:, None] + log_t
            psi[t] = np.argmax(scores, axis=0)
            delta[t] = logB[t] + np.max(scores, axis=0)

        path = np.empty(n, dtype=int)
        path[-1] = int(np.argmax(delta[-1]))
        for t in range(n - 2, -1, -1):
            path[t] = psi[t + 1, path[t + 1]]
        return path

    def forward_filter(self, X: np.ndarray) -> np.ndarray:
        """Online filtered posterior p(state_t | x_1..x_t) — no future used.

        Returns a (T, K) array; the last row is today's regime belief given only
        what's known so far. This is the honest, deployable classifier.
        """
        X = np.asarray(X, dtype=float)
        logB = self._log_emission(X)
        log_a, _ = self._forward(logB)
        log_filt = log_a - logsumexp(log_a, axis=1, keepdims=True)
        return np.exp(log_filt)

    # ----------------------------------------------------- incremental API -- #
    # These let the walk-forward loop advance one day at a time with a frozen
    # model — the "online forward update" — instead of re-scanning the whole
    # window every day. They're the cheap, deployable path.
    def _log_emission_row(self, x_row: np.ndarray) -> np.ndarray:
        x_row = np.asarray(x_row, dtype=float)
        return np.array([
            multivariate_normal.logpdf(x_row, mean=self.means_[k],
                                       cov=self.covars_[k], allow_singular=True)
            for k in range(self.n_states)])

    def forward_init(self, x_row: np.ndarray) -> np.ndarray:
        """Unnormalized log forward message after the first observation."""
        return np.log(self.startprob_ + 1e-300) + self._log_emission_row(x_row)

    def forward_step(self, log_a_prev: np.ndarray, x_row: np.ndarray) -> np.ndarray:
        """Advance the log forward message by one new observation."""
        log_t = np.log(self.transmat_ + 1e-300)
        return self._log_emission_row(x_row) + logsumexp(
            log_a_prev[:, None] + log_t, axis=0)

    @staticmethod
    def belief(log_a: np.ndarray) -> np.ndarray:
        """Normalize a log forward message into a probability vector."""
        return np.exp(log_a - logsumexp(log_a))
