"""Online estimates of the intended object for a stable user-supplied key."""

import numpy as np


def softmax(logits):
    weights = np.exp(logits - np.max(logits))
    return weights / weights.sum()


class Tracker:
    def __init__(self, n):
        if not isinstance(n, (int, np.integer)) or n < 1:
            raise ValueError("n must be a positive integer")
        self.n = n

    def indices(self, candidates):
        if candidates is None:
            return np.arange(self.n)
        ids = np.asarray(candidates)
        if (ids.ndim != 1 or not ids.size or not np.issubdtype(ids.dtype, np.integer)
                or (ids < 0).any() or (ids >= self.n).any() or len(np.unique(ids)) != len(ids)):
            raise ValueError("candidates must be distinct in-range integer IDs")
        return ids

    def predict(self, key, candidates=None):
        ids = self.indices(candidates)
        result = np.zeros(self.n)
        result[ids] = np.maximum(self.weights(key)[ids], 1e-300)
        return result / result.sum()

    def update(self, key, target, candidates=None):
        ids = self.indices(candidates)
        if not isinstance(target, (int, np.integer)) or target not in ids:
            raise ValueError("target must be a displayed candidate")
        self.learn(key, target, ids)

    def reset_session(self):
        """Continuing user. Persistent estimators keep history by default."""


class StatelessTracker(Tracker):
    def weights(self, key):
        return np.ones(self.n)

    def learn(self, key, target, ids):
        pass


class PositiveCountTracker(Tracker):
    def __init__(self, n, mass=1.0):
        super().__init__(n)
        if not np.isfinite(mass) or mass <= 0:
            raise ValueError("mass must be finite and positive")
        self.mass = mass
        self.counts = {}

    def weights(self, key):
        return self.counts.get(key, np.full(self.n, self.mass))

    def learn(self, key, target, ids):
        self.counts.setdefault(key, np.full(self.n, self.mass, dtype=float))[target] += 1.


class ContextualAssocTracker(Tracker):
    def __init__(self, n, rate=1.0, retention=0.95):
        super().__init__(n)
        if not np.isfinite(rate) or rate <= 0 or not 0 <= retention <= 1:
            raise ValueError("rate must be positive and retention in [0,1]")
        self.rate = rate
        self.retention = retention
        self.logits = {}

    def weights(self, key):
        return softmax(self.logits.get(key, np.zeros(self.n)))

    def learn(self, key, target, ids):
        logits = self.logits.setdefault(key, np.zeros(self.n))
        surprise = softmax(logits[ids])
        logits *= self.retention
        logits[ids] -= self.rate * surprise
        logits[target] += self.rate


class TwoTimescalePRDTracker(Tracker):
    """Re-anchored evidence and a slower persistent prior, per alias."""
    def __init__(self, n, gamma=0.72, strength=1.1, alpha=0.12):
        super().__init__(n)
        if not (0 <= gamma <= 1 and np.isfinite(strength) and strength > 0 and 0 <= alpha < 1):
            raise ValueError("invalid evidence retention, feedback strength or slow learning rate")
        self.gamma, self.strength, self.alpha = gamma, strength, alpha
        self.priors = {}
        self.fast = {}
        self.working = {}

    def weights(self, key):
        return self.working.get(key, self.priors.get(key, np.full(self.n, 1. / self.n)))

    def learn(self, key, target, ids):
        prior = self.priors.setdefault(key, np.full(self.n, 1. / self.n))
        log_evidence = self.fast.setdefault(key, np.zeros(self.n))
        log_evidence *= self.gamma
        # Under 0-1 mismatch loss l(h) = 1[h != target], subtracting strength*l(h)
        # is shift-equivalent to adding +strength to target over all other states
        # (so undisplayed states do not tie with a confirmed target).
        log_evidence[target] += self.strength
        log_evidence -= log_evidence.max()
        working = softmax(np.log(np.maximum(prior, 1e-300)) + log_evidence)
        prior += self.alpha * (working - prior)
        self.working[key] = working

    def reset_session(self):
        self.fast.clear()
        self.working.clear()


TRACKERS = {"stateless": StatelessTracker, "count": PositiveCountTracker,
            "contextual": ContextualAssocTracker, "two_timescale": TwoTimescalePRDTracker}
