"""Request-local MUSE target sampling. No state is shared between conversations."""
import numpy as np


class Sampler:
    def __init__(self, settings, prompt):
        self.cfg = settings
        self.rng = np.random.default_rng(None if settings.seed == -1 else settings.seed)
        self.history = list(prompt)

    def __call__(self, scores):
        s = self.cfg
        x = np.asarray(scores, dtype=np.float64).copy()
        if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
            raise ValueError("Invalid target logits")
        if s.penalty_last_n and (s.repeat_penalty != 1 or s.frequency_penalty or s.presence_penalty):
            ids = self.history if s.penalty_last_n == -1 else self.history[-s.penalty_last_n:]
            if ids:
                ix, counts = np.unique(ids, return_counts=True)
                v = x[ix]
                x[ix] = np.where(v > 0, v / s.repeat_penalty, v * s.repeat_penalty)
                x[ix] -= counts * s.frequency_penalty + s.presence_penalty
        if not s.temperature:
            token = int(x.argmax())
        else:
            k = min(s.top_k or 64, 64, len(x))
            # Stable tie breaking at the boundary, with at most 64 candidates.
            cutoff = np.partition(x, len(x) - k)[len(x) - k]
            ix = np.flatnonzero(x > cutoff)
            ix = np.concatenate((ix, np.flatnonzero(x == cutoff)[:k-len(ix)]))
            ix = ix[np.argsort(-x[ix], kind="stable")]
            with np.errstate(over="ignore"):
                weights = np.exp((x[ix] - x[ix[0]]) / s.temperature)
            weights[weights < s.min_p] = 0
            if s.top_p < 1:
                end = np.searchsorted(weights.cumsum(), s.top_p * weights.sum()) + 1
                weights[end:] = 0
            token = int(self.rng.choice(ix, p=weights / weights.sum()))
        self.history.append(token)
        return token
