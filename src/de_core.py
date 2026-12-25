from dataclasses import dataclass
from collections.abc import Callable, Sequence
import logging
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class DEResult:
    x: np.ndarray
    fun: float
    history: list[float]
    generation_history: list[float]
    nfev: int


class DifferentialEvolution:
    def __init__(self, bounds: Sequence[tuple[float, float]], pop_size=6,
                 F=0.6, CR=0.8, max_iter=3, seed=42):
        self.bounds = np.asarray(bounds, dtype=float)
        if (self.bounds.ndim != 2 or self.bounds.shape[1] != 2 or not len(self.bounds)
                or not np.isfinite(self.bounds).all()
                or np.any(self.bounds[:, 0] >= self.bounds[:, 1])):
            raise ValueError("bounds must be finite (min, max) pairs with min < max")
        if not isinstance(pop_size, int) or pop_size < 4:
            raise ValueError("pop_size must be an integer >= 4")
        if not isinstance(max_iter, int) or max_iter < 0:
            raise ValueError("max_iter must be a nonnegative integer")
        if not 0 < F <= 2 or not 0 <= CR <= 1:
            raise ValueError("require 0 < F <= 2 and 0 <= CR <= 1")
        self.pop_size, self.F, self.CR = pop_size, F, CR
        self.max_iter, self.seed = max_iter, seed

    def fit(self, objective_fn: Callable[[np.ndarray], float]) -> DEResult:
        rng = np.random.default_rng(self.seed)
        lower, upper = self.bounds.T
        population = rng.uniform(lower, upper, (self.pop_size, len(lower)))
        history, generations = [], []

        def evaluate(vector):
            value = float(objective_fn(vector.copy()))
            if not np.isfinite(value):
                raise ValueError("objective must return a finite scalar")
            history.append(min(value, history[-1]) if history else value)
            return value

        scores = np.array([evaluate(x) for x in population])
        generations.append(float(scores.min()))
        for generation in range(self.max_iter):
            parents, parent_scores = population.copy(), scores.copy()
            for i in range(self.pop_size):
                pool = np.delete(np.arange(self.pop_size), i)
                a, b, c = rng.choice(pool, 3, replace=False)
                mutant = np.clip(parents[a] + self.F * (parents[b] - parents[c]), lower, upper)
                mask = rng.random(len(lower)) < self.CR
                mask[rng.integers(len(lower))] = True
                trial = np.where(mask, mutant, parents[i])
                score = evaluate(trial)
                if score <= parent_scores[i]:
                    population[i], scores[i] = trial, score
            generations.append(float(scores.min()))
            logger.info("DE generation %d/%d; best objective %.6f; evaluations %d",
                        generation + 1, self.max_iter, scores.min(), len(history))
        best = int(scores.argmin())
        return DEResult(population[best].copy(), float(scores[best]), history,
                        generations, len(history))
