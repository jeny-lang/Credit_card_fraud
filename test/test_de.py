import numpy as np
import pytest
from src.de_core import DifferentialEvolution


def test_sphere_converges_with_correct_budget_and_bounds():
    points = []

    def sphere(x):
        points.append(x.copy())
        return np.dot(x, x)

    result = DifferentialEvolution([(-5, 5)] * 3, pop_size=12, max_iter=70).fit(sphere)
    assert result.fun < 1e-5
    assert result.nfev == 12 * 71 == len(points) == len(result.history)
    assert len(result.generation_history) == 71
    assert np.all(np.abs(points) <= 5)
    assert np.all(np.diff(result.history) <= 0)
    assert result.fun == pytest.approx(np.dot(result.x, result.x))


def test_reproducibility_even_when_reusing_optimizer():
    de = DifferentialEvolution([(-3, 3)] * 2)
    a = de.fit(lambda x: x @ x)
    b = de.fit(lambda x: x @ x)
    np.testing.assert_array_equal(a.x, b.x)
    assert a.history == b.history


def test_forced_crossover_at_zero_cr():
    points = []
    DifferentialEvolution([(-50, 50)] * 4, pop_size=4, max_iter=1, CR=0).fit(
        lambda x: points.append(x.copy()) or float(x @ x))
    for parent, trial in zip(points[:4], points[4:]):
        assert np.count_nonzero(parent != trial) == 1


@pytest.mark.parametrize("kwargs", [{"pop_size": 3}, {"F": 0}, {"CR": 2}, {"max_iter": -1}])
def test_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        DifferentialEvolution([(-1, 1)], **kwargs)


@pytest.mark.parametrize("bounds", [[], [(2, 1)], [(1, np.inf)], [1, 2]])
def test_invalid_bounds(bounds):
    with pytest.raises(ValueError):
        DifferentialEvolution(bounds)


def test_nonfinite_objective_rejected():
    with pytest.raises(ValueError):
        DifferentialEvolution([(-1, 1)]).fit(lambda x: np.nan)


def test_initial_population_only():
    r = DifferentialEvolution([(-1, 1)], pop_size=4, max_iter=0).fit(lambda x: x[0] ** 2)
    assert r.nfev == 4
    assert len(r.generation_history) == 1
