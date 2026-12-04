from json import loads
from pathlib import Path

import numpy as np

from pydtmc import MarkovChain


class CreditRiskModel:  # pylint: disable=missing-class-docstring

    _ratings = ['AAA', 'AA', 'A', 'BBB', 'BB', 'B', 'CCC', 'D']
    _scenarios = ['normal', 'stressed']

    def __init__(self, matrices: dict[str, list[list[float]]]):

        if set(matrices) != set(self._scenarios):
            raise ValueError('Both normal and stressed scenarios are required.')

        size = len(self._ratings)

        default_row = np.zeros(size, dtype=float)
        default_row[-1] = 1.0

        chains = {}

        for scenario in self._scenarios:

            p = np.asarray(matrices[scenario], dtype=float)

            if p.shape != (size, size):
                raise ValueError(f'Invalid transition matrix dimensions for {scenario} scenario.')

            if not np.all(np.isfinite(p) & (p >= 0.0) & (p <= 1.0)):
                raise ValueError(f'Invalid transition probabilities for {scenario} scenario.')

            if not np.allclose(np.sum(p, axis=1), 1.0, rtol=0.0, atol=1e-12):
                raise ValueError(f'Invalid transition probabilities for {scenario} scenario.')

            if not np.array_equal(p[-1], default_row):
                raise ValueError(f'Default state must be absorbing for {scenario} scenario.')

            chains[scenario] = MarkovChain(p, self._ratings)

        self._chains = chains

    @property
    def ratings(self) -> list[str]:
        return self._ratings.copy()

    @property
    def scenarios(self) -> list[str]:
        return self._scenarios.copy()

    def default_probabilities(self, scenario: str, years: int, rating: str) -> tuple[np.ndarray, np.ndarray]:

        if scenario not in self._scenarios:
            raise ValueError(f'Unknown scenario: {scenario!r}.')

        if years < 1:
            raise ValueError('The forecast horizon must be positive.')

        if rating not in self._ratings[:-1]:
            raise ValueError(f'Unknown or invalid rating: {rating!r}.')

        chain = self._chains[scenario]
        marginal = chain.first_passage_probabilities(years, rating, 'D')
        cumulative = np.cumsum(marginal)

        return cumulative, marginal

    @classmethod
    def from_json(cls, path: str | Path) -> 'CreditRiskModel':

        path = path if isinstance(path, Path) else Path(path)

        data = loads(Path(path).read_text(encoding='utf-8'))

        if (not isinstance(data, dict)) or (set(data) != {'ratings', *cls._scenarios}):
            raise ValueError('Expected JSON fields are: ratings, normal, stressed.')

        if data['ratings'] != cls._ratings:
            raise ValueError('Ratings must follow the order AAA, AA, A, BBB, BB, B, CCC, D.')

        instance = cls({scenario: data[scenario] for scenario in cls._scenarios})

        return instance

    def migration_matrix(self, scenario: str, years: int = 1) -> np.ndarray:

        if scenario not in self._scenarios:
            raise ValueError(f'Unknown scenario: {scenario!r}.')

        if years < 1:
            raise ValueError('The forecast horizon must be positive.')

        chain = self._chains[scenario]
        value = np.stack([chain.propagate(years, initial_status=rating) for rating in self._ratings])

        return value
