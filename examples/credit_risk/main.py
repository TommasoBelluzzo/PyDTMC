from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from model import CreditRiskModel  # pylint: disable=import-error


def main() -> None:

    parser = ArgumentParser(description='Analyze credit rating migrations and default probabilities with PyDTMC.')
    parser.add_argument('--scenarios', type=Path, default=Path(__file__).with_name('scenarios.json'))
    parser.add_argument('--years', type=int, default=5, help='The forecast horizon in years.')
    parser.add_argument('--rating', default='BBB', help='The initial non-default credit rating.')
    args = parser.parse_args()

    model = CreditRiskModel.from_json(args.scenarios)
    ratings = model.ratings

    if args.years < 1:
        parser.error('years must be positive.')

    if args.rating not in ratings[:-1]:
        parser.error(f'rating must be one of: {", ".join(ratings[:-1])}.')

    rating_index = ratings.index(args.rating)
    migrations = {}
    probabilities = {}

    for scenario in model.scenarios:

        matrix = model.migration_matrix(scenario, args.years)
        cumulative, marginal = model.default_probabilities(scenario, args.years, args.rating)

        assert np.allclose(matrix.sum(axis=1), 1.0)
        assert np.isclose(cumulative[-1], matrix[rating_index, -1])

        migrations[scenario] = matrix
        probabilities[scenario] = (cumulative, marginal)

    print(f'Forecast horizon: {args.years} years')
    print(f'Initial rating: {args.rating}')
    print('')
    print('Cumulative default probability by initial rating:')
    print(f'  {"Rating":<6}{"Normal":>12}{"Stressed":>12}{"Change":>12}')

    for i, rating in enumerate(ratings[:-1]):
        normal = migrations['normal'][i, -1]
        stressed = migrations['stressed'][i, -1]
        print(f'  {rating:<6}{normal:>12.2%}{stressed:>12.2%}{100.0 * (stressed - normal):>+12.2f}')

    print('')
    print('Rating distribution at forecast horizon:')
    print(f'  {"Rating":<6}{"Normal":>12}{"Stressed":>12}')

    for i, rating in enumerate(ratings):
        normal = migrations['normal'][rating_index, i]
        stressed = migrations['stressed'][rating_index, i]
        print(f'  {rating:<6}{normal:>12.2%}{stressed:>12.2%}')

    print('')
    print('Migration outcomes at forecast horizon:')
    print(f'  {"Outcome":<9}{"Normal":>12}{"Stressed":>12}')

    for label, selection in [('Upgrade', slice(None, rating_index)), ('Unchanged', slice(rating_index, rating_index + 1)), ('Downgrade', slice(rating_index + 1, -1)), ('Default', slice(-1, None))]:
        normal = migrations['normal'][rating_index, selection].sum()
        stressed = migrations['stressed'][rating_index, selection].sum()
        print(f'  {label:<9}{normal:>12.2%}{stressed:>12.2%}')

    print('')
    print(f'Default probability term structure:')
    print(f'  {"Year":<4}{"Normal Cum.":>16}{"Normal Marg.":>16}{"Stressed Cum.":>16}{"Stressed Marg.":>16}')

    for i in range(args.years):
        nc, nm = probabilities['normal']
        sc, sm = probabilities['stressed']
        print(f'  {i + 1:<4}{nc[i]:>16.2%}{nm[i]:>16.2%}{sc[i]:>16.2%}{sm[i]:>16.2%}')


if __name__ == '__main__':
    main()
