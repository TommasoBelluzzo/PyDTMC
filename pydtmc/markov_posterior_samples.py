# -*- coding: utf-8 -*-

from __future__ import annotations

__all__ = [
    'MarkovPosteriorSamples'
]


###########
# IMPORTS #
###########

# Standard

import inspect as _ins
import typing as _tp

# Libraries

import numpy as _np

# Internal

from . import _custom_types as _ct
from . import _utilities as _u
from . import _validation as _v

from .hidden_markov_model import (
    HiddenMarkovModel as _HiddenMarkovModel
)

from .markov_chain import (
    MarkovChain as _MarkovChain
)


#########
# TYPES #
#########

_TModel = _tp.TypeVar('_TModel', _MarkovChain, _HiddenMarkovModel)


###########
# CLASSES #
###########

class MarkovPosteriorSamples(_tp.Generic[_TModel]):

    r"""
    Represents an ordered collection of posterior samples of a Markov chain or a hidden Markov model.

    | **Notes:**

    - Instances are created by static factory methods, not by direct construction.
    - Samples retain their original order, including repeated models.
    - All samples share the same model type and the same state names in the same order.
    - For hidden Markov models, the emitted-symbol names also match in the same order.
    - Matching hidden-state names does not resolve label switching across samples.
    """

    __samples: _tp.Tuple[_TModel, ...]

    def __new__(cls) -> MarkovPosteriorSamples[_TModel]:

        raise TypeError('MarkovPosteriorSamples must be instantiated through a static factory method.')

    @staticmethod
    def __create(samples: _tp.List[_TModel]) -> MarkovPosteriorSamples[_TModel]:

        """
        Stores the non-empty list of models produced by a sampling method.
        """

        posterior: MarkovPosteriorSamples[_TModel] = object.__new__(MarkovPosteriorSamples)
        posterior.__samples = tuple(samples)

        return posterior

    def __len__(self) -> int:

        """
        Returns the number of samples, including repeated models.
        """

        return len(self.__samples)

    def __iter__(self) -> _ct.titer[_TModel]:

        """
        Returns an iterator over the sampled models in their original order.
        """

        return iter(self.__samples)

    @_tp.overload
    def __getitem__(self, index: int) -> _TModel:
        ...

    @_tp.overload
    def __getitem__(self, index: slice) -> _tp.Tuple[_TModel, ...]:
        ...

    def __getitem__(self, index: _tp.Union[int, slice]) -> _tp.Union[_TModel, _tp.Tuple[_TModel, ...]]:

        """
        Returns the sampled model at the given index or a tuple of sampled models for a slice.

        :param index: the zero-based index or slice of the samples. Negative indices count from the end.
        :raises IndexError: if an integer index is out of range.
        """

        return self.__samples[index]

    @property
    def available_quantities(self) -> _ct.ttup_str:

        """
        A property representing the quantities supported for the sampled model type.

        | **Notes:**

        - For Markov chains, the quantities are **p** (transition matrix) and **pi** (stationary distributions).
        - For hidden Markov models, the quantities are **p** (hidden-state transition matrix), **e** (emission matrix) and **pi** (stationary distributions of the hidden-state chain).
        - The property returns the names of the quantities without evaluating them.
        """

        return ('p', 'pi') if self.model_type == 'mc' else ('p', 'e', 'pi')

    @property
    def model_type(self) -> str:

        """
        A property representing the type of the sampled models: **mc** for Markov chains or **hmm** for hidden Markov models.
        """

        return 'mc' if isinstance(self.__samples[0], _MarkovChain) else 'hmm'

    @property
    def samples(self) -> _tp.Tuple[_TModel, ...]:

        """
        A property representing the sampled models as a tuple in their original order.
        """

        return self.__samples

    def statistics(self, quantity: str, confidence: float = 0.95, non_unique: str = 'average', initial_status: _ct.ostatus = None) -> _ct.tmps_stats:

        r"""
        | The method computes element-wise posterior statistics for the specified quantity.

        | **Notes:**

        - Each retained sample contributes one matrix or vector. The statistics are computed across samples, not from the mean model.
        - For **pi**, a unique stationary distribution is used directly, even for a reducible chain with one recurrent class.
        - With **average**, a sample with multiple stationary distributions contributes :math:`\mu \Pi`, where :math:`\mu` is the initial distribution and :math:`\Pi` is the Cesàro limit matrix of the sampled chain.
        - Each recurrent class is weighted by the probability of eventually entering it from :math:`\mu`. A uniform initial distribution assigns equal weight to starting states, not necessarily to recurrent classes.
        - With **exclude**, the statistics describe only samples with a unique stationary distribution.
        - For hidden Markov models, **pi** and **initial_status** refer to the hidden states. The initial distribution used here is independent of the one used for inference.
        - Hidden-state labels are used as given. Label switching across samples can make element-wise summaries misleading.

        :param quantity:
         - **p** for the transition matrix;
         - **e** for the emission matrix (*hidden Markov models only*);
         - **pi** for the stationary distribution.
        :param confidence: the probability mass of the equal-tailed credible interval, strictly between 0 and 1.
        :param non_unique: the treatment of samples with multiple stationary distributions (*only affects* **pi**):
         - **average** (*default*) to combine the distributions within each sample;
         - **raise** to raise an exception at the first such sample;
         - **exclude** to omit such samples.
        :param initial_status: a state name, a zero-based state index or an initial probability vector for **pi** with **average** (*uniform if omitted*). It must be omitted otherwise.
        :returns: a dictionary with the following keys (the statistics have the shape of the selected matrix or, for **pi**, one entry per state):
         - **mean**, **std** and **median**: the mean, population standard deviation and median;
         - **lower** and **upper**: the credible interval bounds, obtained by linear interpolation of the empirical quantiles;
         - **n_used** and **n_excluded**: the numbers of retained and excluded samples.
        :raises ValidationError: if any input argument is not compliant.
        :raises ValueError: if **raise** encounters a non-unique stationary distribution or **exclude** leaves no samples.
        """

        try:

            quantity = _v.validate_enumerator(quantity, list(self.available_quantities))
            confidence = _v.validate_float(confidence, lower_limit=(0.0, False), upper_limit=(1.0, False))
            non_unique = _v.validate_enumerator(non_unique, ['average', 'raise', 'exclude'])

            if quantity == 'pi' and non_unique == 'average':
                initial_status = _v.validate_status(initial_status, self.__samples[0].states, True)
            else:
                initial_status = _v.validate_none(initial_status)

        except Exception as ex:
            raise _u.create_validation_error(ex, _ins.trace()) from None

        values: _ct.tlist_array = []

        for i, sample in enumerate(self.__samples):

            if quantity == 'p':
                values.append(sample.p)
            elif quantity == 'e':
                values.append(_tp.cast(_HiddenMarkovModel, sample).e)
            else:

                mc = sample if isinstance(sample, _MarkovChain) else _MarkovChain(sample.p, sample.states)
                pi = mc.pi

                if len(pi) == 1:
                    values.append(pi[0])
                elif non_unique == 'average':
                    values.append(_tp.cast(_ct.tarray, initial_status) @ mc.limit_matrix)
                elif non_unique == 'raise':
                    raise ValueError(f'The sample at index {i:d} has multiple stationary distributions.')

        if not values:
            raise ValueError('No samples remain after excluding those with multiple stationary distributions.')

        n_excluded = len(self) - len(values)

        samples = _np.stack(values, axis=0)
        tail = (1.0 - confidence) / 2.0
        lower, median, upper = _np.quantile(samples, [tail, 0.5, 1.0 - tail], axis=0)

        return {
            'mean': _np.mean(samples, axis=0),
            'std': _np.std(samples, axis=0, ddof=0),
            'median': median,
            'lower': lower,
            'upper': upper,
            'n_used': len(values),
            'n_excluded': n_excluded
        }
