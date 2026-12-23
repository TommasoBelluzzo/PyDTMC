
# -*- coding: utf-8 -*-
# pylint: disable=missing-class-docstring


###########
# IMPORTS #
###########

# Standard

import concurrent.futures as _cf
import copy as _cp
import pickle as _pk
import threading as _th

# Libraries

import numpy as _np
import numpy.testing as _npt
import pytest as _pt

# Internal

# noinspection PyProtectedMember
from pydtmc._decorators import (
    aliased as _aliased,
    cached_method as _cached_method,
    cached_property as _cached_property,
    object_mark as _object_mark
)

from pydtmc.exceptions import (
    ValidationError as _ValidationError
)

from pydtmc.hidden_markov_model import (
    HiddenMarkovModel as _HiddenMarkovModel
)

from pydtmc.markov_chain import (
    MarkovChain as _MarkovChain
)


#########
# TESTS #
#########

def _assert_cached_model_copy(copy_model):

    p = [[0.7, 0.3], [0.2, 0.8]]
    e = [[1.0, 0.0], [0.0, 1.0]]

    cases = [
        (_MarkovChain(p), 'recurrence_times', 'mean', 'variance'),
        (_HiddenMarkovModel(p, e), 'entropy', 'states', 'symbols')
    ]

    lock_key = '__pydtmc_cache_lock__'

    for model, method_name, cached_argument, uncached_argument in cases:

        uncached_copy = copy_model(model)

        assert uncached_copy == model
        assert lock_key not in uncached_copy.__dict__

        expected_pi = model.pi
        property_cached_copy = copy_model(model)

        assert property_cached_copy == model
        assert property_cached_copy.__dict__[lock_key] is not model.__dict__[lock_key]
        assert 'pi' in property_cached_copy.__dict__

        _npt.assert_allclose(property_cached_copy.pi, expected_pi, rtol=1e-5, atol=1e-8)

        model_method = getattr(model, method_name)
        method_cache_key = f'__pydtmc_cached_method_{method_name}__'

        expected_cached = model_method(cached_argument)
        method_cached_copy = copy_model(model)

        assert method_cached_copy == model
        assert method_cached_copy.__dict__[lock_key] is not model.__dict__[lock_key]

        original_cache = model.__dict__[method_cache_key]
        copied_cache = method_cached_copy.__dict__[method_cache_key]

        assert copied_cache is not original_cache
        assert copied_cache.keys() == original_cache.keys()

        copied_method = getattr(method_cached_copy, method_name)

        _npt.assert_allclose(method_cached_copy.pi, expected_pi, rtol=1e-5, atol=1e-8)
        _npt.assert_allclose(copied_method(cached_argument), expected_cached)
        _npt.assert_allclose(copied_method(uncached_argument), model_method(uncached_argument))


def test_cached_method_argument_types():

    class Sample:

        def __init__(self):
            self.calls = 0

        @_cached_method
        def value(self, argument):
            self.calls += 1
            return type(argument).__name__

    sample = Sample()

    for _ in range(2):
        for item in (True, 1, 1.0, False, 0, 0.0):
            assert sample.value(item) == type(item).__name__

    assert sample.calls == 6


def test_cached_method_arguments():

    class Sample:

        def __init__(self):
            self.calls = 0

        @_cached_method
        def value(self, statistic='mean'):
            self.calls += 1
            return [statistic]

    sample = Sample()

    assert sample.value() == ['mean']

    assert sample.value('mean') == ['mean']
    assert sample.value(statistic='mean') == ['mean']
    assert sample.calls == 1

    assert sample.value('variance') == ['variance']
    assert sample.value(statistic='variance') == ['variance']
    assert sample.calls == 2


def test_cached_method_concurrence_single():

    start = _th.Event()
    release = _th.Event()

    class Sample:

        def __init__(self):
            self.calls = 0

        @_cached_method
        def value(self, statistic):
            self.calls += 1
            start.set()
            assert release.wait(timeout=5.0)
            return [statistic, 1, 2, 3]

    sample = Sample()

    with _cf.ThreadPoolExecutor(max_workers=2) as executor:

        try:
            first = executor.submit(sample.value, 'mean')
            assert start.wait(timeout=5.0)
            second = executor.submit(sample.value, 'mean')
        finally:
            release.set()

        actual1 = first.result(timeout=5.0)
        actual2 = second.result(timeout=5.0)

    assert actual1 == actual2 == ['mean', 1, 2, 3]
    assert sample.calls == 1


def test_cached_method_concurrence_multiple():

    start = _th.Barrier(2, timeout=5.0)

    class Sample:

        def __init__(self):
            self.calls = 0

        @_cached_method
        def value(self, statistic):
            self.calls += 1
            start.wait()
            return statistic

    sample1 = Sample()
    sample2 = Sample()

    with _cf.ThreadPoolExecutor(max_workers=2) as executor:

        first = executor.submit(sample1.value, 'mean')
        second = executor.submit(sample2.value, 'mean')

        actual1 = first.result(timeout=5.0)
        actual2 = second.result(timeout=5.0)

    assert actual1 == sample1.value('mean') == 'mean'
    assert actual2 == sample2.value('mean') == 'mean'

    assert sample1.calls == 1
    assert sample2.calls == 1


def test_cached_method_exception_retry():

    class Sample:

        def __init__(self):
            self.calls = 0

        @_cached_method
        def value(self, statistic):
            self.calls += 1
            if self.calls == 1:
                raise ValueError('Computation failed.')
            return statistic

    sample = Sample()

    with _pt.raises(ValueError, match='Computation failed.'):
        sample.value('mean')

    assert sample.value('mean') == 'mean'
    assert sample.value('mean') == 'mean'
    assert sample.calls == 2


def test_cached_method_mutability():

    class Sample:

        def __init__(self):
            self.calls = 0

        # noinspection PyUnusedLocal
        @_cached_method
        def value(self, statistic):  # pylint: disable=unused-argument
            self.calls += 1
            return [_np.array([1.0, 2.0, 3.0], dtype=float)]

    sample = Sample()

    actual1 = sample.value('mean')
    actual2 = sample.value('mean')

    assert actual1 is not actual2
    assert actual1[0] is not actual2[0]
    assert sample.calls == 1

    actual1[0][0] = 99.0
    actual1.append(_np.array([4.0], dtype=float))

    assert len(actual2) == 1
    _npt.assert_array_equal(actual2[0], [1.0, 2.0, 3.0])

    assert len(sample.value('mean')) == 1
    _npt.assert_array_equal(sample.value('mean')[0], [1.0, 2.0, 3.0])

    assert sample.calls == 1


def test_cached_method_uncacheable_arguments():

    class Sample:

        def __init__(self):
            self.calls = 0

        @_cached_method
        def value(self, argument):
            self.calls += 1
            return argument

    sample = Sample()
    item = [1]

    actual = sample.value(item)

    assert actual == item
    assert actual is not item

    item.append(2)

    assert sample.value(item) == [1, 2]
    assert sample.calls == 2


def test_cached_method_validation_hashable():

    p = [[0.7, 0.3], [0.2, 0.8]]
    e = [[1.0, 0.0], [0.0, 1.0]]

    mc = _MarkovChain(p)
    hmm = _HiddenMarkovModel(p, e)

    cases = [
        (mc.fundamental_cycle_profile, getattr(mc, 'fcp'), 'output_indices', {}),
        (hmm.entropy, getattr(hmm, 'h'), 'conditional', {'target': 'states'}),
        (hmm.synchronization_information, getattr(hmm, 'si'), 'extended', {})
    ]

    for method, alias, parameter, arguments in cases:

        for valid in (False, True):

            invalid_values = (int(valid), float(valid), complex(valid), _np.int64(valid), _np.bool_(valid))

            for invalid in invalid_values:
                with _pt.raises(_ValidationError, match='boolean value'):
                    method(**arguments, **{parameter: invalid})

            method(**arguments, **{parameter: valid})

            for invalid in invalid_values:
                with _pt.raises(_ValidationError, match='boolean value'):
                    alias(**arguments, **{parameter: invalid})


def test_cached_method_validation_unhashable():

    p = [[0.7, 0.3], [0.2, 0.8]]
    e = [[1.0, 0.0], [0.0, 1.0]]

    mc = _MarkovChain(p)
    hmm = _HiddenMarkovModel(p, e)

    cases = [
        (mc.absorption_times, getattr(mc, 'at'), (), 'mean'),
        (mc.fundamental_cycle_profile, getattr(mc, 'fcp'), (), False),
        (mc.recurrence_times, getattr(mc, 'rt'), (), 'mean'),
        (mc.sojourn_times, getattr(mc, 'st'), (), 'mean'),
        (hmm.entropy, getattr(hmm, 'h'), (), 'states'),
        (hmm.entropy, getattr(hmm, 'h'), ('states',), False),
        (hmm.synchronization_information, getattr(hmm, 'si'), (), False)
    ]

    for method, alias, arguments, valid in cases:

        for invalid in ([], {}, set(), _np.array([valid])):
            with _pt.raises(_ValidationError):
                method(*arguments, invalid)

        method(*arguments, valid)

        for invalid in ([], {}, set(), _np.array([valid])):
            with _pt.raises(_ValidationError):
                alias(*arguments, invalid)


def test_cached_property_concurrence_single():

    start = _th.Event()
    release = _th.Event()

    class Sample:

        def __init__(self):
            self.calls = 0

        @_cached_property
        def value(self):
            self.calls += 1
            start.set()
            assert release.wait(timeout=5.0)
            return [1, 2, 3]

    sample = Sample()

    with _cf.ThreadPoolExecutor(max_workers=2) as executor:

        try:
            first = executor.submit(lambda: sample.value)
            assert start.wait(timeout=5.0)
            second = executor.submit(lambda: sample.value)
        finally:
            release.set()

        actual1 = first.result(timeout=5.0)
        actual2 = second.result(timeout=5.0)

    assert actual1 == actual2 == [1, 2, 3]
    assert sample.calls == 1


def test_cached_property_concurrence_multiple():

    start = _th.Barrier(2, timeout=5.0)

    class Sample:

        def __init__(self):
            self.calls = 0

        @_cached_property
        def value(self):
            self.calls += 1
            start.wait()
            return 42

    sample1 = Sample()
    sample2 = Sample()

    with _cf.ThreadPoolExecutor(max_workers=2) as executor:

        first = executor.submit(lambda: sample1.value)
        second = executor.submit(lambda: sample2.value)

        actual1 = first.result(timeout=5.0)
        actual2 = second.result(timeout=5.0)

    assert actual1 == sample1.value == 42
    assert actual2 == sample2.value == 42

    assert sample1.calls == 1
    assert sample2.calls == 1


def test_cached_property_exception_retry():

    class Sample:

        def __init__(self):
            self.calls = 0

        @_cached_property
        def value(self):
            self.calls += 1
            if self.calls == 1:
                raise ValueError('Computation failed.')
            return 42

    sample = Sample()

    with _pt.raises(ValueError, match='Computation failed.'):
        _ = sample.value

    assert sample.value == 42
    assert sample.value == 42
    assert sample.calls == 2


def test_cached_property_mutability():

    class Sample:

        def __init__(self):
            self.calls = 0

        @_cached_property
        def value(self):
            self.calls += 1
            return [_np.array([1.0, 2.0, 3.0], dtype=float)]

    sample = Sample()

    actual1 = sample.value
    actual2 = sample.value

    assert actual1 is not actual2
    assert actual1[0] is not actual2[0]
    assert sample.calls == 1

    actual1[0][0] = 99.0
    actual1.append(_np.array([4.0], dtype=float))

    assert len(actual2) == 1
    _npt.assert_array_equal(actual2[0], [1.0, 2.0, 3.0])

    assert len(sample.value) == 1
    _npt.assert_array_equal(sample.value[0], [1.0, 2.0, 3.0])

    assert sample.calls == 1


def test_cached_property_nested_dependencies():

    class Sample:

        def __init__(self):
            self.calls = 0

        @_cached_property
        def first(self):
            self.calls += 1
            return 2

        @_cached_property
        def second(self):
            self.calls += 1
            return self.first * 3

    sample = Sample()

    assert sample.second == 6
    assert sample.first == 2
    assert sample.calls == 2

    assert sample.second == 6
    assert sample.calls == 2


def test_cached_property_readonly():

    class Sample:

        @_cached_property
        def value(self):
            return 42

    sample = Sample()

    with _pt.raises(AttributeError):
        sample.value = 10

    with _pt.raises(AttributeError):
        del sample.value


def test_model_serialization_deepcopy():

    _assert_cached_model_copy(_cp.deepcopy)


def test_model_serialization_pickle():

    for protocol in range(_pk.HIGHEST_PROTOCOL + 1):
        _assert_cached_model_copy(lambda model, protocol=protocol: _pk.loads(_pk.dumps(model, protocol=protocol)))


def test_object_mark_invalid():

    def check(aliases):

        class Sample:  # pylint: disable=missing-class-docstring

            @_object_mark(aliases=aliases)
            def method(self):
                return None

            # noinspection PyMethodMayBeStatic
            def existing_method(self):
                return None

        with _pt.raises(AttributeError):
            _aliased(Sample)

    check(['duplicate', 'duplicate'])
    check(['InvalidAlias'])
    check(['existing_method'])
