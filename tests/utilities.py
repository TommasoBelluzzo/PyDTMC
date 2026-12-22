# -*- coding: utf-8 -*-

__all__ = [
    'assert_stochastic_matrix',
    'evaluate',
    'hasattr_deep',
    'string_to_function'
]


###########
# IMPORTS #
###########

# Standard

import ast as _ast
import types as _tp

# Libraries

import networkx as _nx
import numpy as _np
import numpy.testing as _npt
import scipy.sparse as _spsp

try:
    import pandas as _pd
except ImportError:  # pragma: no cover
    _pd = None

# Internal

# noinspection PyProtectedMember
from pydtmc._constants import (
    FTOL as _FTOL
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


#############
# FUNCTIONS #
#############

def assert_stochastic_matrix(matrix):

    assert matrix.ndim == 2
    assert matrix.shape[0] >= 2
    assert matrix.shape[1] >= 2

    assert _np.all(_np.isfinite(matrix))
    assert _np.all((matrix >= 0.0) & (matrix <= 1.0))

    _npt.assert_allclose(_np.sum(matrix, axis=1), 1.0, rtol=0.0, atol=_FTOL)


def evaluate(value):

    if ('pd.' in value) and (_pd is None):
        skip = True
    else:

        skip = False

        value = eval(value, {
            'np': _np,
            'nx': _nx,
            'pd': _pd,
            'spsp': _spsp,
            'HiddenMarkovModel': _HiddenMarkovModel,
            'MarkovChain': _MarkovChain,
            'ValidationError': _ValidationError
        })

    return value, skip


def hasattr_deep(obj, *names):
    for name in names:

        if not hasattr(obj, name):
            return False

        obj = getattr(obj, name)

    return True


def string_to_function(source):

    ast_tree = _ast.parse(source)

    function_definitions = [node for node in ast_tree.body if isinstance(node, _ast.FunctionDef)]

    if len(function_definitions) != 1:
        raise ValueError('The source must contain exactly one function definition.')

    function_name = function_definitions[0].name
    module_object = compile(ast_tree, '<ast>', 'exec')

    code_objects = [
        code_object
        for code_object in module_object.co_consts
        if isinstance(code_object, _tp.CodeType) and code_object.co_name == function_name
    ]

    if len(code_objects) != 1:
        raise ValueError(f'Unable to compile function "{function_name}".')

    func = _tp.FunctionType(code_objects[0], {})

    return func
