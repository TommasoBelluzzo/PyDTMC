# -*- coding: utf-8 -*-

from __future__ import annotations


###########
# IMPORTS #
###########

# Standard

import typing as _tp

# Internal

# noinspection PyProtectedMember
from pydtmc._analysis import (
    hmm_mutual_information as _hmm_mutual_information,
    mc_committor_probabilities as _mc_committor_probabilities
)

# noinspection PyProtectedMember
from pydtmc._custom_types import (
    ohmm as _ohmm,
    omc as _omc,
    thmm as _thmm,
    tlist_mdl as _tlist_mdl,
    tmc as _tmc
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

def test_forward_references_mandatory():

    # noinspection PyUnusedLocal
    def _test(mc: _tmc, hmm: _thmm) -> _tlist_mdl:  # pylint: disable=unused-argument
        pass

    hints = _tp.get_type_hints(_test)

    assert hints['mc'] is _MarkovChain
    assert hints['hmm'] is _HiddenMarkovModel
    assert hints['return'] == _tp.List[_tp.Union[_HiddenMarkovModel, _MarkovChain]]


def test_forward_references_optional():

    # noinspection PyUnusedLocal
    def _test(mc: _omc, hmm: _ohmm):  # pylint: disable=unused-argument
        pass

    hints = _tp.get_type_hints(_test)

    assert hints['mc'] == _tp.Optional[_MarkovChain]
    assert hints['hmm'] == _tp.Optional[_HiddenMarkovModel]


def test_type_hints():

    hints = _tp.get_type_hints(_hmm_mutual_information)
    assert hints['hmm'] is _HiddenMarkovModel

    hints = _tp.get_type_hints(_HiddenMarkovModel.from_dictionary)
    assert hints['return'] is _HiddenMarkovModel

    hints = _tp.get_type_hints(_mc_committor_probabilities)
    assert hints['mc'] is _MarkovChain

    hints = _tp.get_type_hints(_MarkovChain.urn_model)
    assert hints['return'] is _MarkovChain
