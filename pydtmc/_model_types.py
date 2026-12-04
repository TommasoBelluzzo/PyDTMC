# -*- coding: utf-8 -*-

from __future__ import annotations

__all__ = [
    'thmm', 'ohmm',
    'thmms', 'ohmms',
    'tmc', 'omc',
    'tmcs', 'omcs',
    'tmdl', 'omdl',
    'tmdls', 'omdls',
    'tlist_hmm', 'olist_hmm',
    'tlist_mc', 'olist_mc',
    'tlist_mdl', 'olist_mdl'
]


###########
# IMPORTS #
###########

# Standard

import typing as _tp

# Internal

from .hidden_markov_model import HiddenMarkovModel
from .markov_chain import MarkovChain


#########
# TYPES #
#########

thmm: _tp.TypeAlias = HiddenMarkovModel
tmc: _tp.TypeAlias = MarkovChain

ohmm = _tp.Optional[thmm]
omc = _tp.Optional[tmc]

tmdl = _tp.Union[thmm, tmc]
omdl = _tp.Optional[tmdl]

tlist_hmm = _tp.List[thmm]
olist_hmm = _tp.Optional[tlist_hmm]

tlist_mc = _tp.List[tmc]
olist_mc = _tp.Optional[tlist_mc]

tlist_mdl = _tp.List[tmdl]
olist_mdl = _tp.Optional[tlist_mdl]

thmms = _tp.Union[thmm, tlist_hmm]
ohmms = _tp.Optional[thmms]

tmcs = _tp.Union[tmc, tlist_mc]
omcs = _tp.Optional[tmcs]

tmdls = _tp.Union[tmdl, tlist_mdl]
omdls = _tp.Optional[tmdls]
