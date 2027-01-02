# -*- coding: utf-8 -*-

from __future__ import annotations

__all__ = [
    # Base Types
    'tany',
    'obool', 'ofloat', 'oint', 'ostr',
    'tcmap', 'ocmap',
    'tdtype', 'odtype',
    'texc', 'oexc',
    'tgraph', 'ograph',
    'tgraphs', 'ographs',
    'titer', 'oiter',
    'tpath', 'opath',
    'tplot', 'oplot',
    'trand', 'orand',
    'tstack', 'ostack',
    # Numeric Types
    'tarray', 'oarray',
    'tnum', 'onum',
    'tvec', 'ovec',
    'tmat', 'omat',
    # Library Types
    'thmm', 'ohmm',
    'thmms', 'ohmms',
    'tmc', 'omc',
    'tmcs', 'omcs',
    'tmdl', 'omdl',
    'tmdls', 'omdls',
    'tlist_hmm', 'olist_hmm',
    'tlist_mc', 'olist_mc',
    'tlist_mdl', 'olist_mdl',
    # Lists
    'tlist_any', 'olist_any',
    'tlist_array', 'olist_array',
    'tlist_cal', 'olist_cal',
    'tlist_float', 'olist_float',
    'tlist_int', 'olist_int',
    'tlist_str', 'olist_str',
    # Lists of Lists
    'tlists_any', 'olists_any',
    'tlists_array', 'olists_array',
    'tlists_cal', 'olists_cal',
    'tlists_float', 'olists_float',
    'tlists_int', 'olists_int',
    'tlists_str', 'olists_str',
    # Pairs
    'tpair_array', 'opair_array',
    'tpair_bool', 'opair_bool',
    'tpair_float', 'opair_float',
    'tpair_int', 'opair_int',
    'tpair_str', 'opair_str',
    # Tuples
    'ttup_any', 'otup_any',
    'ttup_array', 'otup_array',
    'ttup_bool', 'otup_bool',
    'ttup_float', 'otup_float',
    'ttup_int', 'otup_int',
    'ttup_str', 'otup_str',
    # Compound Types - Generic
    'tbndval', 'obndval',
    'tbndvals', 'obndvals',
    'tcache', 'ocache',
    'tfile', 'ofile',
    'tgdict', 'ogdict',
    'tidx', 'oidx',
    'tival', 'oival',
    'tlim_float', 'olim_float',
    'tlim_int', 'olim_int',
    'tlim_num', 'olim_num',
    'trfunc', 'orfunc',
    'trfunc_f', 'orfunc_f',
    'tsfunc', 'osfunc',
    # Compound Types - Specific
    'tass_cp', 'oass_cp',
    'tass_cnt', 'oass_cnt',
    'tass_msc', 'oass_msc',
    'tass_stat', 'oass_stat',
    'tbcond', 'obcond',
    'thmm_dec', 'ohmm_dec',
    'thmm_gen', 'ohmm_gen',
    'thmm_gen_x', 'ohmm_gen_x',
    'thmm_pred', 'ohmm_pred',
    'thmm_seq', 'ohmm_seq',
    'thmm_seq_f', 'ohmm_seq_f',
    'thmm_step', 'ohmm_step',
    'tmc_gen', 'omc_gen',
    'tmc_gen_x', 'omc_gen_x',
    'tmps_stats', 'omps_stats',
    'tmsdec', 'omsdec',
    'tmsdec_int', 'omsdec_int',
    'tmsdec_str', 'omsdec_str',
    'tobs', 'oobs',
    'tobsv', 'oobsv',
    'tpart', 'opart',
    'tparts', 'oparts',
    'tparts_int', 'oparts_int',
    'tparts_str', 'oparts_str',
    'tpprobs', 'opprobs',
    'tredists', 'oredists',
    'tseq', 'oseq',
    'tseqs', 'oseqs',
    'tseqs_f', 'oseqs_f',
    'tstate', 'ostate',
    'tstates', 'ostates',
    'tstatus', 'ostatus',
    'ttfunc', 'otfunc',
    'ttimes_in', 'otimes_in',
    'ttimes_out', 'otimes_out',
    'twgts', 'owgts',
    # Compound Types - Nested
    'tmdl_dict', 'omdl_dict',
    'tmdl_dict_f', 'omdl_dict_f',
    'thmm_dict', 'ohmm_dict',
    'thmm_dict_f', 'ohmm_dict_f',
    'tmc_dict', 'omc_dict',
    'tmc_dict_f', 'omc_dict_f',
    'tfcprof', 'ofcprof',
    'trpaths', 'orpaths',
    'trpaths_str', 'orpaths_str'
]


###########
# IMPORTS #
###########

# Standard

import inspect as _ins
import pathlib as _pl
import typing as _tp

# Libraries

import matplotlib.colors as _mplcr
import matplotlib.pyplot as _mplp
import networkx as _nx
import numpy as _np
import numpy.random as _npr
import numpy.typing as _npt
import scipy.sparse as _spsp

try:
    import pandas as _pd
except ImportError:
    _pd = None


#########
# TYPES #
#########

# BASE TYPES

tany = _tp.Any

obool = _tp.Optional[bool]
ofloat = _tp.Optional[float]
oint = _tp.Optional[int]
ostr = _tp.Optional[str]

tcmap = _mplcr.LinearSegmentedColormap
ocmap = _tp.Optional[tcmap]

tdtype = _npt.DTypeLike
odtype = _tp.Optional[tdtype]

texc = Exception
oexc = _tp.Optional[texc]

tgraph: _tp.TypeAlias = _nx.DiGraph
ograph: _tp.TypeAlias = _tp.Optional[tgraph]

tgraphs: _tp.TypeAlias = _tp.Union[tgraph, _nx.MultiDiGraph]
ographs: _tp.TypeAlias = _tp.Optional[tgraphs]

titer = _tp.Iterator
oiter = _tp.Optional[titer]

tpath = _tp.Union[str, _pl.Path]
opath = _tp.Optional[tpath]

tplot = _tp.Tuple[_mplp.Figure, _tp.Union[_mplp.Axes, _tp.List[_mplp.Axes]]]
oplot = _tp.Optional[tplot]

trand = _npr.RandomState  # pylint: disable=no-member
orand = _tp.Optional[trand]

tstack = _tp.List[_ins.FrameInfo]
ostack = _tp.Optional[tstack]

# NUMERIC TYPES

tarray = _np.ndarray
oarray = _tp.Optional[tarray]

tnum = _tp.Union[float, int]
onum = _tp.Optional[tnum]

if _tp.TYPE_CHECKING or (_pd is not None):
    tvec = _tp.Union[_tp.List[tnum], tarray, _pd.Series]
    tmat = _tp.Union[_tp.List[_tp.List[tnum]], tarray, _spsp.spmatrix, _pd.DataFrame]
else:
    tvec = _tp.Union[_tp.List[tnum], tarray]
    tmat = _tp.Union[_tp.List[_tp.List[tnum]], tarray, _spsp.spmatrix]

ovec = _tp.Optional[tvec]
omat = _tp.Optional[tmat]

# LIBRARY TYPES

if _tp.TYPE_CHECKING:

    from ._model_types import (
        thmm, ohmm,
        thmms, ohmms,
        tmc, omc,
        tmcs, omcs,
        tmdl, omdl,
        tmdls, omdls,
        tlist_hmm, olist_hmm,
        tlist_mc, olist_mc,
        tlist_mdl, olist_mdl
    )

# LISTS

tlist_any = _tp.List[tany]
olist_any = _tp.Optional[tlist_any]

tlist_array = _tp.List[tarray]
olist_array = _tp.Optional[tlist_array]

tlist_cal = _tp.List[_tp.Callable[..., _tp.Any]]
olist_cal = _tp.Optional[tlist_cal]

tlist_float = _tp.List[float]
olist_float = _tp.Optional[tlist_float]

tlist_int = _tp.List[int]
olist_int = _tp.Optional[tlist_int]

tlist_str = _tp.List[str]
olist_str = _tp.Optional[tlist_str]

# LISTS OF LISTS

tlists_any = _tp.List[tlist_any]
olists_any = _tp.Optional[tlists_any]

tlists_array = _tp.List[tlist_array]
olists_array = _tp.Optional[tlists_array]

tlists_cal = _tp.List[tlist_cal]
olists_cal = _tp.Optional[tlists_cal]

tlists_float = _tp.List[tlist_float]
olists_float = _tp.Optional[tlists_float]

tlists_int = _tp.List[tlist_int]
olists_int = _tp.Optional[tlists_int]

tlists_str = _tp.List[tlist_str]
olists_str = _tp.Optional[tlists_str]

# PAIRS

tpair_array = _tp.Tuple[tarray, tarray]
opair_array = _tp.Optional[tpair_array]

tpair_bool = _tp.Tuple[bool, bool]
opair_bool = _tp.Optional[tpair_bool]

tpair_float = _tp.Tuple[float, float]
opair_float = _tp.Optional[tpair_float]

tpair_int = _tp.Tuple[int, int]
opair_int = _tp.Optional[tpair_int]

tpair_str = _tp.Tuple[str, str]
opair_str = _tp.Optional[tpair_str]

# TUPLES

ttup_any = _tp.Tuple[tany, ...]
otup_any = _tp.Optional[ttup_any]

ttup_array = _tp.Tuple[tarray, ...]
otup_array = _tp.Optional[ttup_array]

ttup_bool = _tp.Tuple[bool, ...]
otup_bool = _tp.Optional[ttup_bool]

ttup_float = _tp.Tuple[float, ...]
otup_float = _tp.Optional[ttup_float]

ttup_int = _tp.Tuple[int, ...]
otup_int = _tp.Optional[ttup_int]

ttup_str = _tp.Tuple[str, ...]
otup_str = _tp.Optional[ttup_str]

# COMPOUND TYPES - GENERIC

tbndval = _tp.Tuple[float, tpair_float]
obndval = _tp.Optional[tbndval]

tbndvals = _tp.List[tbndval]
obndvals = _tp.Optional[tbndvals]

tcache = _tp.Dict[str, tany]
ocache = _tp.Optional[tcache]

tfile = _tp.Tuple[_pl.Path, str]
ofile = _tp.Optional[tfile]

tgdict = _tp.Dict[tany, tany]
ogdict = _tp.Optional[tgdict]

tidx = _tp.Union[tarray, tlist_int]
oidx = _tp.Optional[tidx]

tival = _tp.Tuple[tnum, tnum]
oival = _tp.Optional[tival]

tlim_float = _tp.Tuple[float, bool]
olim_float = _tp.Optional[tlim_float]

tlim_int = _tp.Tuple[int, bool]
olim_int = _tp.Optional[tlim_int]

tlim_num = _tp.Tuple[tnum, bool]
olim_num = _tp.Optional[tlim_num]

trfunc = _tp.Callable[..., _tp.Any]
orfunc = _tp.Optional[trfunc]

trfunc_f = _tp.Union[trfunc, str]
orfunc_f = _tp.Optional[trfunc_f]

tsfunc = _tp.Callable[[str], tany]
osfunc = _tp.Optional[tsfunc]

# COMPOUND TYPES - SPECIFIC

tass_stat = _tp.Tuple[obool, float, _tp.Dict[str, tany]]
oass_stat = _tp.Optional[tass_stat]

tass_cp = _tp.Tuple[oint, float, float]
oass_cp = _tp.Optional[tass_cp]

tass_cnt = _tp.Tuple[int, _tp.Dict[int, float]]
oass_cnt = _tp.Optional[tass_cnt]

tass_msc = _tp.Dict[int, tass_stat]
oass_msc = _tp.Optional[tass_msc]

tbcond = _tp.Union[tnum, str]
obcond = _tp.Optional[tbcond]

thmm_dec = _tp.Tuple[float, tarray, oarray, tarray, tarray, oarray]
ohmm_dec = _tp.Optional[thmm_dec]

thmm_gen = _tp.Tuple[tarray, tarray]
ohmm_gen = _tp.Optional[thmm_gen]

thmm_gen_x = _tp.Tuple[tarray, tarray, tlist_str, tlist_str]
ohmm_gen_x = _tp.Optional[thmm_gen_x]

thmm_pred = _tp.Tuple[float, _tp.Union[tlist_int, tlist_str]]
ohmm_pred = _tp.Optional[thmm_pred]

thmm_seq = _tp.Tuple[tlist_int, tlist_int]
ohmm_seq = _tp.Optional[thmm_seq]

thmm_seq_f = _tp.Union[thmm_seq, _tp.Tuple[tlist_str, tlist_str]]
ohmm_seq_f = _tp.Optional[thmm_seq_f]

thmm_step = _tp.Union[int, str, tpair_int, tpair_str]
ohmm_step = _tp.Optional[thmm_step]

tmc_gen = tarray
omc_gen = _tp.Optional[tmc_gen]

tmc_gen_x = _tp.Tuple[tarray, tlist_str]
omc_gen_x = _tp.Optional[tmc_gen_x]

tmps_stats = _tp.Dict[str, float | int | tarray]
omps_stats = _tp.Optional[tmps_stats]

tmsdec = _tp.Tuple[tarray, _tp.Union[tlists_int, tlists_str]]
omsdec = _tp.Optional[tmsdec]

tmsdec_int = _tp.Tuple[tarray, tlists_int]
omsdec_int = _tp.Optional[tmsdec_int]

tmsdec_str = _tp.Tuple[tarray, tlists_str]
omsdec_str = _tp.Optional[tmsdec_str]

tobs = _tp.Union[str, tmat]
oobs = _tp.Optional[tobs]

tobsv = _tp.Union[str, tarray]
oobsv = _tp.Optional[tobsv]

tpart = _tp.Union[tlists_int, tlists_str]
opart = _tp.Optional[tpart]

tparts = _tp.List[tpart]
oparts = _tp.Optional[tparts]

tparts_int = _tp.List[tlists_int]
oparts_int = _tp.Optional[tparts_int]

tparts_str = _tp.List[tlists_str]
oparts_str = _tp.Optional[tparts_str]

tpprobs = _tp.Dict[str, float]
opprobs = _tp.Optional[tpprobs]

tredists = _tp.Union[tarray, tlist_array]
oredists = _tp.Optional[tredists]

tseq = _tp.Union[tlist_int, tlist_str]
oseq = _tp.Optional[tseq]

tseqs = _tp.Union[tlists_int, tlists_str, _tp.List[tseq]]
oseqs = _tp.Optional[tseqs]

tseqs_f = _tp.Union[tseq, tseqs]
oseqs_f = _tp.Optional[tseqs_f]

tstate = _tp.Union[int, str]
ostate = _tp.Optional[tstate]

tstates = _tp.Union[tstate, tlist_int, tlist_str]
ostates = _tp.Optional[tstates]

tstatus = _tp.Union[tstate, tvec]
ostatus = _tp.Optional[tstatus]

ttfunc = _tp.Callable[[int, float, int, float], tnum]
otfunc = _tp.Optional[ttfunc]

ttimes_in = _tp.Union[int, tlist_int]
otimes_in = _tp.Optional[ttimes_in]

ttimes_out = _tp.Tuple[tarray, oarray]
otimes_out = _tp.Optional[ttimes_out]

twgts = _tp.Union[tnum, tvec]
owgts = _tp.Optional[twgts]

# COMPOUND TYPES - NESTED

_mdk = _tp.TypeVar('_mdk', tpair_str, _tp.Tuple[str, str, str])

tmdl_dict = _tp.Dict[_mdk, float]
omdl_dict = _tp.Optional[tmdl_dict]
tmdl_dict_f = _tp.Dict[_mdk, tnum]
omdl_dict_f = _tp.Optional[tmdl_dict_f]

thmm_dict = tmdl_dict[_tp.Tuple[str, str, str]]
ohmm_dict = _tp.Optional[thmm_dict]
thmm_dict_f = tmdl_dict_f[_tp.Tuple[str, str, str]]
ohmm_dict_f = _tp.Optional[thmm_dict_f]

tmc_dict = tmdl_dict[tpair_str]
omc_dict = _tp.Optional[tmc_dict]
tmc_dict_f = tmdl_dict_f[tpair_str]
omc_dict_f = _tp.Optional[tmc_dict_f]

_fck = _tp.TypeVar('_fck', ttup_int, ttup_str)
_fc_prof = _tp.Tuple[_tp.Dict[_fck, float], _tp.List[_tp.Dict[_fck, float]]]

tfcprof = _tp.Union[_fc_prof[ttup_int], _fc_prof[ttup_str]]
ofcprof = _tp.Optional[tfcprof]

_rpk = _tp.TypeVar('_rpk', ttup_int, ttup_str)
_rpaths = _tp.List[_tp.Tuple[_rpk, float]]

trpaths = _tp.Union[_rpaths[ttup_int], _rpaths[ttup_str]]
orpaths = _tp.Optional[trpaths]
trpaths_str = _rpaths[ttup_str]
orpaths_str = _tp.Optional[trpaths_str]


#############
# FUNCTIONS #
#############

def initialize_library_types():

    from . import _model_types

    globals().update({
        name: getattr(_model_types, name)
        for name in _model_types.__all__
    })
