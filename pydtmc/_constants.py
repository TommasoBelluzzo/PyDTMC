# -*- coding: utf-8 -*-

__all__ = [
    'EPS',
    'TINY',
    'ETOL',
    'FTOL'
]


###########
# IMPORTS #
###########

# Libraries

import numpy as _np


#############
# VARIABLES #
#############

_FINFO = _np.finfo(_np.float64)

EPS = _FINFO.eps  # pylint: disable=no-member
TINY = _FINFO.tiny  # pylint: disable=no-member

ETOL = float(_np.sqrt(EPS))
FTOL = 100.0 * float(EPS)
