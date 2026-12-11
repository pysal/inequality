"""
:mod:`inequality` --- Spatial Inequality Analysis
=================================================

"""

import contextlib
from importlib.metadata import PackageNotFoundError, version

from . import atkinson, gini, palma, pen, polarization, schutz, theil, wolfson
from .atkinson import Atkinson
from .gini import Gini, Gini_Spatial, GiniBounds
from .polarization import S
from .schutz import Schutz
from .theil import Theil, TheilD, TheilDSim

__all__ = [
    # submodules
    "atkinson",
    "gini",
    "palma",
    "pen",
    "polarization",
    "schutz",
    "theil",
    "wolfson",
    # measure classes (GL#38)
    "Atkinson",
    "Gini",
    "GiniBounds",
    "Gini_Spatial",
    "S",
    "Schutz",
    "Theil",
    "TheilD",
    "TheilDSim",
]

with contextlib.suppress(PackageNotFoundError):
    __version__ = version("inequality")
