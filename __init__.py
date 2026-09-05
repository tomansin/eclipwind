"""
antokhina
---------
Modelo de curva de luz para sistemas binarios con lóbulos de Roche.

Uso básico
----------
>>> from antokhina import Roche, Binary, LC

# Compatibilidad con código existente (nombres originales en minúscula)
>>> from antokhina import roche, binary
"""

from . import mcmc
from .binary import Binary
from .lc import LC
from .roche import Roche

# Aliases en minúscula para retrocompatibilidad con antokhina88.py
roche  = Roche
binary = Binary

__all__ = ["LC", "Binary", "Roche", "binary", "mcmc", "roche"]
