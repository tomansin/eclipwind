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

from .roche  import Roche
from .binary import Binary
from .lc     import LC
from . import mcmc

# Aliases en minúscula para retrocompatibilidad con antokhina88.py
roche  = Roche
binary = Binary

__all__ = ["Roche", "Binary", "LC", "roche", "binary", "mcmc"]
