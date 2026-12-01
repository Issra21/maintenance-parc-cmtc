"""Journal de pannes : contrat de données entre la simulation et l'estimation.

Un journal décrit une trajectoire observée sur [0, T] :
  - k0    : nombre de machines en panne à l'instant 0 ;
  - temps : dates croissantes des événements, dans ]0, T] ;
  - sens  : +1 pour une panne, -1 pour une fin de réparation.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class Journal:
    N: int
    c: int
    T: float
    k0: int
    temps: np.ndarray
    sens: np.ndarray

    def __post_init__(self):
        self.temps = np.asarray(self.temps, dtype=float)
        self.sens = np.asarray(self.sens, dtype=int)
        if self.temps.shape != self.sens.shape:
            raise ValueError("temps et sens doivent avoir la même longueur")
        if len(self.temps) and (np.any(np.diff(self.temps) < 0)
                                or self.temps[0] <= 0 or self.temps[-1] > self.T):
            raise ValueError("dates : croissantes, dans ]0, T]")
        if not np.all(np.isin(self.sens, (-1, 1))):
            raise ValueError("sens : +1 (panne) ou -1 (réparation)")
        k = self.k0 + np.cumsum(self.sens)
        if not (0 <= self.k0 <= self.N and np.all((k >= 0) & (k <= self.N))):
            raise ValueError("le nombre de machines en panne sort de [0, N]")
