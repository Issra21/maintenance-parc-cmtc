"""Générateur de journal minimal pour les tests (la simulation complète est dans simulation.py)."""
import numpy as np

from cmtc.journal import Journal
from cmtc.modele import Parametres


def simuler_journal(p: Parametres, T: float, rng, k0: int = 0) -> Journal:
    t, k = 0.0, k0
    temps, sens = [], []
    while True:
        a, b = (p.N - k) * p.lam, min(k, p.c) * p.mu
        t += rng.exponential(1.0 / (a + b))
        if t > T:
            break
        if rng.random() < a / (a + b):
            k, s = k + 1, 1
        else:
            k, s = k - 1, -1
        temps.append(t)
        sens.append(s)
    return Journal(p.N, p.c, T, k0, np.array(temps), np.array(sens))
