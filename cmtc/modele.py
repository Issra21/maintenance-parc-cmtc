"""Modèle du parc : N machines, c techniciens, états agrégés k = nombre de machines en panne."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Parametres:
    N: int        # nombre de machines
    c: int        # nombre de techniciens
    lam: float    # taux de panne d'une machine en service
    mu: float     # taux de réparation d'un technicien

    def __post_init__(self):
        if self.N < 1 or self.c < 1:
            raise ValueError("N et c doivent être des entiers >= 1")
        if self.lam <= 0 or self.mu <= 0:
            raise ValueError("lam et mu doivent être strictement positifs")

    @property
    def rho(self) -> float:
        return self.lam / self.mu


def taux_panne(p: Parametres, k: int) -> float:
    """lambda_k = (N - k) lam : passage k -> k+1."""
    return (p.N - k) * p.lam


def taux_reparation(p: Parametres, k: int) -> float:
    """mu_k = min(k, c) mu : passage k -> k-1."""
    return min(k, p.c) * p.mu


def generateur(p: Parametres) -> np.ndarray:
    """Matrice génératrice Q de taille (N+1) x (N+1) (processus de naissance et de mort)."""
    n = p.N + 1
    Q = np.zeros((n, n))
    for k in range(n):
        if k < p.N:
            Q[k, k + 1] = taux_panne(p, k)
        if k > 0:
            Q[k, k - 1] = taux_reparation(p, k)
        Q[k, k] = -Q[k].sum()
    return Q
