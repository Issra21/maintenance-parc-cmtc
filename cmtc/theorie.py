"""Résolution analytique : loi stationnaire, disponibilité, régime transitoire.

Trois méthodes indépendantes pour pi, qui doivent concorder :
  1. forme fermée (équations de coupe), calculée en échelle logarithmique ;
  2. récursion pi_{k+1} = pi_k * lambda_k / mu_{k+1} ;
  3. résolution linéaire de pi Q = 0 avec somme des pi = 1.
"""
from math import lgamma, log

import numpy as np
from scipy.linalg import expm

from .modele import Parametres, generateur, taux_panne, taux_reparation


def pi_forme_fermee(p: Parametres) -> np.ndarray:
    N, c, rho = p.N, p.c, p.rho
    logw = np.empty(N + 1)
    for k in range(N + 1):
        if k <= c:   # C(N,k) rho^k
            logw[k] = lgamma(N + 1) - lgamma(k + 1) - lgamma(N - k + 1) + k * log(rho)
        else:        # N!/((N-k)! c!) rho^k / c^(k-c)
            logw[k] = (lgamma(N + 1) - lgamma(N - k + 1) - lgamma(c + 1)
                       + k * log(rho) - (k - c) * log(c))
    logw -= logw.max()
    w = np.exp(logw)
    return w / w.sum()


def pi_recursion(p: Parametres) -> np.ndarray:
    w = np.empty(p.N + 1)
    w[0] = 1.0
    for k in range(p.N):
        w[k + 1] = w[k] * taux_panne(p, k) / taux_reparation(p, k + 1)
    return w / w.sum()


def pi_lineaire(p: Parametres) -> np.ndarray:
    Q = generateur(p)
    A = Q.T.copy()
    A[-1, :] = 1.0                     # on remplace une équation par la normalisation
    b = np.zeros(p.N + 1)
    b[-1] = 1.0
    return np.linalg.solve(A, b)


def pi_stationnaire(p: Parametres, methode: str = "fermee") -> np.ndarray:
    return {"fermee": pi_forme_fermee, "recursion": pi_recursion,
            "lineaire": pi_lineaire}[methode](p)


def mesures(p: Parametres, pi: np.ndarray | None = None, m: int | None = None) -> dict:
    """Mesures de performance en régime stationnaire.

    m : nombre minimal de machines en service pour la disponibilité de service
        (par défaut N, c'est-à-dire parc complet).
    """
    pi = pi_stationnaire(p) if pi is None else pi
    k = np.arange(p.N + 1)
    m = p.N if m is None else m
    e_k = float(pi @ k)
    return {
        "E_pannes": e_k,
        "disponibilite": 1.0 - e_k / p.N,                         # A = E[N-k]/N
        "disponibilite_service": float(pi[k <= p.N - m].sum()),   # P(au moins m en service)
        "utilisation": float(pi @ np.minimum(k, p.c)) / p.c,      # E[min(k,c)]/c
        "debit_reparations": float(pi @ (np.minimum(k, p.c) * p.mu)),
        "debit_pannes": float(pi @ ((p.N - k) * p.lam)),          # doit égaler le précédent
    }


def transitoire(p: Parametres, p0: np.ndarray, temps) -> np.ndarray:
    """p(t) = p(0) exp(Q t) pour chaque t ; renvoie un tableau (len(temps), N+1)."""
    Q = generateur(p)
    return np.array([np.asarray(p0) @ expm(Q * t) for t in temps])


def disponibilite_transitoire(p: Parametres, p0: np.ndarray, temps) -> np.ndarray:
    P = transitoire(p, p0, temps)
    return 1.0 - (P @ np.arange(p.N + 1)) / p.N


def ecart_spectral(p: Parametres) -> float:
    """Plus petite valeur propre non nulle de -Q : vitesse de convergence vers pi.

    Q est réversible (équilibre détaillé) donc D^{1/2} Q D^{-1/2} est symétrique
    avec D = diag(pi) : les valeurs propres sont réelles.
    """
    Q = generateur(p)
    pi = pi_forme_fermee(p)
    d = np.sqrt(pi)
    S = (d[:, None] * Q) / d[None, :]
    S = (S + S.T) / 2
    vp = np.sort(-np.linalg.eigvalsh(S))
    return float(vp[1])
