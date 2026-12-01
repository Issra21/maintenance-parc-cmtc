"""Estimation des taux (lambda, mu) par maximum de vraisemblance, avec incertitudes."""
from dataclasses import dataclass

import numpy as np
from scipy.stats import chi2, norm

from .journal import Journal


@dataclass
class Statistiques:
    n_pannes: int
    n_reparations: int
    S_pannes: float      # integrale de (N - k(t)) dt  : exposition aux pannes
    S_reparations: float  # integrale de min(k(t), c) dt : exposition aux réparations


def statistiques(j: Journal) -> Statistiques:
    """Statistiques suffisantes : nombres d'événements et temps d'exposition."""
    bornes = np.concatenate(([0.0], j.temps, [j.T]))
    duree = np.diff(bornes)
    k = j.k0 + np.concatenate(([0], np.cumsum(j.sens)))   # état sur chaque intervalle
    return Statistiques(
        n_pannes=int(np.sum(j.sens == 1)),
        n_reparations=int(np.sum(j.sens == -1)),
        S_pannes=float(np.sum((j.N - k) * duree)),
        S_reparations=float(np.sum(np.minimum(k, j.c) * duree)),
    )


def mv(j: Journal) -> tuple[float, float]:
    """(lambda_chapeau, mu_chapeau) : nombre d'événements / exposition."""
    s = statistiques(j)
    if s.S_pannes <= 0 or s.S_reparations <= 0:
        raise ValueError("exposition nulle : journal trop court")
    return s.n_pannes / s.S_pannes, s.n_reparations / s.S_reparations


def ic_asymptotique(j: Journal, niveau: float = 0.95) -> dict:
    """Intervalles de Wald : theta_chapeau +/- z theta_chapeau / sqrt(n)."""
    s = statistiques(j)
    lam, mu = mv(j)
    z = norm.ppf(0.5 + niveau / 2)
    return {"lam": (lam - z * lam / np.sqrt(max(s.n_pannes, 1)),
                    lam + z * lam / np.sqrt(max(s.n_pannes, 1))),
            "mu": (mu - z * mu / np.sqrt(max(s.n_reparations, 1)),
                   mu + z * mu / np.sqrt(max(s.n_reparations, 1)))}


def ic_gamma(j: Journal, niveau: float = 0.95) -> dict:
    """Intervalles par la loi du khi-deux (type Garwood : exacts pour une exposition fixée,
    approchés quand l'exposition est aléatoire)."""
    s = statistiques(j)
    a = (1 - niveau) / 2

    def borne(n, S):
        bas = 0.0 if n == 0 else chi2.ppf(a, 2 * n) / (2 * S)
        haut = chi2.ppf(1 - a, 2 * n + 2) / (2 * S)
        return bas, haut

    return {"lam": borne(s.n_pannes, s.S_pannes), "mu": borne(s.n_reparations, s.S_reparations)}


def ic_disponibilite(j: Journal, niveau: float = 0.95) -> dict:
    """Disponibilité stationnaire A(lambda_chapeau, mu_chapeau) et intervalle par la méthode delta.

    Var(A) ~ (dA/dlam)^2 lam^2/n_pannes + (dA/dmu)^2 mu^2/n_reparations, les estimateurs
    étant asymptotiquement indépendants (la vraisemblance se factorise).
    """
    from .modele import Parametres
    from .theorie import mesures

    s = statistiques(j)
    lam, mu = mv(j)

    def A(l, m):
        return mesures(Parametres(j.N, j.c, l, m))["disponibilite"]

    h = 1e-6
    dl = (A(lam * (1 + h), mu) - A(lam * (1 - h), mu)) / (2 * lam * h)
    dm = (A(lam, mu * (1 + h)) - A(lam, mu * (1 - h))) / (2 * mu * h)
    var = (dl * lam) ** 2 / max(s.n_pannes, 1) + (dm * mu) ** 2 / max(s.n_reparations, 1)
    z = norm.ppf(0.5 + niveau / 2)
    a_hat = A(lam, mu)
    return {"A": a_hat, "ecart_type": float(np.sqrt(var)),
            "ic": (a_hat - z * float(np.sqrt(var)), a_hat + z * float(np.sqrt(var)))}


def duree_necessaire(lam: float, esperance_en_service: float, precision: float,
                     niveau: float = 0.95) -> float:
    """Durée T pour une erreur relative d'environ `precision` sur lambda :
    T = z^2 / (precision^2 * lam * E[N-k])."""
    z = norm.ppf(0.5 + niveau / 2)
    return z ** 2 / (precision ** 2 * lam * esperance_en_service)
