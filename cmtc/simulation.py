"""Module 3 — Simulation de Monte-Carlo (algorithme de Gillespie) et intervalles de confiance.

Code écrit à la main (aucune bibliothèque de simulation) :
  * à l'état k, le temps de séjour suit Exp(lambda_k + mu_k) ;
  * le saut est k -> k+1 avec probabilité lambda_k / (lambda_k + mu_k), sinon k -> k-1.

La même fonction sert à produire les journaux de pannes du module 4 : une trajectoire
simulée EST un journal (état initial, dates, sens +1 / -1).

Fonctions principales
  simuler                : une trajectoire -> Journal
  simuler_reparation_generale : idem avec des durées de réparation NON exponentielles
  disponibilite_moyenne  : moyenne temporelle de (N - K(t)) / N sur [t0, T]
  temps_de_chauffe       : t0 = 5 / gamma_1 (gamma_1 = écart spectral)
  replications           : R réplications indépendantes de la disponibilité moyenne
  ic_student, ic_wilson  : intervalles de confiance
  estimer_disponibilite  : réplications + intervalle de Student (le « résultat » de la simulation)
  campagne_couverture    : la valeur théorique est-elle dans l'IC dans ~95 % des campagnes ?
  proba_transitoire      : estimation de P(K(t) = k) avec intervalle de Wilson
  gillespie_generateur   : Gillespie générique sur une matrice Q (sert au modèle préventif)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm, t as student

from .journal import Journal
from .modele import Parametres, taux_panne, taux_reparation
from .theorie import ecart_spectral

_LOT = 4096  # tirages aléatoires faits par paquets (beaucoup plus rapide que un par un)


# ---------------------------------------------------------------------------
# Trajectoires
# ---------------------------------------------------------------------------

def _trajectoire(a: list, b: list, k0: int, T: float, rng: np.random.Generator):
    """Cœur de Gillespie pour un processus de naissance et de mort.
    a[k] = taux k -> k+1, b[k] = taux k -> k-1. Renvoie (temps, sens)."""
    temps, sens = [], []
    t, k = 0.0, k0
    E = rng.standard_exponential(_LOT)
    U = rng.random(_LOT)
    i = 0
    while True:
        if i == _LOT:
            E = rng.standard_exponential(_LOT)
            U = rng.random(_LOT)
            i = 0
        q = a[k] + b[k]
        t += E[i] / q                       # temps de séjour ~ Exp(q)
        if t > T:
            break
        if U[i] * q < a[k]:                 # panne avec probabilité a_k / q
            k += 1
            sens.append(1)
        else:                               # sinon fin de réparation
            k -= 1
            sens.append(-1)
        temps.append(t)
        i += 1
    return np.array(temps), np.array(sens, dtype=int)


def simuler(p: Parametres, T: float, rng: np.random.Generator, k0: int = 0) -> Journal:
    """Simule le parc sur [0, T] en partant de k0 machines en panne ; renvoie le journal."""
    a = [taux_panne(p, k) for k in range(p.N + 1)]
    b = [taux_reparation(p, k) for k in range(p.N + 1)]
    temps, sens = _trajectoire(a, b, k0, T, rng)
    return Journal(p.N, p.c, T, k0, temps, sens)


def simuler_reparation_generale(p: Parametres, T: float, rng: np.random.Generator,
                                tirer_reparation, k0: int = 0) -> Journal:
    """Simulation à événements discrets quand les réparations ne sont PAS exponentielles.

    Les pannes restent exponentielles (taux lam par machine en service). Les machines en
    panne attendent dans une file (premier arrivé, premier servi) ; chacun des c techniciens
    répare une machine à la fois, en une durée tirée par `tirer_reparation(rng)`.
    Ce n'est plus une CMTC : sert à tester la robustesse de l'estimation (module 4).
    """
    t, k = 0.0, k0
    fins = sorted(tirer_reparation(rng) for _ in range(min(k0, p.c)))  # réparations en cours
    temps, sens = [], []
    while True:
        a = (p.N - k) * p.lam
        t_panne = t + rng.exponential(1 / a) if a > 0 else np.inf
        t_fin = fins[0] if fins else np.inf
        t = min(t_panne, t_fin)
        if t > T:
            break
        if t_panne <= t_fin:                       # une panne
            k += 1
            sens.append(1)
            if len(fins) < p.c:                    # un technicien est libre
                fins.append(t + tirer_reparation(rng))
                fins.sort()
        else:                                      # une fin de réparation
            fins.pop(0)
            k -= 1
            sens.append(-1)
            if k >= p.c:                           # une machine attendait : on la prend
                fins.append(t + tirer_reparation(rng))
                fins.sort()
        temps.append(t)
    return Journal(p.N, p.c, T, k0, np.array(temps), np.array(sens, dtype=int))


def etats(j: Journal) -> tuple[np.ndarray, np.ndarray]:
    """Fonction en escalier K(t) : (instants de début des paliers, valeur sur chaque palier)."""
    debuts = np.concatenate(([0.0], j.temps))
    k = j.k0 + np.concatenate(([0], np.cumsum(j.sens)))
    return debuts, k


def disponibilite_moyenne(j: Journal, t0: float = 0.0) -> float:
    """Moyenne temporelle de (N - K(t)) / N sur [t0, T]."""
    debuts, k = etats(j)
    fins = np.append(debuts[1:], j.T)
    duree = np.clip(fins, t0, None) - np.clip(debuts, t0, None)
    return float(np.sum((j.N - k) * duree) / (j.N * (j.T - t0)))


def temps_de_chauffe(p: Parametres, facteur: float = 5.0) -> float:
    """Durée de chauffe t0 = facteur / gamma_1 : après t0, |p(t) - pi| est réduit d'environ e^-5."""
    return facteur / ecart_spectral(p)


# ---------------------------------------------------------------------------
# Intervalles de confiance
# ---------------------------------------------------------------------------

@dataclass
class Intervalle:
    estimation: float
    bas: float
    haut: float

    @property
    def demi_largeur(self) -> float:
        return (self.haut - self.bas) / 2

    def contient(self, x: float) -> bool:
        return self.bas <= x <= self.haut


def ic_student(x, niveau: float = 0.95) -> Intervalle:
    """Moyenne +/- t_{R-1} s / sqrt(R) sur R réplications indépendantes."""
    x = np.asarray(x, dtype=float)
    R = len(x)
    m = float(x.mean())
    h = float(student.ppf(0.5 + niveau / 2, R - 1) * x.std(ddof=1) / np.sqrt(R))
    return Intervalle(m, m - h, m + h)


def ic_wilson(succes: int, n: int, niveau: float = 0.95) -> Intervalle:
    """Intervalle de Wilson pour une proportion (fiable même près de 0 ou de 1)."""
    z = norm.ppf(0.5 + niveau / 2)
    ph = succes / n
    centre = (ph + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return Intervalle(ph, float(centre - h), float(centre + h))


# ---------------------------------------------------------------------------
# Expériences de simulation
# ---------------------------------------------------------------------------

def replications(p: Parametres, R: int, duree: float, graine: int = 0,
                 k0: int = 0, chauffe: float | None = None) -> np.ndarray:
    """R réplications indépendantes : chacune simule [0, chauffe + duree] et renvoie la
    disponibilité moyenne sur [chauffe, chauffe + duree]."""
    t0 = temps_de_chauffe(p) if chauffe is None else chauffe
    rngs = [np.random.default_rng(s) for s in np.random.SeedSequence(graine).spawn(R)]
    return np.array([disponibilite_moyenne(simuler(p, t0 + duree, r, k0), t0) for r in rngs])


def estimer_disponibilite(p: Parametres, R: int = 30, duree: float = 500.0, graine: int = 0,
                          niveau: float = 0.95) -> Intervalle:
    return ic_student(replications(p, R, duree, graine), niveau)


def campagne_couverture(p: Parametres, n_campagnes: int = 200, R: int = 10,
                        duree: float = 200.0, graine: int = 0, niveau: float = 0.95) -> dict:
    """Répète n_campagnes fois l'estimation par intervalle de Student et compte combien de fois
    la disponibilité théorique est dans l'intervalle. Attendu : environ `niveau`."""
    from .theorie import mesures
    A = mesures(p)["disponibilite"]
    graines = np.random.SeedSequence(graine).generate_state(n_campagnes)
    ics = [estimer_disponibilite(p, R, duree, int(g), niveau) for g in graines]
    n_ok = sum(ic.contient(A) for ic in ics)
    return {"A_theorique": A, "couverture": ic_wilson(n_ok, n_campagnes),
            "demi_largeur_moyenne": float(np.mean([ic.demi_largeur for ic in ics])),
            "intervalles": ics}


def proba_transitoire(p: Parametres, t: float, k: int, n: int = 2000, graine: int = 0,
                      k0: int = 0, niveau: float = 0.95) -> Intervalle:
    """Estime P(K(t) = k) par n trajectoires indépendantes (intervalle de Wilson)."""
    rngs = [np.random.default_rng(s) for s in np.random.SeedSequence(graine).spawn(n)]
    succes = 0
    for r in rngs:
        j = simuler(p, t, r, k0)
        succes += int(j.k0 + j.sens.sum() == k)
    return ic_wilson(succes, n, niveau)


def gillespie_generateur(Q: np.ndarray, etat0: int, T: float, rng: np.random.Generator):
    """Gillespie générique sur un générateur Q quelconque. Renvoie (instants, états)."""
    n = Q.shape[0]
    q = -np.diag(Q)
    P = np.where(q[:, None] > 0, Q / np.where(q > 0, q, 1)[:, None], 0.0)
    np.fill_diagonal(P, 0.0)
    cum = np.cumsum(P, axis=1)
    t, i = 0.0, etat0
    instants, suite = [0.0], [i]
    while q[i] > 0:
        t += rng.exponential(1 / q[i])
        if t > T:
            break
        i = int(min(np.searchsorted(cum[i], rng.random() * cum[i, -1], side="right"), n - 1))
        instants.append(t)
        suite.append(i)
    return np.array(instants), np.array(suite)


def occupation(instants: np.ndarray, suite: np.ndarray, T: float, n: int) -> np.ndarray:
    """Proportion du temps passée dans chaque état sur [0, T]."""
    d = np.diff(np.append(instants, T))
    occ = np.zeros(n)
    np.add.at(occ, suite, d)
    return occ / T
