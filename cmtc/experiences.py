"""Module 4 (partie Issra) — Journaux simulés et expériences sur l'estimation des taux.

Les journaux sont produits par la simulation de Gillespie (`simulation.simuler`) ; l'estimation
(maximum de vraisemblance, intervalles) est celle d'Etienne (`estimation.py`).

Expériences
  erreur_selon_T          : erreur relative de lambda_chapeau et mu_chapeau selon la durée T
                            (pente -1/2 attendue en échelle log-log)
  couverture_intervalles  : proportion d'intervalles (Wald, khi-deux) qui contiennent le vrai taux
  robustesse_pertes       : une fraction des pannes n'est pas enregistrée
  robustesse_non_exponentielle : réparations de durée constante, log-normale, etc.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .estimation import ic_asymptotique, ic_gamma, mv, statistiques
from .journal import Journal
from .modele import Parametres
from .simulation import (disponibilite_moyenne, ic_wilson, simuler,
                         simuler_reparation_generale, temps_de_chauffe)
from .theorie import mesures, pi_stationnaire


def _rngs(graine: int, n: int):
    return [np.random.default_rng(s) for s in np.random.SeedSequence(graine).spawn(n)]


def journal_stationnaire(p: Parametres, T: float, rng: np.random.Generator) -> Journal:
    """Journal observé sur [0, T] avec un état initial tiré dans la loi stationnaire
    (comme si on commençait à enregistrer un parc qui tourne depuis longtemps)."""
    k0 = int(rng.choice(p.N + 1, p=pi_stationnaire(p)))
    return simuler(p, T, rng, k0)


def erreur_selon_T(p: Parametres, liste_T, n_journaux: int = 200, graine: int = 0) -> pd.DataFrame:
    """Pour chaque durée T : erreur relative quadratique moyenne de lambda_chapeau et mu_chapeau."""
    lignes = []
    for T in liste_T:
        est = np.array([mv(journal_stationnaire(p, T, r)) for r in _rngs(graine + int(T), n_journaux)])
        err_l = np.sqrt(np.mean((est[:, 0] / p.lam - 1) ** 2))
        err_m = np.sqrt(np.mean((est[:, 1] / p.mu - 1) ** 2))
        lignes.append({"T": T, "erreur_lam": err_l, "erreur_mu": err_m,
                       "biais_lam": est[:, 0].mean() / p.lam - 1,
                       "biais_mu": est[:, 1].mean() / p.mu - 1})
    return pd.DataFrame(lignes)


def pente_loglog(T, erreur) -> float:
    """Pente de la droite des moindres carrés de log(erreur) en fonction de log(T)."""
    return float(np.polyfit(np.log(T), np.log(erreur), 1)[0])


def couverture_intervalles(p: Parametres, T: float, n_journaux: int = 1000, graine: int = 0,
                           niveau: float = 0.95) -> pd.DataFrame:
    """Proportion des intervalles (Wald et khi-deux) qui contiennent le vrai taux."""
    comptes = {("Wald", "lam"): 0, ("Wald", "mu"): 0, ("khi-deux", "lam"): 0, ("khi-deux", "mu"): 0}
    for r in _rngs(graine, n_journaux):
        j = journal_stationnaire(p, T, r)
        for nom, f in (("Wald", ic_asymptotique), ("khi-deux", ic_gamma)):
            ic = f(j, niveau)
            comptes[(nom, "lam")] += ic["lam"][0] <= p.lam <= ic["lam"][1]
            comptes[(nom, "mu")] += ic["mu"][0] <= p.mu <= ic["mu"][1]
    lignes = []
    for (nom, taux), n_ok in comptes.items():
        w = ic_wilson(int(n_ok), n_journaux)
        lignes.append({"methode": nom, "taux": taux, "couverture": w.estimation,
                       "wilson_bas": w.bas, "wilson_haut": w.haut})
    return pd.DataFrame(lignes)


def perdre_pannes(j: Journal, fraction: float, rng: np.random.Generator) -> tuple[int, float]:
    """Hypothèse : chaque panne est oubliée dans le registre avec probabilité `fraction`, mais
    le nombre de machines en panne reste connu (inventaire). Renvoie (pannes vues, exposition)."""
    s = statistiques(j)
    vues = int(rng.binomial(s.n_pannes, 1 - fraction))
    return vues, s.S_pannes


def robustesse_pertes(p: Parametres, T: float, fractions, n_journaux: int = 200,
                      graine: int = 0) -> pd.DataFrame:
    """Biais de lambda_chapeau quand une fraction des pannes n'est pas enregistrée.
    Attendu : lambda_chapeau ~ (1 - fraction) lambda, donc la disponibilité est surestimée."""
    lignes = []
    for f in fractions:
        lam_h = []
        for r in _rngs(graine, n_journaux):
            j = journal_stationnaire(p, T, r)
            vues, S = perdre_pannes(j, f, r)
            lam_h.append(vues / S)
        lam_h = float(np.mean(lam_h))
        A_vraie = mesures(p)["disponibilite"]
        A_est = mesures(Parametres(p.N, p.c, lam_h, p.mu))["disponibilite"]
        lignes.append({"fraction_perdue": f, "lam_estime": lam_h, "biais_relatif": lam_h / p.lam - 1,
                       "A_vraie": A_vraie, "A_estimee": A_est})
    return pd.DataFrame(lignes)


LOIS_REPARATION = {
    # chaque loi a la même moyenne 1/mu ; cv = coefficient de variation
    "exponentielle (cv = 1)": lambda mu: (lambda r: r.exponential(1 / mu)),
    "constante (cv = 0)": lambda mu: (lambda r: 1 / mu),
    "gamma k=4 (cv = 0,5)": lambda mu: (lambda r: r.gamma(4.0, 1 / (4 * mu))),
    "log-normale (cv = 2)": lambda mu: (lambda r: r.lognormal(np.log(1 / mu) - np.log(5) / 2,
                                                             np.sqrt(np.log(5)))),
}


def robustesse_non_exponentielle(p: Parametres, T: float = 2000.0, n_journaux: int = 30,
                                 graine: int = 0) -> pd.DataFrame:
    """Réparations non exponentielles de même moyenne 1/mu.
    On compare : mu_chapeau, la disponibilité prédite par la CMTC avec les taux estimés, et la
    disponibilité réellement observée dans la simulation."""
    lignes = []
    t0 = temps_de_chauffe(p)
    for nom, fabrique in LOIS_REPARATION.items():
        tirer = fabrique(p.mu)
        mu_h, lam_h, A_obs = [], [], []
        for r in _rngs(graine, n_journaux):
            j = simuler_reparation_generale(p, t0 + T, r, tirer)
            l, m = mv(j)
            lam_h.append(l)
            mu_h.append(m)
            A_obs.append(disponibilite_moyenne(j, t0))
        A_pred = mesures(Parametres(p.N, p.c, float(np.mean(lam_h)), float(np.mean(mu_h))))["disponibilite"]
        lignes.append({"loi": nom, "mu_estime": float(np.mean(mu_h)),
                       "A_predite_CMTC": A_pred, "A_observee": float(np.mean(A_obs)),
                       "ecart": A_pred - float(np.mean(A_obs))})
    return pd.DataFrame(lignes)
