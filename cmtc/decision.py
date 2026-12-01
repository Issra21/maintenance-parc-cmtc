"""Module 5 — Décision : nombre de techniciens et politique de maintenance préventive.

Formulation (Etienne, note de calcul §7) :
    minimiser  C = c_tech * c + c_arret * E[pannes] + c_prev * (nombre moyen de remises à neuf par unité de temps)
    sous       A >= A_min

Partie 1 — modèle de base (choix de c seul) : chaque point est évalué par la forme fermée
           d'Etienne (`theorie.mesures`), recherche exhaustive c = 1..N.
Partie 2 — extension préventive : machines saines (s), dégradées (d), en panne (N-s-d).
           s -> d au taux alpha*s ; d -> panne au taux beta*d ; réparation min(N-s-d, c)*mu ;
           remise à neuf préventive d'une machine dégradée au taux nu*d (sans arrêt, hors
           capacité des techniciens, comme proposé dans la note de calcul).
           Trois politiques :
             - « aucune »        : nu = 0 ;
             - « conditionnelle » : on remet à neuf les machines DÉTECTÉES dégradées
                                   (coût : nu * E[d] interventions par unité de temps) ;
             - « périodique »     : on intervient sur TOUTES les machines en service, sans savoir
                                   lesquelles sont dégradées (coût : nu * E[s + d]) ; seules les
                                   interventions sur une machine dégradée changent son état.
           Pas de forme fermée : pi se calcule par pi Q = 0 (environ N^2/2 états).
Partie 3 — décision sous incertitude : regret de la décision prise avec des taux estimés
           (question de recherche : quelle taille de journal pour décider comme avec les vrais taux ?).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .estimation import mv
from .modele import Parametres
from .theorie import mesures

POLITIQUES = ("aucune", "conditionnelle", "périodique")


@dataclass(frozen=True)
class Couts:
    c_tech: float = 50.0     # coût d'un technicien par unité de temps
    c_arret: float = 100.0   # perte par machine en panne et par unité de temps
    c_prev: float = 5.0      # coût d'une intervention préventive


# ---------------------------------------------------------------------------
# Partie 1 : choix du nombre de techniciens (modèle de base)
# ---------------------------------------------------------------------------

def tableau_c(N: int, lam: float, mu: float, couts: Couts, c_max: int | None = None) -> pd.DataFrame:
    lignes = []
    for c in range(1, (c_max or N) + 1):
        m = mesures(Parametres(N, c, lam, mu))
        lignes.append({"c": c, "A": m["disponibilite"], "E_pannes": m["E_pannes"],
                       "utilisation": m["utilisation"],
                       "cout": couts.c_tech * c + couts.c_arret * m["E_pannes"]})
    return pd.DataFrame(lignes)


def optimiser_c(N: int, lam: float, mu: float, couts: Couts, A_min: float = 0.0) -> dict:
    """c* = argmin C(c) sur les c tels que A(c) >= A_min. c_etoile = None si aucun c n'est admissible."""
    tab = tableau_c(N, lam, mu, couts)
    admissibles = tab[tab["A"] >= A_min]
    if admissibles.empty:
        return {"c_etoile": None, "cout": np.inf, "A": np.nan, "tableau": tab}
    meilleur = admissibles.loc[admissibles["cout"].idxmin()]
    return {"c_etoile": int(meilleur["c"]), "cout": float(meilleur["cout"]),
            "A": float(meilleur["A"]), "tableau": tab}


def cout_reel(N: int, c: int | None, lam: float, mu: float, couts: Couts) -> float:
    if c is None:
        return np.inf
    return couts.c_tech * c + couts.c_arret * mesures(Parametres(N, c, lam, mu))["E_pannes"]


# ---------------------------------------------------------------------------
# Partie 2 : extension préventive
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ParametresPreventif:
    N: int
    c: int
    alpha: float    # saine -> dégradée
    beta: float     # dégradée -> en panne
    mu: float       # réparation (par technicien)
    nu: float = 0.0  # intensité de la maintenance préventive

    def etats(self) -> list[tuple[int, int]]:
        return [(s, d) for s in range(self.N + 1) for d in range(self.N + 1 - s)]


def generateur_preventif(p: ParametresPreventif) -> tuple[np.ndarray, list]:
    etats = p.etats()
    index = {e: i for i, e in enumerate(etats)}
    Q = np.zeros((len(etats), len(etats)))
    for (s, d), i in index.items():
        n_p = p.N - s - d
        if s > 0:
            Q[i, index[(s - 1, d + 1)]] += p.alpha * s          # dégradation
        if d > 0:
            Q[i, index[(s, d - 1)]] += p.beta * d               # panne
            Q[i, index[(s + 1, d - 1)]] += p.nu * d             # remise à neuf préventive
        if n_p > 0:
            Q[i, index[(s + 1, d)]] += min(n_p, p.c) * p.mu     # réparation
    np.fill_diagonal(Q, -Q.sum(axis=1))
    return Q, etats


def pi_preventif(p: ParametresPreventif) -> tuple[np.ndarray, list]:
    Q, etats = generateur_preventif(p)
    A = Q.T.copy()
    A[-1, :] = 1.0
    b = np.zeros(len(etats))
    b[-1] = 1.0
    return np.linalg.solve(A, b), etats


def mesures_preventif(p: ParametresPreventif, couts: Couts, politique: str = "conditionnelle") -> dict:
    if politique not in POLITIQUES:
        raise ValueError(f"politique inconnue : {politique}")
    nu = 0.0 if politique == "aucune" else p.nu
    q = ParametresPreventif(p.N, p.c, p.alpha, p.beta, p.mu, nu)
    pi, etats = pi_preventif(q)
    s = np.array([e[0] for e in etats])
    d = np.array([e[1] for e in etats])
    E_s, E_d = float(pi @ s), float(pi @ d)
    E_p = p.N - E_s - E_d
    interventions = nu * (E_d if politique == "conditionnelle" else E_s + E_d)
    return {"politique": politique, "c": p.c, "nu": nu, "E_saines": E_s, "E_degradees": E_d,
            "E_pannes": E_p, "A": 1 - E_p / p.N, "interventions": interventions,
            "pannes_par_unite": p.beta * E_d,
            "cout": couts.c_tech * p.c + couts.c_arret * E_p + couts.c_prev * interventions}


def grille(N: int, alpha: float, beta: float, mu: float, couts: Couts,
           valeurs_c, valeurs_nu, politiques=POLITIQUES) -> pd.DataFrame:
    """Recherche exhaustive : toutes les combinaisons (politique, c, nu)."""
    lignes = []
    for pol in politiques:
        for c in valeurs_c:
            for nu in ([0.0] if pol == "aucune" else valeurs_nu):
                lignes.append(mesures_preventif(ParametresPreventif(N, c, alpha, beta, mu, nu), couts, pol))
    return pd.DataFrame(lignes)


def meilleures_politiques(df: pd.DataFrame, A_min: float = 0.0) -> pd.DataFrame:
    """Pour chaque politique, la combinaison (c, nu) la moins chère qui respecte A >= A_min."""
    ok = df[df["A"] >= A_min]
    if ok.empty:
        return ok
    return ok.loc[ok.groupby("politique")["cout"].idxmin()].sort_values("cout").reset_index(drop=True)


def front_pareto(df: pd.DataFrame) -> pd.DataFrame:
    """Points non dominés : aucun autre point n'est à la fois moins cher ET plus disponible."""
    tri = df.sort_values(["cout", "A"], ascending=[True, False])
    front, meilleur_A = [], -np.inf
    for _, ligne in tri.iterrows():
        if ligne["A"] > meilleur_A + 1e-12:
            front.append(ligne)
            meilleur_A = ligne["A"]
    return pd.DataFrame(front).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Partie 3 : décision avec des taux estimés (regret)
# ---------------------------------------------------------------------------

def sensibilite(N: int, lam: float, mu: float, couts: Couts, A_min: float = 0.0,
                erreurs=np.linspace(-0.5, 0.5, 21)) -> pd.DataFrame:
    """Décision prise si lambda (ou mu) est mal estimé d'une erreur relative donnée, et regret."""
    c_vrai = optimiser_c(N, lam, mu, couts, A_min)
    lignes = []
    for e in erreurs:
        for quoi in ("lam", "mu"):
            l, m = (lam * (1 + e), mu) if quoi == "lam" else (lam, mu * (1 + e))
            c_hat = optimiser_c(N, l, m, couts, A_min)["c_etoile"]
            lignes.append({"erreur": e, "taux_mal_estime": quoi, "c_choisi": c_hat,
                           "regret": cout_reel(N, c_hat, lam, mu, couts) - c_vrai["cout"]})
    return pd.DataFrame(lignes)


def regret_selon_T(p: Parametres, couts: Couts, A_min: float, liste_T, n_journaux: int = 200,
                   graine: int = 0) -> pd.DataFrame:
    """Question de recherche : pour chaque durée de journal T, on simule n journaux, on estime
    (lambda, mu), on choisit c_chapeau, et on mesure :
      - le taux de décisions identiques à celle prise avec les vrais taux ;
      - le regret moyen C(c_chapeau ; vrais taux) - C(c* ; vrais taux) ;
      - le taux de décisions qui violent en réalité la contrainte A >= A_min ;
      - le taux de cas sans décision (aucun c ne semble admissible avec les taux estimés).
    Le regret moyen est calculé sur les cas où une décision a été prise."""
    from .experiences import journal_stationnaire
    vrai = optimiser_c(p.N, p.lam, p.mu, couts, A_min)
    lignes = []
    for T in liste_T:
        rngs = [np.random.default_rng(s) for s in np.random.SeedSequence(graine + int(T)).spawn(n_journaux)]
        identiques, regrets, violations, sans_decision = 0, [], 0, 0
        for r in rngs:
            try:
                lam_h, mu_h = mv(journal_stationnaire(p, T, r))
            except ValueError:            # journal trop court : aucune panne ou réparation
                sans_decision += 1
                continue
            c_hat = optimiser_c(p.N, lam_h, mu_h, couts, A_min)["c_etoile"]
            if c_hat is None:             # avec ces taux, aucun c ne semble respecter A_min
                sans_decision += 1
                continue
            identiques += c_hat == vrai["c_etoile"]
            regrets.append(cout_reel(p.N, c_hat, p.lam, p.mu, couts) - vrai["cout"])
            if mesures(Parametres(p.N, c_hat, p.lam, p.mu))["disponibilite"] < A_min:
                violations += 1
        lignes.append({"T": T, "decisions_identiques": identiques / n_journaux,
                       "regret_moyen": float(np.mean(regrets)) if regrets else np.nan,
                       "violations": violations / n_journaux,
                       "sans_decision": sans_decision / n_journaux})
    return pd.DataFrame(lignes)
