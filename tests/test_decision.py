"""Tests du module 5 (décision) et des expériences du module 4."""
import numpy as np
import pytest

from cmtc.decision import (Couts, ParametresPreventif, front_pareto, generateur_preventif, grille,
                           meilleures_politiques, mesures_preventif, optimiser_c, regret_selon_T,
                           sensibilite)
from cmtc.experiences import couverture_intervalles, erreur_selon_T, pente_loglog
from cmtc.modele import Parametres
from cmtc.theorie import mesures

C = Couts(50, 100, 5)


def test_optimum_par_recherche_exhaustive():
    r = optimiser_c(10, 0.1, 1.0, C)
    tab = r["tableau"]
    assert r["c_etoile"] == int(tab.loc[tab["cout"].idxmin(), "c"]) == 2


def test_contrainte_de_disponibilite():
    r = optimiser_c(10, 0.1, 1.0, Couts(1, 100, 0), A_min=0.0)
    assert optimiser_c(10, 0.1, 1.0, C, A_min=0.9)["c_etoile"] >= 3   # A(2) = 0.896 < 0.9
    assert optimiser_c(10, 0.1, 1.0, C, A_min=0.99)["c_etoile"] is None  # A <= 1/(1+rho) < 0.99
    assert r["A"] >= 0


def test_generateur_preventif_est_une_generatrice():
    Q, etats = generateur_preventif(ParametresPreventif(6, 2, 0.2, 0.3, 1.0, 0.5))
    assert len(etats) == 7 * 8 // 2
    assert np.allclose(Q.sum(axis=1), 0)
    assert (Q - np.diag(np.diag(Q)) >= 0).all()


def test_sans_preventif_insensibilite():
    """Sans préventif, seule la durée de vie MOYENNE compte (1/alpha + 1/beta = 1/lam) :
    on retrouve la disponibilité du modèle de base (insensibilité du modèle à N sources)."""
    m = mesures_preventif(ParametresPreventif(10, 2, 0.2, 0.2, 1.0, 0.0), C, "aucune")
    assert m["A"] == pytest.approx(mesures(Parametres(10, 2, 0.1, 1.0))["disponibilite"], abs=1e-10)


def test_preventif_conditionnel_ameliore_la_disponibilite():
    base = mesures_preventif(ParametresPreventif(10, 2, 0.2, 0.2, 1.0, 1.0), C, "aucune")
    cond = mesures_preventif(ParametresPreventif(10, 2, 0.2, 0.2, 1.0, 1.0), C, "conditionnelle")
    per = mesures_preventif(ParametresPreventif(10, 2, 0.2, 0.2, 1.0, 1.0), C, "périodique")
    assert cond["A"] > base["A"]
    assert cond["A"] == pytest.approx(per["A"])            # même effet sur l'état...
    assert per["interventions"] > cond["interventions"]    # ...mais plus d'interventions


def test_preventif_valide_par_simulation():
    from cmtc.simulation import gillespie_generateur, occupation
    from cmtc.decision import pi_preventif
    p = ParametresPreventif(5, 1, 0.3, 0.4, 1.0, 0.8)
    Q, etats = generateur_preventif(p)
    pi, _ = pi_preventif(p)
    inst, suite = gillespie_generateur(Q, etats.index((5, 0)), 30000, np.random.default_rng(1))
    assert np.abs(occupation(inst, suite, 30000, len(etats)) - pi).max() < 0.015


def test_front_de_pareto_non_domine():
    g = grille(8, 0.2, 0.2, 1.0, C, range(1, 4), np.linspace(0, 1, 6))
    f = front_pareto(g)
    for _, a in f.iterrows():
        assert not ((g["cout"] < a["cout"] - 1e-9) & (g["A"] > a["A"] + 1e-9)).any()
    assert set(meilleures_politiques(g)["politique"]) <= {"aucune", "conditionnelle", "périodique"}


def test_sensibilite_sans_erreur_regret_nul():
    s = sensibilite(10, 0.1, 1.0, C, 0.85, [0.0])
    assert (s["regret"] == 0).all()


def test_regret_diminue_avec_la_taille_du_journal():
    r = regret_selon_T(Parametres(10, 2, 0.1, 1.0), C, 0.85, [10, 300], n_journaux=60, graine=1)
    assert r["decisions_identiques"].iloc[1] >= r["decisions_identiques"].iloc[0]
    assert r["decisions_identiques"].iloc[1] > 0.95


def test_erreur_en_racine_de_T():
    d = erreur_selon_T(Parametres(10, 2, 0.1, 1.0), [50, 200, 800], n_journaux=80, graine=2)
    assert -0.7 < pente_loglog(d["T"], d["erreur_lam"]) < -0.3


def test_couverture_des_intervalles_simules():
    d = couverture_intervalles(Parametres(10, 2, 0.1, 1.0), 200, n_journaux=200, graine=3)
    assert (d["wilson_haut"] >= 0.93).all()
