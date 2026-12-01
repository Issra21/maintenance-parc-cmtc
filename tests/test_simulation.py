"""Tests du module 3 (simulation de Gillespie, intervalles de confiance)."""
import numpy as np
import pytest

from cmtc.modele import Parametres
from cmtc.simulation import (campagne_couverture, disponibilite_moyenne, estimer_disponibilite,
                             gillespie_generateur, ic_student, ic_wilson, occupation,
                             proba_transitoire, replications, simuler, simuler_reparation_generale)
from cmtc.theorie import generateur, mesures, pi_stationnaire, transitoire

P = Parametres(10, 2, 0.1, 1.0)


def test_journal_simule_est_valide_et_reproductible():
    j1 = simuler(P, 200, np.random.default_rng(1))
    j2 = simuler(P, 200, np.random.default_rng(1))
    assert np.array_equal(j1.temps, j2.temps) and np.array_equal(j1.sens, j2.sens)
    k = j1.k0 + np.cumsum(j1.sens)
    assert k.min() >= 0 and k.max() <= P.N


def test_disponibilite_moyenne_calcul_a_la_main():
    from cmtc.journal import Journal
    j = Journal(N=2, c=1, T=10, k0=0, temps=[2.0, 6.0], sens=[1, -1])
    # 2 machines sur [0,2], 1 sur [2,6], 2 sur [6,10] -> (4 + 4 + 8) / (2 * 10)
    assert disponibilite_moyenne(j) == pytest.approx(0.8)
    assert disponibilite_moyenne(j, t0=2.0) == pytest.approx((4 + 8) / (2 * 8))


def test_simulation_retrouve_la_disponibilite_theorique():
    ic = estimer_disponibilite(P, R=30, duree=500, graine=7)
    assert ic.contient(mesures(P)["disponibilite"])


def test_largeur_decroit_en_racine_de_n():
    x10 = replications(P, 10, 100, graine=1)
    x40 = replications(P, 40, 100, graine=2)
    rapport = ic_student(x10).demi_largeur / ic_student(x40).demi_largeur
    assert 1.3 < rapport < 3.2   # attendu environ 2 (= racine de 4)


def test_couverture_proche_de_95_pourcent():
    res = campagne_couverture(P, n_campagnes=200, R=10, duree=200, graine=3)
    w = res["couverture"]
    assert w.bas <= 0.95 <= w.haut + 0.02


def test_wilson():
    w = ic_wilson(95, 100)
    assert w.bas < 0.95 < w.haut and 0 <= w.bas and w.haut <= 1
    assert ic_wilson(0, 50).bas == pytest.approx(0, abs=1e-12)


def test_proba_transitoire_contre_matrice_exponentielle():
    t = 2.0
    p_theo = transitoire(P, np.eye(P.N + 1)[0], [t])[0, 1]
    ic = proba_transitoire(P, t, 1, n=1500, graine=4)
    assert ic.contient(p_theo)


def test_gillespie_generique_retrouve_pi():
    Q = generateur(P)
    inst, suite = gillespie_generateur(Q, 0, 20000, np.random.default_rng(5))
    assert np.abs(occupation(inst, suite, 20000, P.N + 1) - pi_stationnaire(P)).max() < 0.01


def test_reparations_exponentielles_dans_le_simulateur_general():
    j = simuler_reparation_generale(P, 20000, np.random.default_rng(6), lambda r: r.exponential(1 / P.mu))
    assert disponibilite_moyenne(j, 10) == pytest.approx(mesures(P)["disponibilite"], abs=0.01)
