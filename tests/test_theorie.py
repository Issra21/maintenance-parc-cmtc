import numpy as np
import pytest
from math import comb

from cmtc.modele import Parametres, generateur
from cmtc.theorie import (disponibilite_transitoire, ecart_spectral, mesures, pi_forme_fermee,
                          pi_lineaire, pi_recursion, transitoire)

GRILLE = [Parametres(N, c, lam, mu) for N in (1, 2, 5, 10, 30) for c in (1, 2, 3, 7)
          for lam, mu in ((0.1, 1.0), (1.0, 1.0), (3.0, 2.0))]


def test_generateur_lignes_somment_zero():
    for p in GRILLE:
        Q = generateur(p)
        assert np.allclose(Q.sum(axis=1), 0.0)
        assert np.all(Q - np.diag(np.diag(Q)) >= 0)


def test_trois_methodes_concordent():
    for p in GRILLE:
        a, b, c = pi_forme_fermee(p), pi_recursion(p), pi_lineaire(p)
        assert np.max(np.abs(a - b)) < 1e-12
        assert np.max(np.abs(a - c)) < 1e-12


def test_pi_est_une_loi_et_verifie_piQ_nul():
    for p in GRILLE:
        pi = pi_forme_fermee(p)
        assert abs(pi.sum() - 1) < 1e-14 and np.all(pi >= 0)
        assert np.max(np.abs(pi @ generateur(p))) < 1e-12


def test_cas_c_superieur_ou_egal_N_binomiale():
    # chaque machine a sa propre réparation : indépendantes, disponibilité 1/(1+rho)
    p = Parametres(N=6, c=6, lam=0.7, mu=1.3)
    rho = p.rho
    attendu = np.array([comb(6, k) * rho ** k for k in range(7)])
    attendu /= attendu.sum()
    assert np.allclose(pi_forme_fermee(p), attendu, atol=1e-14)
    assert abs(mesures(p)["disponibilite"] - 1 / (1 + rho)) < 1e-12


def test_cas_N1():
    p = Parametres(1, 1, 0.4, 1.6)
    assert abs(mesures(p)["disponibilite"] - p.mu / (p.lam + p.mu)) < 1e-14


def test_cas_N2_c1_calcul_a_la_main():
    p = Parametres(2, 1, 1.0, 2.0)            # rho = 1/2 : poids 1, 2 rho, 2 rho^2
    w = np.array([1.0, 1.0, 0.5])
    assert np.allclose(pi_forme_fermee(p), w / w.sum(), atol=1e-14)


def test_conservation_du_flux():
    for p in GRILLE:
        m = mesures(p)
        assert abs(m["debit_pannes"] - m["debit_reparations"]) < 1e-10


def test_disponibilite_croit_avec_c_et_decroit_avec_rho():
    A = [mesures(Parametres(10, c, 1.0, 1.0))["disponibilite"] for c in range(1, 11)]
    assert all(x <= y + 1e-15 for x, y in zip(A, A[1:]))
    B = [mesures(Parametres(10, 2, lam, 1.0))["disponibilite"] for lam in (0.1, 0.5, 1.0, 2.0)]
    assert all(x >= y for x, y in zip(B, B[1:]))


def test_stabilite_numerique_grand_parc():
    pi = pi_forme_fermee(Parametres(500, 20, 0.05, 1.0))
    assert np.all(np.isfinite(pi)) and abs(pi.sum() - 1) < 1e-12


def test_transitoire_converge_vers_pi():
    p = Parametres(8, 2, 0.5, 1.0)
    p0 = np.zeros(9)
    p0[0] = 1.0
    P = transitoire(p, p0, [0.0, 1.0, 50.0])
    assert np.allclose(P[0], p0)
    assert np.allclose(P.sum(axis=1), 1.0)
    assert np.max(np.abs(P[-1] - pi_forme_fermee(p))) < 1e-9


def test_ecart_spectral_pilote_la_decroissance():
    p = Parametres(6, 2, 0.5, 1.0)
    gap = ecart_spectral(p)
    pi = pi_forme_fermee(p)
    p0 = np.zeros(7)
    p0[0] = 1.0
    t1, t2 = 8.0 / gap, 10.0 / gap
    e1, e2 = (np.abs(transitoire(p, p0, [t])[0] - pi).sum() for t in (t1, t2))
    # la distance décroît comme exp(-gap t) : rapport attendu exp(-2) a un facteur d'ordre 1 près
    assert 0.05 < e2 / e1 < 0.5
    assert gap > 0


def test_disponibilite_transitoire_monotone_depuis_parc_neuf():
    p = Parametres(5, 1, 1.0, 1.0)
    p0 = np.zeros(6)
    p0[0] = 1.0
    A = disponibilite_transitoire(p, p0, [0, 0.1, 0.5, 1, 3, 10, 40])
    assert A[0] == pytest.approx(1.0)
    assert all(x >= y - 1e-12 for x, y in zip(A, A[1:]))
