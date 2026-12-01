import numpy as np
import pytest

from cmtc.estimation import (duree_necessaire, ic_asymptotique, ic_disponibilite, ic_gamma, mv,
                             statistiques)
from cmtc.journal import Journal
from cmtc.modele import Parametres
from cmtc.theorie import mesures
from tests.outils import simuler_journal


def test_statistiques_journal_a_la_main():
    # N=3, c=1, k0=0 ; panne en 1, panne en 2, réparation en 4, T=5
    j = Journal(N=3, c=1, T=5.0, k0=0, temps=[1.0, 2.0, 4.0], sens=[1, 1, -1])
    s = statistiques(j)
    # k : [0,1[ ->0 ; [1,2[ ->1 ; [2,4[ ->2 ; [4,5] ->1
    assert s.n_pannes == 2 and s.n_reparations == 1
    assert s.S_pannes == pytest.approx(3 * 1 + 2 * 1 + 1 * 2 + 2 * 1)   # 9
    assert s.S_reparations == pytest.approx(0 * 1 + 1 * 1 + 1 * 2 + 1 * 1)  # 4
    lam, mu = mv(j)
    assert lam == pytest.approx(2 / 9) and mu == pytest.approx(1 / 4)


def test_journal_invalide():
    with pytest.raises(ValueError):
        Journal(2, 1, 5.0, 0, [1.0], [-1])        # réparation depuis k=0
    with pytest.raises(ValueError):
        Journal(2, 1, 5.0, 0, [2.0, 1.0], [1, 1])  # dates décroissantes


def test_mv_maximise_la_vraisemblance():
    rng = np.random.default_rng(1)
    p = Parametres(6, 2, 0.4, 1.1)
    j = simuler_journal(p, 400.0, rng)
    s = statistiques(j)
    lam, mu = mv(j)

    def loglik(l, m):  # a une constante près
        return (s.n_pannes * np.log(l) - l * s.S_pannes
                + s.n_reparations * np.log(m) - m * s.S_reparations)

    for dl in (0.9, 1.1):
        for dm in (0.9, 1.1):
            assert loglik(lam, mu) > loglik(lam * dl, mu * dm)


def test_convergence_en_racine_de_T():
    p = Parametres(8, 2, 0.3, 1.0)
    rng = np.random.default_rng(2)

    def rmse(T, reps=300):
        e = [(mv(simuler_journal(p, T, rng))[0] - p.lam) / p.lam for _ in range(reps)]
        return float(np.sqrt(np.mean(np.square(e))))

    r1, r2 = rmse(100.0), rmse(400.0)
    assert 1.6 < r1 / r2 < 2.5            # quadrupler T divise l'erreur par ~2


def test_couverture_des_intervalles():
    p = Parametres(8, 2, 0.3, 1.0)
    rng = np.random.default_rng(3)
    reps, ok_w, ok_g = 400, 0, 0
    for _ in range(reps):
        j = simuler_journal(p, 300.0, rng)
        w, g = ic_asymptotique(j)["lam"], ic_gamma(j)["lam"]
        ok_w += w[0] <= p.lam <= w[1]
        ok_g += g[0] <= p.lam <= g[1]
    assert 0.92 <= ok_w / reps <= 0.98
    assert 0.92 <= ok_g / reps <= 0.99


def test_methode_delta_sur_la_disponibilite():
    p = Parametres(8, 2, 0.3, 1.0)
    rng = np.random.default_rng(4)
    vrais = mesures(p)["disponibilite"]
    estim, sigma = [], []
    for _ in range(300):
        r = ic_disponibilite(simuler_journal(p, 300.0, rng))
        estim.append(r["A"])
        sigma.append(r["ecart_type"])
    assert np.std(estim) == pytest.approx(np.mean(sigma), rel=0.2)
    assert abs(np.mean(estim) - vrais) < 3 * np.std(estim) / np.sqrt(300)


def test_duree_necessaire_coherente():
    p = Parametres(8, 2, 0.3, 1.0)
    e_service = 8 * mesures(p)["disponibilite"]
    T = duree_necessaire(p.lam, e_service, 0.05)
    rng = np.random.default_rng(5)
    err = [abs(mv(simuler_journal(p, T, rng))[0] - p.lam) / p.lam for _ in range(200)]
    assert np.mean(np.array(err) < 0.05) > 0.9      # ~95 % attendu
