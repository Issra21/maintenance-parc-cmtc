"""Régénère toutes les figures et tableaux du rapport dans `figures/` (graines fixées).

Lancement depuis la racine du dépôt :  python scripts/generer_figures.py
Option --rapide : moins de réplications (pour vérifier que tout tourne).
"""
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cmtc import decision as dec
from cmtc import experiences as exp
from cmtc import simulation as sim
from cmtc import theorie as th
from cmtc.config import charger
from cmtc.modele import Parametres

RAPIDE = "--rapide" in sys.argv
CFG = charger()
SORTIE = RACINE / "figures"
SORTIE.mkdir(exist_ok=True)
G = CFG["simulation"]["graine"]
P = Parametres(**CFG["parc"])
COUTS = dec.Couts(**CFG["couts"])
A_MIN = CFG["decision"]["A_min"]
PV = CFG["preventif"]


def enregistrer(fig, nom):
    fig.tight_layout()
    fig.savefig(SORTIE / f"{nom}.png", dpi=160)
    plt.close(fig)
    print("  ->", nom)


print("1. Loi stationnaire et disponibilité transitoire")
pi = th.pi_stationnaire(P)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
ax[0].bar(range(P.N + 1), pi, color=["#2da44e" if k <= P.c else "#cf222e" for k in range(P.N + 1)])
ax[0].set(xlabel="k (machines en panne)", ylabel="πk", title="Loi stationnaire")
g1 = th.ecart_spectral(P)
t = np.linspace(0, 10 / g1, 200)
ax[1].plot(t, th.disponibilite_transitoire(P, np.eye(P.N + 1)[0], t))
ax[1].axhline(th.mesures(P)["disponibilite"], ls="--", c="grey")
ax[1].axvline(5 / g1, ls=":", c="orange", label="chauffe 5/γ1")
ax[1].set(xlabel="t", ylabel="A(t)", title="Disponibilité depuis un parc neuf")
ax[1].legend()
enregistrer(fig, "01_theorie")

print("2. Couverture des intervalles de simulation")
n_camp = 100 if RAPIDE else CFG["simulation"]["n_campagnes"]
res = sim.campagne_couverture(P, n_camp, 10, 200.0, G)
A = res["A_theorique"]
fig, ax = plt.subplots(figsize=(10, 3.6))
for i, ic in enumerate(res["intervalles"][:80]):
    ax.plot([i, i], [ic.bas, ic.haut], c="#2da44e" if ic.contient(A) else "#cf222e")
ax.axhline(A, c="black")
w = res["couverture"]
ax.set(xlabel="campagne", ylabel="A", title=f"Couverture {100 * w.estimation:.1f} % sur {n_camp} campagnes "
       f"(Wilson [{100 * w.bas:.1f} ; {100 * w.haut:.1f}])")
enregistrer(fig, "02_couverture_simulation")

print("3. Largeur de l'intervalle en 1/sqrt(R)")
Rs = [5, 10, 20, 40, 80, 160]
larg = [sim.ic_student(sim.replications(P, R, 200.0, G + R)).demi_largeur for R in Rs]
fig, ax = plt.subplots(figsize=(5, 3.6))
ax.loglog(Rs, larg, "o-", label="demi-largeur observée")
ax.loglog(Rs, larg[0] * np.sqrt(Rs[0] / np.array(Rs)), "--", c="grey", label="référence 1/√R")
ax.set(xlabel="R (réplications)", ylabel="demi-largeur", title="Précision de la simulation")
ax.legend()
enregistrer(fig, "03_largeur_ic")

print("4. Erreur d'estimation selon T")
liste_T = [50, 100, 200, 400, 800, 1600, 3200]
err = exp.erreur_selon_T(P, liste_T, 50 if RAPIDE else 300, G)
fig, ax = plt.subplots(figsize=(5.5, 3.8))
ax.loglog(err["T"], err["erreur_lam"], "o-", c="#cf222e", label=f"λ̂ (pente {exp.pente_loglog(err['T'], err['erreur_lam']):.2f})")
ax.loglog(err["T"], err["erreur_mu"], "s-", c="#2da44e", label=f"μ̂ (pente {exp.pente_loglog(err['T'], err['erreur_mu']):.2f})")
ax.loglog(err["T"], err["erreur_lam"][0] * np.sqrt(liste_T[0] / np.array(liste_T)), "--", c="grey", label="1/√T")
ax.set(xlabel="T (durée du journal)", ylabel="erreur relative", title="Apprentissage des taux")
ax.legend()
enregistrer(fig, "04_erreur_estimation")
err.to_csv(SORTIE / "04_erreur_estimation.csv", index=False)

print("5. Couverture des intervalles d'estimation et robustesse")
exp.couverture_intervalles(P, 200.0, 200 if RAPIDE else 1000, G).to_csv(SORTIE / "05_couverture_estimation.csv", index=False)
exp.robustesse_pertes(P, 500.0, [0, 0.05, 0.1, 0.2, 0.3], 100, G).to_csv(SORTIE / "05_robustesse_pertes.csv", index=False)
exp.robustesse_non_exponentielle(P, 1000.0, 10 if RAPIDE else 30, G).to_csv(SORTIE / "05_robustesse_non_exp.csv", index=False)
print("  -> tableaux CSV 05_*")

print("6. Coût selon c")
opt = dec.optimiser_c(P.N, P.lam, P.mu, COUTS, A_MIN)
tab = opt["tableau"]
fig, ax = plt.subplots(figsize=(5.5, 3.8))
ax.plot(tab["c"], COUTS.c_tech * tab["c"], "--", label="techniciens")
ax.plot(tab["c"], COUTS.c_arret * tab["E_pannes"], "--", label="pertes")
ax.plot(tab["c"], tab["cout"], "k-o", label="total")
ax.scatter(tab["c"][tab["A"] < A_MIN], tab["cout"][tab["A"] < A_MIN], c="#cf222e", zorder=3, label=f"A < {A_MIN}")
ax.plot([opt["c_etoile"]], [opt["cout"]], "r*", ms=15)
ax.set(xlabel="c", ylabel="coût / unité de temps", title=f"c* = {opt['c_etoile']}")
ax.legend()
enregistrer(fig, "06_cout_selon_c")

print("7. Maintenance préventive : Pareto et politiques")
nus = np.round(np.arange(0, PV["nu_max"] + 1e-9, PV["nu_pas"]), 6)
g = dec.grille(P.N, PV["alpha"], PV["beta"], P.mu, COUTS, range(1, 7), nus)
front = dec.front_pareto(g)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for pol, col in zip(dec.POLITIQUES, ["grey", "#2da44e", "#bf8700"]):
    s = g[g["politique"] == pol]
    ax[0].scatter(s["cout"], s["A"], s=10, alpha=0.5, c=col, label=pol)
    if pol != "aucune":
        s2 = s[s["c"] == P.c]
        ax[1].plot(s2["nu"], s2["cout"], "o-", c=col, ms=3, label=pol)
ax[0].plot(front["cout"], front["A"], "k-", label="front de Pareto")
ax[0].axhline(A_MIN, ls="--", c="#cf222e")
ax[0].set(xlabel="coût", ylabel="A", title="Front de Pareto coût / disponibilité")
ax[0].legend(fontsize=8)
ax[1].set(xlabel="ν", ylabel="coût", title=f"Coût selon l'intensité du préventif (c = {P.c})")
ax[1].legend()
enregistrer(fig, "07_preventif")
dec.meilleures_politiques(g, A_MIN).to_csv(SORTIE / "07_meilleures_politiques.csv", index=False)

print("8. Question de recherche : décision avec des taux estimés")
reg = dec.regret_selon_T(P, COUTS, A_MIN, [10, 20, 30, 50, 100, 200, 300, 1000], 100 if RAPIDE else 500, G)
fig, ax = plt.subplots(figsize=(5.5, 3.8))
ax.semilogx(reg["T"], reg["decisions_identiques"], "o-", c="#2da44e", label="décisions identiques")
ax.semilogx(reg["T"], reg["violations"], "s-", c="#cf222e", label="contrainte violée en réalité")
ax.set(xlabel="T (durée du journal)", ylabel="proportion", title="Décider avec des taux estimés")
ax.legend()
enregistrer(fig, "08_regret")
reg.to_csv(SORTIE / "08_regret.csv", index=False)
print("Terminé :", SORTIE)
