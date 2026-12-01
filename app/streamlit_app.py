"""Interface Streamlit — Maintenance d'un parc informatique par une CMTC.

Lancement local (depuis la racine du dépôt) :  streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # pour importer cmtc

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from cmtc import decision as dec
from cmtc import experiences as exp
from cmtc import simulation as sim
from cmtc import theorie as th
from cmtc.config import charger
from cmtc.estimation import ic_disponibilite, ic_gamma, mv, statistiques
from cmtc.modele import Parametres, generateur

CFG = charger()
BLEU, VERT, ROUGE, GRIS, ORANGE = "#1f6feb", "#2da44e", "#cf222e", "#8c959f", "#bf8700"

st.set_page_config(page_title="Maintenance d'un parc — CMTC", page_icon="🖥️", layout="wide")


def figure(titre, x, y, **kw):
    fig = go.Figure(**kw)
    fig.update_layout(title=titre, xaxis_title=x, yaxis_title=y, template="plotly_white",
                      height=380, margin=dict(l=10, r=10, t=50, b=10),
                      legend=dict(orientation="h", y=-0.25))
    return fig


# ---------------------------------------------------------------------------
# Calculs mis en cache (les arguments sont des nombres, donc hachables)
# ---------------------------------------------------------------------------
@st.cache_data
def c_mesures(N, c, lam, mu):
    p = Parametres(N, c, lam, mu)
    pis = {m: th.pi_stationnaire(p, m) for m in ("fermee", "recursion", "lineaire")}
    return pis, th.mesures(p), th.ecart_spectral(p)


@st.cache_data
def c_transitoire(N, c, lam, mu, horizon):
    p = Parametres(N, c, lam, mu)
    t = np.linspace(0, horizon, 150)
    return t, th.disponibilite_transitoire(p, np.eye(N + 1)[0], t)


@st.cache_data
def c_replications(N, c, lam, mu, R, duree, graine):
    return sim.replications(Parametres(N, c, lam, mu), R, duree, graine)


@st.cache_data
def c_couverture(N, c, lam, mu, n, R, duree, graine):
    r = sim.campagne_couverture(Parametres(N, c, lam, mu), n, R, duree, graine)
    return r["A_theorique"], r["couverture"], [(i.bas, i.haut) for i in r["intervalles"]]


@st.cache_data
def c_erreur(N, c, lam, mu, liste_T, n, graine):
    return exp.erreur_selon_T(Parametres(N, c, lam, mu), list(liste_T), n, graine)


@st.cache_data
def c_couv_ic(N, c, lam, mu, T, n, graine):
    return exp.couverture_intervalles(Parametres(N, c, lam, mu), T, n, graine)


@st.cache_data
def c_robustesse(N, c, lam, mu, graine):
    p = Parametres(N, c, lam, mu)
    return (exp.robustesse_pertes(p, 500, [0, 0.05, 0.1, 0.2, 0.3], 100, graine),
            exp.robustesse_non_exponentielle(p, 1000, 20, graine))


@st.cache_data
def c_grille(N, alpha, beta, mu, couts, c_max, nu_max, nu_pas):
    nus = np.round(np.arange(0, nu_max + 1e-9, nu_pas), 6)
    return dec.grille(N, alpha, beta, mu, dec.Couts(*couts), range(1, c_max + 1), nus)


@st.cache_data
def c_regret(N, c, lam, mu, couts, A_min, liste_T, n, graine):
    return dec.regret_selon_T(Parametres(N, c, lam, mu), dec.Couts(*couts), A_min, list(liste_T), n, graine)


# ---------------------------------------------------------------------------
# Barre latérale : paramètres communs à tous les onglets
# ---------------------------------------------------------------------------
P0 = CFG["parc"]
with st.sidebar:
    st.header("Paramètres du parc")
    N = st.slider("N : nombre de machines", 1, 60, P0["N"])
    c = st.slider("c : nombre de techniciens", 1, N, min(P0["c"], N))
    lam = st.number_input("λ : taux de panne d'une machine", 0.001, 10.0, float(P0["lam"]), 0.01, format="%.3f")
    mu = st.number_input("μ : taux de réparation d'un technicien", 0.01, 50.0, float(P0["mu"]), 0.1, format="%.3f")
    graine = st.number_input("Graine aléatoire", 0, 10**6, CFG["simulation"]["graine"])
    st.caption(f"ρ = λ/μ = {lam / mu:.3f}. Unité de temps arbitraire (par exemple le jour).")
p = Parametres(N, c, lam, mu)
pis, mes, gamma1 = c_mesures(N, c, lam, mu)

st.title("🖥️ Maintenance d'un parc informatique")
st.caption("Chaîne de Markov à temps continu · modèle du réparateur M/M/c//N · "
           "théorie, simulation, apprentissage des taux et décision")

onglets = st.tabs(["Modèle", "Théorie", "Simulation", "Apprentissage", "Décision"])

# ===========================================================================
with onglets[0]:
    st.subheader("Un processus de naissance et de mort")
    st.markdown(
        "L'état **k** est le nombre de machines en panne (k = 0, …, N). Les machines étant identiques, "
        "on passe de 2^N configurations à N + 1 états.\n\n"
        "- k → k+1 au taux **λₖ = (N − k) λ** : une des N − k machines en service tombe en panne ;\n"
        "- k → k−1 au taux **μₖ = min(k, c) μ** : chaque technicien occupé répare une machine.")
    k = np.arange(N + 1)
    taux = pd.DataFrame({"k": k, "λₖ (panne)": (N - k) * lam, "μₖ (réparation)": np.minimum(k, c) * mu})
    col1, col2 = st.columns([1, 1])
    with col1:
        fig = figure("Taux de transition selon l'état", "k = machines en panne", "taux")
        fig.add_bar(x=k, y=taux["λₖ (panne)"], name="λₖ = (N−k)λ", marker_color=ROUGE)
        fig.add_bar(x=k, y=taux["μₖ (réparation)"], name="μₖ = min(k,c)μ", marker_color=VERT)
        st.plotly_chart(fig, width="stretch")
    with col2:
        st.markdown("**Matrice génératrice Q**" + (" (aperçu des 12 premiers états)" if N > 11 else ""))
        Q = generateur(p)
        st.dataframe(pd.DataFrame(Q[:12, :12]).style.format("{:.3f}"))
        st.caption(f"Lignes de somme nulle : {np.allclose(Q.sum(axis=1), 0)}")

# ===========================================================================
with onglets[1]:
    st.subheader("Régime stationnaire et régime transitoire")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Disponibilité A = E[N−k]/N", f"{100 * mes['disponibilite']:.2f} %")
    m2.metric("Machines en panne E[k]", f"{mes['E_pannes']:.3f}")
    m3.metric("Utilisation des techniciens", f"{100 * mes['utilisation']:.1f} %")
    m4.metric("Écart spectral γ₁", f"{gamma1:.3f}", help="Vitesse de convergence vers π ; chauffe = 5/γ₁")

    ecart = max(np.abs(pis["fermee"] - pis["recursion"]).max(), np.abs(pis["fermee"] - pis["lineaire"]).max())
    st.caption(f"Trois méthodes pour π (forme fermée, récursion, πQ = 0) : écart maximal {ecart:.1e}. "
               f"Conservation du flux : {mes['debit_pannes']:.6f} pannes = {mes['debit_reparations']:.6f} "
               f"réparations par unité de temps.")
    col1, col2 = st.columns(2)
    with col1:
        fig = figure("Loi stationnaire π", "k = machines en panne", "πₖ")
        fig.add_bar(x=np.arange(N + 1), y=pis["fermee"],
                    marker_color=[VERT if x <= c else ROUGE for x in range(N + 1)], name="πₖ")
        fig.add_vline(x=c + 0.5, line_dash="dash", line_color=GRIS,
                      annotation_text="au-delà : des machines attendent")
        st.plotly_chart(fig, width="stretch")
    with col2:
        horizon = st.slider("Horizon du régime transitoire", 1.0, 100.0, float(round(8 / gamma1, 1)))
        t, A_t = c_transitoire(N, c, lam, mu, horizon)
        fig = figure("Disponibilité A(t) en partant d'un parc neuf", "t", "A(t)")
        fig.add_scatter(x=t, y=A_t, name="A(t) = 1 − E[k(t)]/N", line_color=BLEU)
        fig.add_hline(y=mes["disponibilite"], line_dash="dash", line_color=GRIS, annotation_text="A stationnaire")
        fig.add_vline(x=5 / gamma1, line_dash="dot", line_color=ORANGE, annotation_text="5/γ₁")
        st.plotly_chart(fig, width="stretch")

    st.markdown("**Effet du nombre de techniciens et de ρ**")
    rhos = [0.05, 0.1, 0.2, 0.4]
    fig = figure("Disponibilité selon c, pour plusieurs valeurs de ρ", "c", "A")
    for r_ in rhos:
        fig.add_scatter(x=list(range(1, N + 1)),
                        y=[c_mesures(N, cc, r_ * mu, mu)[1]["disponibilite"] for cc in range(1, N + 1)],
                        mode="lines+markers", name=f"ρ = {r_}")
    st.plotly_chart(fig, width="stretch")
    st.caption("La disponibilité sature vite : au-delà de quelques techniciens, elle tend vers 1/(1+ρ), "
               "la limite où chaque panne est réparée immédiatement.")

# ===========================================================================
with onglets[2]:
    st.subheader("Simulation de Gillespie et intervalles de confiance")
    st.markdown("À l'état k : temps de séjour ~ Exp(λₖ + μₖ), puis panne avec probabilité λₖ/(λₖ + μₖ), "
                "sinon réparation. Chaque réplication est indépendante, avec une chauffe de 5/γ₁ "
                f"= {5 / gamma1:.2f} unités de temps.")
    col1, col2, col3 = st.columns(3)
    R = col1.slider("R : réplications", 5, 200, CFG["simulation"]["R"])
    duree = col2.number_input("Durée simulée par réplication (après chauffe)", 10.0, 20000.0,
                              float(CFG["simulation"]["duree"]), 50.0)
    T_traj = col3.number_input("Durée de la trajectoire affichée", 5.0, 2000.0, 60.0, 5.0)

    j = sim.simuler(p, T_traj, np.random.default_rng(graine))
    debuts, ks = sim.etats(j)
    fig = figure("Une trajectoire simulée", "t", "k(t) = machines en panne")
    fig.add_scatter(x=np.append(debuts, T_traj), y=np.append(ks, ks[-1]), line_shape="hv", line_color=BLEU, name="k(t)")
    fig.add_hline(y=c, line_dash="dash", line_color=GRIS, annotation_text="c techniciens")
    st.plotly_chart(fig, width="stretch")

    x = c_replications(N, c, lam, mu, R, duree, graine)
    ic = sim.ic_student(x)
    a1, a2, a3 = st.columns(3)
    a1.metric("A théorique", f"{mes['disponibilite']:.4f}")
    a2.metric("A simulée (moyenne)", f"{ic.estimation:.4f}", f"{ic.estimation - mes['disponibilite']:+.4f}")
    a3.metric("IC de Student à 95 %", f"[{ic.bas:.4f} ; {ic.haut:.4f}]",
              "contient la théorie" if ic.contient(mes["disponibilite"]) else "ne contient pas la théorie",
              delta_color="normal" if ic.contient(mes["disponibilite"]) else "inverse")

    st.markdown("**Campagne de couverture** : on répète l'estimation de nombreuses fois ; la valeur théorique "
                "doit être dans l'intervalle environ 95 % du temps.")
    b1, b2 = st.columns(2)
    n_camp = b1.select_slider("Nombre de campagnes", [50, 100, 200, 500, 1000], 200)
    R_camp = b2.select_slider("Réplications par campagne", [5, 10, 20, 40], 10)
    if st.button("▶ Lancer la campagne", type="primary"):
        A_th, couv, ics = c_couverture(N, c, lam, mu, n_camp, R_camp, 200.0, graine)
        st.success(f"Couverture observée : **{100 * couv.estimation:.1f} %** "
                   f"(intervalle de Wilson [{100 * couv.bas:.1f} % ; {100 * couv.haut:.1f} %]).")
        montres = ics[:60]
        fig = figure("60 premiers intervalles de confiance", "campagne", "A")
        for i, (lo, hi) in enumerate(montres):
            fig.add_scatter(x=[i, i], y=[lo, hi], mode="lines", showlegend=False,
                            line_color=VERT if lo <= A_th <= hi else ROUGE)
        fig.add_hline(y=A_th, line_color="black", annotation_text="A théorique")
        st.plotly_chart(fig, width="stretch")

# ===========================================================================
with onglets[3]:
    st.subheader("Apprendre λ et μ à partir d'un journal de pannes")
    st.markdown("Un journal enregistre l'état initial, la date de chaque événement et son sens "
                "(+1 panne, −1 réparation). Les estimateurs du maximum de vraisemblance sont "
                "**λ̂ = pannes / exposition aux pannes** et **μ̂ = réparations / exposition aux réparations**.")
    T_j = st.select_slider("Durée du journal T", [10, 30, 100, 300, 1000, 3000, 10000], 300)
    jr = exp.journal_stationnaire(p, T_j, np.random.default_rng(graine))
    s = statistiques(jr)
    lam_h, mu_h = mv(jr)
    icg = ic_gamma(jr)
    icA = ic_disponibilite(jr)
    d1, d2, d3 = st.columns(3)
    d1.metric("λ̂", f"{lam_h:.4f}", f"vrai λ = {lam}", delta_color="off")
    d1.caption(f"{s.n_pannes} pannes / exposition {s.S_pannes:.1f} · IC 95 % [{icg['lam'][0]:.4f} ; {icg['lam'][1]:.4f}]")
    d2.metric("μ̂", f"{mu_h:.4f}", f"vrai μ = {mu}", delta_color="off")
    d2.caption(f"{s.n_reparations} réparations / exposition {s.S_reparations:.1f} · IC 95 % [{icg['mu'][0]:.4f} ; {icg['mu'][1]:.4f}]")
    d3.metric("Disponibilité estimée", f"{icA['A']:.4f}", f"vraie : {mes['disponibilite']:.4f}", delta_color="off")
    d3.caption(f"IC 95 % (méthode delta) [{icA['ic'][0]:.4f} ; {icA['ic'][1]:.4f}]")
    with st.expander("Voir le début du journal"):
        st.dataframe(pd.DataFrame({"date": jr.temps[:50], "sens": np.where(jr.sens[:50] > 0, "panne", "réparation")}))

    st.markdown("**Erreur relative selon la durée du journal** (pente −1/2 attendue en échelle log-log)")
    liste_T = (50, 100, 200, 400, 800, 1600, 3200)
    err = c_erreur(N, c, lam, mu, liste_T, 200, graine)
    fig = figure("Erreur relative quadratique moyenne", "T (échelle log)", "erreur relative (échelle log)")
    fig.add_scatter(x=err["T"], y=err["erreur_lam"], mode="lines+markers", name=f"λ̂ (pente {exp.pente_loglog(err['T'], err['erreur_lam']):.2f})", line_color=ROUGE)
    fig.add_scatter(x=err["T"], y=err["erreur_mu"], mode="lines+markers", name=f"μ̂ (pente {exp.pente_loglog(err['T'], err['erreur_mu']):.2f})", line_color=VERT)
    ref = err["erreur_lam"].iloc[0] * np.sqrt(err["T"].iloc[0] / err["T"])
    fig.add_scatter(x=err["T"], y=ref, mode="lines", name="référence 1/√T", line_dash="dash", line_color=GRIS)
    fig.update_xaxes(type="log")
    fig.update_yaxes(type="log")
    st.plotly_chart(fig, width="stretch")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Couverture des intervalles** (1 000 journaux de durée 200)")
        st.dataframe(c_couv_ic(N, c, lam, mu, 200.0, 1000, graine).style.format(
            {"couverture": "{:.3f}", "wilson_bas": "{:.3f}", "wilson_haut": "{:.3f}"}))
    pertes, nonexp = c_robustesse(N, c, lam, mu, graine)
    with col2:
        st.markdown("**Robustesse : pannes non enregistrées**")
        st.dataframe(pertes.style.format(precision=4))
        st.caption("Chaque panne oubliée fait baisser λ̂ d'autant : la disponibilité est surestimée.")
    st.markdown("**Robustesse : réparations non exponentielles** (même durée moyenne 1/μ)")
    st.dataframe(nonexp.style.format(precision=4))
    st.caption("μ̂ reste correct (il estime 1 / durée moyenne), mais la disponibilité réelle s'écarte "
               "un peu de la prédiction de la CMTC quand la variabilité des réparations change.")

# ===========================================================================
with onglets[4]:
    st.subheader("Décision : combien de techniciens, et quelle maintenance préventive ?")
    K = CFG["couts"]
    e1, e2, e3, e4 = st.columns(4)
    c_tech = e1.number_input("Coût d'un technicien", 0.0, 10000.0, K["c_tech"], 5.0)
    c_arret = e2.number_input("Perte par machine en panne", 0.0, 10000.0, K["c_arret"], 5.0)
    c_prev = e3.number_input("Coût d'une intervention préventive", 0.0, 10000.0, K["c_prev"], 1.0)
    A_min = e4.slider("Disponibilité minimale A_min", 0.0, 1.0, CFG["decision"]["A_min"], 0.01)
    couts = (c_tech, c_arret, c_prev)
    st.latex(r"\min\ C = c_{tech}\,c + c_{arr\hat et}\,E[k] + c_{pr\acute ev}\times\text{interventions}"
             r"\quad\text{sous}\quad A \ge A_{min}")

    st.markdown("#### 1. Nombre de techniciens (modèle de base)")
    opt = dec.optimiser_c(N, lam, mu, dec.Couts(*couts), A_min)
    tab = opt["tableau"]
    if opt["c_etoile"] is None:
        st.error(f"Aucun c ne respecte A ≥ {A_min:.2f} : la disponibilité ne peut pas dépasser "
                 f"1/(1+ρ) = {1 / (1 + lam / mu):.4f}.")
    else:
        st.success(f"c* = **{opt['c_etoile']}** technicien(s) : coût {opt['cout']:.2f}, disponibilité {100 * opt['A']:.2f} %.")
    fig = figure("Coût moyen selon c", "c", "coût par unité de temps")
    fig.add_scatter(x=tab["c"], y=c_tech * tab["c"], name="techniciens", line_dash="dash")
    fig.add_scatter(x=tab["c"], y=c_arret * tab["E_pannes"], name="pertes dues aux pannes", line_dash="dash")
    fig.add_scatter(x=tab["c"], y=tab["cout"], mode="lines+markers", name="coût total", line_color="black",
                    marker_color=[VERT if a >= A_min else ROUGE for a in tab["A"]])
    st.plotly_chart(fig, width="stretch")
    st.caption("Points rouges : c ne respecte pas la contrainte de disponibilité.")

    st.markdown("#### 2. Maintenance préventive")
    PV = CFG["preventif"]
    f1, f2, f3 = st.columns(3)
    alpha = f1.number_input("α : saine → dégradée", 0.001, 10.0, PV["alpha"], 0.05)
    beta = f2.number_input("β : dégradée → en panne", 0.001, 10.0, PV["beta"], 0.05)
    nu_max = f3.number_input("ν maximal étudié", 0.1, 20.0, PV["nu_max"], 0.5)
    st.caption(f"Durée de vie moyenne d'une machine sans préventif : 1/α + 1/β = {1 / alpha + 1 / beta:.2f} "
               f"(le modèle de base utilise 1/λ = {1 / lam:.2f}).")
    if N > 30:
        st.warning("L'extension préventive a environ N²/2 états : limitée à N ≤ 30 dans l'interface.")
    else:
        g = c_grille(N, alpha, beta, mu, couts, min(N, 6), nu_max, PV["nu_pas"])
        best = dec.meilleures_politiques(g, A_min)
        if best.empty:
            st.error("Aucune combinaison ne respecte la contrainte.")
        else:
            st.dataframe(best[["politique", "c", "nu", "A", "E_pannes", "interventions", "cout"]]
                         .style.format(precision=3), width="stretch")
        col1, col2 = st.columns(2)
        with col1:
            front = dec.front_pareto(g)
            fig = figure("Front de Pareto coût / disponibilité", "coût", "disponibilité A")
            couleurs = {"aucune": GRIS, "conditionnelle": VERT, "périodique": ORANGE}
            for pol in dec.POLITIQUES:
                sous = g[g["politique"] == pol]
                fig.add_scatter(x=sous["cout"], y=sous["A"], mode="markers", name=pol,
                                marker=dict(color=couleurs[pol], size=6, opacity=0.5),
                                text=[f"c={cc}, ν={nn:.1f}" for cc, nn in zip(sous["c"], sous["nu"])])
            fig.add_scatter(x=front["cout"], y=front["A"], mode="lines+markers", name="front de Pareto",
                            line_color="black")
            fig.add_hline(y=A_min, line_dash="dash", line_color=ROUGE, annotation_text="A_min")
            st.plotly_chart(fig, width="stretch")
        with col2:
            c_aff = st.slider("c pour la courbe ci-dessous", 1, min(N, 6), min(2, N))
            fig = figure(f"Coût selon ν (c = {c_aff})", "ν (intensité du préventif)", "coût")
            for pol in ("conditionnelle", "périodique"):
                sous = g[(g["politique"] == pol) & (g["c"] == c_aff)]
                fig.add_scatter(x=sous["nu"], y=sous["cout"], mode="lines+markers", name=pol, line_color=couleurs[pol])
            st.plotly_chart(fig, width="stretch")
        st.caption("Conditionnelle : on ne remet à neuf que les machines détectées dégradées. Périodique : on "
                   "intervient sur toutes les machines en service, donc beaucoup d'interventions inutiles.")

    st.markdown("#### 3. Décider avec des taux estimés (question de recherche)")
    st.markdown("Quelle durée de journal faut-il pour que la décision prise avec λ̂ et μ̂ soit la même "
                "qu'avec les vrais taux ?")
    if st.button("▶ Lancer l'expérience (200 journaux par durée)"):
        reg = c_regret(N, c, lam, mu, couts, A_min, (10, 30, 100, 300, 1000, 3000), 200, graine)
        fig = figure("Qualité de la décision selon la durée du journal", "T (échelle log)", "proportion")
        fig.add_scatter(x=reg["T"], y=reg["decisions_identiques"], mode="lines+markers", name="décisions identiques", line_color=VERT)
        fig.add_scatter(x=reg["T"], y=reg["violations"], mode="lines+markers", name="contrainte violée en réalité", line_color=ROUGE)
        fig.update_xaxes(type="log")
        st.plotly_chart(fig, width="stretch")
        st.dataframe(reg.style.format(precision=3))
