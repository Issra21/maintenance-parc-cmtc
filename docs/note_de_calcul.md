---
title: "Note de calcul — Maintenance d'un parc informatique (CMTC n°3)"
subtitle: "Modèle mathématique, résolution analytique, estimation des taux"
author: "Etienne — Master MRIR, FSG — Projet de Modélisation probabiliste"
date: "28 novembre 2026"
lang: fr
---

**Objet.** Cette note fixe les résultats mathématiques sur lesquels reposent le code (`theorie.py`, `estimation.py`) et le travail d'Issra (simulation, optimisation, interface). Chaque formule est reprise par un test automatique (§8).

# 1. Modèle et agrégation des états

Un parc compte $N$ machines identiques et $c$ techniciens. Chaque machine en service tombe en panne après une durée de loi $\mathrm{Exp}(\lambda)$. Chaque technicien occupé répare une machine en une durée de loi $\mathrm{Exp}(\mu)$. Toutes les durées sont indépendantes. On pose $\rho=\lambda/\mu$.

**État individuel.** $X(t)\in\{0,1\}^N$ ($1$ = en panne), soit $2^N$ états. Quand $k$ machines sont en panne, les $\min(k,c)$ techniciens occupés réparent chacun une machine, choisie uniformément parmi les machines en panne.

**Lemme 1 (agrégation).** Le nombre de machines en panne $K(t)=|X(t)|$ est une chaîne de Markov à temps continu sur $\{0,\dots,N\}$, de taux
$$\lambda_k=(N-k)\,\lambda\quad(k\to k+1),\qquad \mu_k=\min(k,c)\,\mu\quad(k\to k-1).$$

*Preuve.* Depuis une configuration $x$ avec $|x|=k$, chacune des $N-k$ machines en service tombe en panne au taux $\lambda$ : le taux total vers $\{|y|=k+1\}$ vaut $(N-k)\lambda$. Les $\min(k,c)$ réparations se produisent au taux total $\min(k,c)\mu$ vers $\{|y|=k-1\}$. Ces taux ne dépendent de $x$ que par $k$ : le critère de Dynkin (agrégation forte, Kemeny et Snell) donne le résultat. $\square$

On passe de $2^N$ à $N+1$ états. La matrice génératrice $Q$ est tridiagonale : $q_{k,k+1}=\lambda_k$, $q_{k,k-1}=\mu_k$, $q_{kk}=-(\lambda_k+\mu_k)$.

**Ergodicité.** La chaîne est finie et irréductible ($\lambda_k>0$ pour $k<N$, $\mu_k>0$ pour $k>0$) : il existe une unique loi stationnaire $\pi$ et $p(t)\to\pi$ pour toute loi initiale.

# 2. Loi stationnaire

**Théorème 2.** Pour un processus de naissance et de mort, $\pi$ vérifie les équations de coupe $\pi_k\lambda_k=\pi_{k+1}\mu_{k+1}$ ($0\le k<N$), d'où
$$\pi_k=\pi_0\prod_{j=0}^{k-1}\frac{\lambda_j}{\mu_{j+1}}
=\begin{cases}\pi_0\binom{N}{k}\rho^{k}, & k\le c,\\[2mm]
\pi_0\dfrac{N!}{(N-k)!\,c!}\,\dfrac{\rho^{k}}{c^{\,k-c}}, & k\ge c,\end{cases}
\qquad \pi_0=\Big(\sum_{k=0}^{N}\pi_k/\pi_0\Big)^{-1}.$$

*Preuve.* Le flux d'une coupe entre $\{0..k\}$ et $\{k+1..N\}$ est nul en régime stationnaire (équilibre global appliqué à cet ensemble), ce qui donne les équations de coupe. Pour $k\le c$, $\prod_{j<k}\frac{(N-j)\rho}{j+1}=\binom Nk\rho^k$. Pour $k>c$, on multiplie par $\prod_{j=c}^{k-1}\frac{(N-j)\rho}{c}=\frac{(N-c)!}{(N-k)!}\frac{\rho^{k-c}}{c^{k-c}}$, ce qui redonne la seconde ligne. $\square$

**Cas particuliers (utilisés comme tests).**

- $c\ge N$ : $\pi_k=\binom Nk\frac{\rho^k}{(1+\rho)^N}$. Chaque machine a son propre technicien et les machines sont indépendantes, de disponibilité $1/(1+\rho)$.
- $N=1$ : $A=\mu/(\lambda+\mu)$.
- $c=1$ : $\pi_k\propto\frac{N!}{(N-k)!}\rho^k$ (modèle du réparateur unique).

**Trois méthodes indépendantes.** (i) la forme fermée ci-dessus, calculée en échelle logarithmique pour éviter les dépassements ; (ii) la récursion $\pi_{k+1}=\pi_k\lambda_k/\mu_{k+1}$ puis normalisation ; (iii) la résolution du système linéaire $\pi Q=0$, $\sum\pi_k=1$ (une équation de $\pi Q=0$ est remplacée par la normalisation). Les trois doivent concorder à $10^{-12}$ près.

# 3. Mesures de performance

| Mesure | Définition |
|---|---|
| Nombre moyen de machines en panne | $E[K]=\sum_k k\pi_k$ |
| Disponibilité moyenne | $A=1-E[K]/N$ |
| Disponibilité de service (au moins $m$ machines) | $P(K\le N-m)=\sum_{k\le N-m}\pi_k$ |
| Utilisation des techniciens | $U=E[\min(K,c)]/c$ |
| Débit de réparations | $\theta=\mu\,E[\min(K,c)]$ |

**Proposition 3 (conservation du flux).** $\lambda\,E[N-K]=\mu\,E[\min(K,c)]=\theta$.

*Preuve.* On somme les équations de coupe : $\sum_k\pi_k\lambda_k=\sum_k\pi_{k+1}\mu_{k+1}=\sum_k\pi_k\mu_k$ car $\mu_0=0$. $\square$

*Conséquences.* $U=\theta/(c\mu)$ ; par la loi de Little, le temps moyen passé en panne (attente puis réparation) est $W=E[K]/\theta=E[K]/\big(\lambda(N-E[K])\big)$. Ces identités servent de test de cohérence.

# 4. Régime transitoire

L'équation de Kolmogorov progressive $p'(t)=p(t)Q$ donne
$$p(t)=p(0)\,e^{Qt},\qquad A(t)=1-\frac{1}{N}\sum_k k\,p_k(t).$$

**Calcul.** Par `scipy.linalg.expm` (matrice de taille $N+1$). Variante stable par uniformisation : avec $\Lambda\ge\max_k(\lambda_k+\mu_k)$ et $P=I+Q/\Lambda$,
$$p(t)=\sum_{n\ge0}e^{-\Lambda t}\frac{(\Lambda t)^n}{n!}\,p(0)P^n .$$

**Vitesse de convergence.** La chaîne est réversible : $D^{1/2}QD^{-1/2}$ ($D=\mathrm{diag}(\pi)$) est symétrique, donc les valeurs propres de $-Q$ sont réelles : $0=\gamma_0<\gamma_1\le\dots$. La distance à $\pi$ décroît en $e^{-\gamma_1 t}$, avec un temps de relaxation $1/\gamma_1$. **Conséquence pour la simulation :** la période de chauffe doit dépasser quelques $1/\gamma_1$ (par exemple $5/\gamma_1$, qui laisse un biais initial de l'ordre de $e^{-5}\approx0{,}7\,\%$).

# 5. Estimation des taux par maximum de vraisemblance

**Données.** Une trajectoire observée sur $[0,T]$ : état initial $k_0$, dates d'événements $t_1<\dots<t_n$ et leur sens (panne ou réparation). Le journal est décrit par le contrat `Journal` (`journal.py`).

**Vraisemblance.** Pour une CMTC, la densité d'une trajectoire est $\prod_i q(x_{i-1},x_i)\,\exp\!\big(-\int_0^T q(x(t))\,dt\big)$, où $q$ est le taux de sortie. Ici, un saut vers $k+1$ contribue $(N-k)\lambda$, un saut vers $k-1$ contribue $\min(k,c)\mu$ et $q=(N-k)\lambda+\min(k,c)\mu$. Donc
$$\ell(\lambda,\mu)=n_f\log\lambda-\lambda S_f+n_r\log\mu-\mu S_r+\text{cste},$$
$$n_f=\#\text{pannes},\quad n_r=\#\text{réparations},\quad S_f=\!\int_0^T\!(N-K(t))\,dt,\quad S_r=\!\int_0^T\!\min(K(t),c)\,dt .$$
La constante ne dépend pas des paramètres. $(n_f,n_r,S_f,S_r)$ est une statistique suffisante ; on la calcule en sommant sur les intervalles entre événements.

**Estimateur.** $\ell$ est strictement concave (dérivée seconde $-n_f/\lambda^2<0$), d'où l'unique maximum
$$\boxed{\hat\lambda=\frac{n_f}{S_f},\qquad \hat\mu=\frac{n_r}{S_r}}$$

**Propriétés.** Le processus $N_f(t)-\lambda S_f(t)$ est une martingale. Par le théorème ergodique, $S_f(T)/T\to s_f=N\!A$ et $S_r(T)/T\to s_r=E_\pi[\min(K,c)]$ presque sûrement, donc $\hat\lambda\to\lambda$ et $\hat\mu\to\mu$. Par le théorème central limite pour martingales,
$$\sqrt T(\hat\lambda-\lambda)\Rightarrow\mathcal N\!\big(0,\ \lambda/s_f\big),\qquad
\sqrt T(\hat\mu-\mu)\Rightarrow\mathcal N\!\big(0,\ \mu/s_r\big),$$
et les deux estimateurs sont asymptotiquement indépendants (la matrice de Fisher est diagonale). L'erreur relative est donc de l'ordre de $1/\sqrt{n_f}$, c'est-à-dire de $1/\sqrt T$.

**Intervalles de confiance à $1-\alpha$.**

- *Wald* : $\hat\lambda\big(1\pm z_{1-\alpha/2}/\sqrt{n_f}\big)$, de même pour $\mu$ avec $n_r$.
- *Khi-deux (type Garwood)* : $\Big[\dfrac{\chi^2_{\alpha/2}(2n_f)}{2S_f},\ \dfrac{\chi^2_{1-\alpha/2}(2n_f+2)}{2S_f}\Big]$. Exact pour une exposition $S_f$ fixée ; l'exposition étant ici aléatoire, il est approché. La couverture est vérifiée par simulation (§8).

**Propagation à la disponibilité.** $A$ ne dépend de $(\lambda,\mu)$ que par $\rho$. Avec $\hat\rho=\hat\lambda/\hat\mu$ et la méthode delta,
$$\operatorname{Var}\big(\log\hat\rho\big)\approx\frac1{n_f}+\frac1{n_r},\qquad
\operatorname{Var}(\hat A)\approx\big(\rho\,A'(\rho)\big)^2\Big(\frac1{n_f}+\frac1{n_r}\Big).$$

**Durée de journal nécessaire.** Pour une erreur relative d'environ $\varepsilon$ sur $\lambda$ à 95 % : $1{,}96/\sqrt{n_f}\le\varepsilon$, soit
$$T\ \ge\ \frac{z^2}{\varepsilon^2\,\lambda\,N A}.$$

**Limites.** (i) Si une fraction $q$ des événements est perdue indépendamment, $\hat\lambda\to(1-q)\lambda$ : biais corrigeable si $q$ est connu. (ii) Si les durées de réparation ne sont pas exponentielles, le modèle est mal spécifié ; on étudie par simulation l'erreur induite (volet recherche).

# 6. Exemple numérique

$N=10$, $\lambda=0{,}1$, $\mu=1$ (donc $\rho=0{,}1$).

| $c$ | $A$ | Utilisation $U$ | $\gamma_1$ |
|---|---|---|---|
| 1 | 0,7854 | 0,7854 | 0,200 |
| 2 | 0,8961 | 0,4481 | 0,600 |
| 3 | 0,9076 | 0,3025 | 0,994 |
| 4 | 0,9090 | 0,2272 | 1,090 |

Pour $c=2$ : $\pi_0=\pi_1=0{,}3680$, $\pi_2=0{,}1656$, $\pi_3=0{,}0662$, $E[K]=1{,}0386$, $A=0{,}8961$, $\theta=0{,}8961$ pannes (et réparations) par unité de temps. Le passage de $c=1$ à $c=2$ gagne 11 points de disponibilité ; passer de $c=3$ à $c=4$ n'en gagne que 0,1 : les rendements sont décroissants. Pour estimer $\lambda$ à 5 % près à 95 %, il faut $T\approx1\,715$ unités de temps (environ 1 540 pannes observées).

# 7. Éléments mathématiques pour Issra

**Simulation de Gillespie (axe 2).** À l'état $k$, le taux total est $q_k=\lambda_k+\mu_k$. Le temps de séjour suit $\mathrm{Exp}(q_k)$ ; le saut est $k\to k+1$ avec probabilité $\lambda_k/q_k$, sinon $k\to k-1$. La disponibilité d'une réplication est la moyenne temporelle de $(N-K(t))/N$ sur $[t_0,T]$, avec $t_0\ge5/\gamma_1$ (§4).

**Intervalle de confiance.** Pour $R$ réplications indépendantes $\bar A_1,\dots,\bar A_R$ : $\ \bar A\pm t_{R-1,\,1-\alpha/2}\,s/\sqrt R$, où $s$ est l'écart type empirique. Pour une proportion $\hat p$ sur $n$ réplications (régime transitoire, $P(K(t)=k)$), intervalle de Wilson :
$$\frac{\hat p+\frac{z^2}{2n}\pm z\sqrt{\frac{\hat p(1-\hat p)}n+\frac{z^2}{4n^2}}}{1+z^2/n}.$$

**Optimisation de la taille de l'équipe (axe 4).** Avec les coûts $c_T$ (par technicien) et $c_D$ (par machine en panne et par unité de temps) :
$$\min_{c\in\{1,\dots,N\}}\ C(c)=c_T\,c+c_D\,E_c[K]\quad\text{sous}\quad A(c)\ge A_{\min}.$$
$A(c)$ croît avec $c$ : l'ensemble admissible est de la forme $\{c\ge c_{\min}\}$. On évalue les $N$ valeurs par la forme fermée (aucune convexité n'est supposée). Le *regret* d'une décision $\hat c$ prise avec des taux estimés est $C(\hat c;\theta^*)-C(c^*;\theta^*)$, calculé avec les vrais taux $\theta^*$.

**Extension préventive (à valider avec l'équipe).** États $(n_s,n_d,n_p)$ = machines saines, dégradées, en panne, avec $n_s+n_d+n_p=N$, soit $(N+1)(N+2)/2$ états. Transitions : $(n_s,n_d,n_p)\to(n_s-1,n_d+1,n_p)$ au taux $\alpha n_s$ ; $\to(n_s,n_d-1,n_p+1)$ au taux $\beta n_d$ (panne) ; $\to(n_s+1,n_d-1,n_p)$ au taux $\nu n_d$ (remise à neuf préventive, hors capacité des $c$ techniciens pour rester simple) ; $\to(n_s+1,n_d,n_p-1)$ au taux $\min(n_p,c)\mu$ (réparation). Il n'y a pas de forme fermée : $\pi$ se calcule par $\pi Q=0$, validée par simulation. Le coût devient $c_Tc+c_DE[n_p]+c_{\text{prév}}\nu E[n_d]$.

# 8. Correspondance avec les tests

| Résultat | Test (`tests/`) |
|---|---|
| Lemme 1 : $Q$ génératrice (lignes de somme nulle) | `test_generateur_lignes_somment_zero` |
| Théorème 2 : trois méthodes concordent à $10^{-12}$ | `test_trois_methodes_concordent`, `test_pi_est_une_loi_et_verifie_piQ_nul` |
| Cas $c\ge N$, $N=1$, calcul à la main | `test_cas_c_superieur_ou_egal_N_binomiale`, `test_cas_N1`, `test_cas_N2_c1_calcul_a_la_main` |
| Proposition 3 : conservation du flux | `test_conservation_du_flux` |
| Monotonie en $c$ et en $\rho$, grand parc | `test_disponibilite_croit_avec_c_et_decroit_avec_rho`, `test_stabilite_numerique_grand_parc` |
| §4 : convergence, écart spectral | `test_transitoire_converge_vers_pi`, `test_ecart_spectral_pilote_la_decroissance`, `test_disponibilite_transitoire_monotone_depuis_parc_neuf` |
| §5 : statistiques et EMV | `test_statistiques_journal_a_la_main`, `test_mv_maximise_la_vraisemblance` |
| §5 : vitesse $1/\sqrt T$ | `test_convergence_en_racine_de_T` |
| §5 : couverture des intervalles | `test_couverture_des_intervalles` |
| §5 : méthode delta, durée nécessaire | `test_methode_delta_sur_la_disponibilite`, `test_duree_necessaire_coherente` |

Commande : `python -m pytest -q` (19 tests, tous réussis à la date de la note).
