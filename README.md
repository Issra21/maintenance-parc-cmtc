# Maintenance d'un parc informatique par une chaîne de Markov à temps continu

Projet de Modélisation probabiliste (Master MRIR, FSG), sujet CMTC n°3.
Binôme : Etienne Goudjanoussi · Issra Saidi.

**Problématique.** Un parc de N machines est entretenu par c techniciens. Combien de techniciens, et quelle
politique de maintenance préventive, minimisent le coût total sous une contrainte de disponibilité, lorsque les
taux de panne et de réparation ne sont connus qu'à travers un journal d'événements ?

## Modèle

État k = nombre de machines en panne (k = 0, …, N). Processus de naissance et de mort
(modèle du réparateur, file M/M/c//N) :

- k → k+1 au taux λₖ = (N − k) λ ;
- k → k−1 au taux μₖ = min(k, c) μ.

La loi stationnaire a une forme fermée (voir [la note de calcul](docs/note_de_calcul.md)).
Extension préventive : états (saines, dégradées), environ N²/2 états, résolue par πQ = 0.

## Organisation du dépôt

| Module | Fichier | Contenu | Responsable |
| --- | --- | --- | --- |
| 1. Modèle | `cmtc/modele.py` | paramètres, taux, générateur Q | Etienne |
| 2. Théorie | `cmtc/theorie.py` | π par trois méthodes, mesures, régime transitoire, écart spectral | Etienne |
| 3. Simulation | `cmtc/simulation.py` | Gillespie écrit à la main, chauffe 5/γ₁, réplications, IC de Student et de Wilson, couverture | Issra |
| 4. Apprentissage | `cmtc/journal.py`, `cmtc/estimation.py`, `cmtc/experiences.py` | format du journal, maximum de vraisemblance, intervalles (Etienne) ; journaux simulés, erreur selon T, couverture, robustesse (Issra) | Etienne + Issra |
| 5. Décision | `cmtc/decision.py` | choix de c sous A ≥ A_min, extension préventive, trois politiques, front de Pareto, sensibilité, regret | Issra (formulation : Etienne) |
| 6. Interface | `app/streamlit_app.py` | 5 onglets : Modèle, Théorie, Simulation, Apprentissage, Décision | Issra |

Autres fichiers : `config.toml` (paramètres de référence), `scripts/generer_figures.py` (toutes les figures du
rapport dans `figures/`), `tests/` (pytest).

## Utilisation

```bash
pip install -r requirements.txt
python -m pytest -q                      # 39 tests
streamlit run app/streamlit_app.py       # l'application
python scripts/generer_figures.py        # régénère figures/ (environ 20 s ; --rapide pour un essai)
```

**Déploiement (Streamlit Community Cloud).** Sur share.streamlit.io, « New app », choisir ce dépôt, la branche
`main` et le fichier `app/streamlit_app.py`. Le thème clair et l'absence de bouton « Deploy » sont réglés dans
`.streamlit/config.toml`.

## Résultats principaux (paramètres de `config.toml` : N = 10, c = 2, λ = 0,1, μ = 1)

| Question | Résultat |
| --- | --- |
| Disponibilité théorique | A = 0,8961 ; les trois méthodes pour π concordent à 10⁻¹⁵ près |
| Validation par simulation | la valeur théorique est dans l'IC de Student à 95 % dans 95,5 % des 1 000 campagnes (Wilson [94,0 ; 96,6] %) |
| Apprentissage des taux | erreur relative de λ̂ et μ̂ en 1/√T (pentes log-log −0,50 et −0,53) ; couverture des intervalles 94 à 96 % |
| Robustesse | 20 % de pannes non enregistrées → λ̂ sous-estimé de 20 %, disponibilité surestimée de 2,2 points ; réparations non exponentielles → μ̂ correct, écart de disponibilité inférieur à 0,7 point |
| Nombre de techniciens | c* = 2 (coût 203,9 par unité de temps) ; c = 1 viole A ≥ 0,85 |
| Maintenance préventive | conditionnelle : A = 98,1 % pour un coût de 77,3 avec un seul technicien ; périodique : 132,2 ; sans préventif : 203,9 |
| Question de recherche | avec un journal de durée T = 100 (≈ 90 pannes), 98,6 % des décisions sont celles prises avec les vrais taux ; à T = 10, seulement 55 %, et 24 % des décisions violent la contrainte en réalité |

Observation : sans préventif, l'extension (durée de vie Exp(α) puis Exp(β)) donne exactement la même
disponibilité que le modèle de base avec 1/λ = 1/α + 1/β : le modèle à N sources est insensible à la loi de la
durée de vie (test `test_sans_preventif_insensibilite`). Il ne l'est pas à la loi des réparations quand c < N
(expérience de robustesse).

## Hypothèses

Durées exponentielles et indépendantes ; machines identiques ; un technicien répare une machine à la fois
(premier arrivé, premier servi). Extension préventive : la remise à neuf d'une machine dégradée se fait sans
arrêt et hors capacité des techniciens ; la politique conditionnelle suppose que la dégradation est détectée ;
la politique périodique intervient sur toutes les machines en service. Les coûts sont hypothétiques et
modifiables dans l'application.

## Outils et références

NumPy, SciPy, Pandas (BSD-3), Plotly (MIT), Streamlit (Apache-2.0), Matplotlib (licence PSF), pytest (MIT).
Gillespie, D. T. (1977), « Exact stochastic simulation of coupled chemical reactions », *J. Phys. Chem.* 81(25).
Kemeny, J. G. et Snell, J. L., *Finite Markov Chains*.
