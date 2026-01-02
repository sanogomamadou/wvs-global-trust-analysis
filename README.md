# Analyse Intégrée de la Confiance Sociale et Institutionnelle à l'Échelle Internationale

**Titre :** Configuration de la Confiance dans les Sociétés Contemporaines : Une Analyse Multi-Niveaux des Déterminants Démographiques, Institutionnels et Nationaux à travers 66 Pays
**Auteur :** Mamadou SANOGO
**Date :** 01 Janvier 2026
**Contexte :** Université Internationale de Rabat

---

## 📋 Résumé Exécutif

Cette étude propose une analyse intégrée des mécanismes de confiance sociale et institutionnelle à travers une approche méthodologique combinant statistiques classiques et techniques avancées de machine learning. En exploitant **97,220 observations du World Values Survey (2017-2023)** couvrant 66 pays, notre recherche révèle une structuration complexe de la confiance marquée par trois constats majeurs :
1.  **L'âge** constitue le déterminant démographique le plus puissant (r = -0.553), suggérant un effet générationnel prononcé.
2.  **Le système judiciaire** émerge comme l'institution pivot avec une corrélation de 0.422 avec la confiance générale.
3.  **Le clustering** identifie trois archétypes distincts de sociétés selon leur configuration de confiance.

---

## 🛠️ Structure du Projet

Le projet est organisé comme suit :

```
WVS_Project/
├── data/
│   ├── raw/            # Données brutes WVS
│   ├── cleansed/       # Données nettoyées (parquet/csv) + Mapping
│   ├── curated/        # Agrégats par pays
│   └── analytics/      # Résultats d'analyse, modèles et visualisations
├── scripts/
│   ├── 01_explore_wvs.py          # Exploration et mapping des variables
│   ├── 02_clean_data.py           # Nettoyage et standardisation
│   ├── 03_aggregate_data.py       # Agrégation par pays
│   ├── 04_statistical_analysis.py # Corrélations et régressions
│   ├── 05_visualizations.py       # Génération des graphiques de base
│   ├── 06_clustering_countries.py # Clustering (K-Means, PCA, Hierarchical)
│   ├── 07_supervised_learning.py  # Prédiction ML (Gradient Boosting, etc.)
│   └── 08_advanced_analysis.py    # Médiation et Modération
└── README.md           # Ce rapport
```

## 🚀 Installation et Utilisation

### Prérequis
*   Python 3.9+
*   Librairies : `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `statsmodels`, `pycountry`, `openpyxl`

Installation des dépendances :
```bash
pip install pandas numpy matplotlib seaborn scikit-learn statsmodels pycountry openpyxl
```

### Exécution du Pipeline
Pour reproduire l'intégralité des analyses, exécutez les scripts dans l'ordre suivant depuis le dossier `scripts/` :

```bash
cd scripts
python 01_explore_wvs.py
python 02_clean_data.py
python 03_aggregate_data.py
python 04_statistical_analysis.py
python 05_visualizations.py
python 06_clustering_countries.py
python 07_supervised_learning.py
python 08_advanced_analysis.py
```

---

## 📑 Rapport d'Analyse Détaillé

### 1. Introduction
#### 1.1 Contexte et pertinence scientifique
La confiance, à la fois interpersonnelle et institutionnelle, constitue un pilier fondamental des sociétés modernes. Dans un contexte de transformations sociales accélérées et de défiance croissante envers les institutions traditionnelles, comprendre les déterminants de la confiance revêt une importance théorique et pratique considérable. Les travaux fondateurs de Putnam (1993) sur le capital social et de Fukuyama (1995) sur la confiance comme facteur de prospérité économique ont établi le cadre conceptuel initial, mais la complexification des sociétés contemporaines nécessite des approches méthodologiques renouvelées.

#### 1.2 Problématique
Comment la confiance sociale généralisée s'articule-t-elle avec la confiance dans des institutions spécifiques, et quels sont les déterminants démographiques et contextuels de cette articulation ?
1.  Quelle est la structure des corrélations entre confiance générale et sectorielle ?
2.  Peut-on identifier des typologies nationales distinctes ?
3.  Quels sont les facteurs prédictifs les plus puissants ?

### 2. Méthodologie
Notre échantillon comprend **97,220 observations individuelles** réparties dans **66 pays** (période 2017-2023).
*   **Confiance générale** : Moyenne de 1.76 (échelle 1-2, indiquant une méfiance modérée).
*   **Approche** : Analyse statistique multivariée, Clustering K-Means, Machine Learning Supervisé (Gradient Boosting), et Modélisation structurelle (Médiation/Modération).

### 3. Résultats : Analyse Statistique
#### 3.1 Structure des corrélations
*   **Âge** : Corrélation négative forte (r = -0.553). Les personnes plus âgées sont significativement plus méfiantes.
*   **Justice** : Corrélation positive la plus forte parmi les institutions (r = 0.422). Le système judiciaire est le pivot de la confiance sociale.
*   **Éducation** : Paradoxalement, une éducation plus élevée est associée à une confiance générale plus faible (r = -0.457).

#### 3.2 Différences sectorielles
Toutes les institutions bénéficient d'une confiance supérieure à la confiance interpersonnelle générale :
*   Éducation : +1.766 points
*   Médias : +0.949 points
*   Banques : +0.669 points

### 4. Résultats : Clustering des Pays
L'analyse non-supervisée a identifié trois archétypes nationaux :

*   **Cluster 0 - "Sociétés équilibrées à confiance modérée" (13 pays)** : Pays principalement asiatiques et africains (Inde, Indonésie, Nigeria...). Confiance générale légèrement supérieure à la moyenne, mais confiance institutionnelle en retrait.
*   **Cluster 1 - "Sociétés méfiantes à éducation élevée" (22 pays)** : Pays occidentaux/industrialisés (Allemagne, Canada, Chine, Japon...). Paradoxe d'une méfiance sociale généralisée combinée à une très haute confiance dans le système éducatif.
*   **Cluster 2 - "Sociétés institutionnellement confiantes" (30 pays)** : Pays latino-américains et méditerranéens (Argentine, Grèce, Colombie...). Cercle vertueux de confiance générale et institutionnelle élevées.

### 5. Résultats : Machine Learning et Prédiction
Le modèle **Gradient Boosting** (R² = 0.088) a surperformé les autres approches.
**Hiérarchie des facteurs prédictifs :**
1.  **Éducation** (30.0%)
2.  **Confiance Justice** (29.5%)
3.  **Âge** (15.6%)
4.  **Revenu** (9.1%)
5.  **Confiance Médias** (8.9%)

### 6. Analyses Avancées (Médiation & Modération)
*   **Médiation** : L'âge influence la confiance générale principalement de manière directe, et non via la perception de la justice (effet médiatisé faible de 4.5%).
*   **Modération** : L'éducation modère positivement la relation Justice-Confiance. Une éducation élevée amplifie l'effet positif d'un bon système judiciaire sur la confiance générale.

### 7. Discussion et Recommandations
Nos résultats suggèrent trois orientations politiques majeures :
1.  **Priorité au Judiciaire** : Renforcer la transparence et l'efficacité de la justice est le levier le plus stratégique pour rétablir la confiance sociale.
2.  **Approches Différenciées** : Adopter des stratégies distinctes selon les clusters (ex: transparence institutionnelle pour le Cluster 1 vs maintien de la dynamique pour le Cluster 2).
3.  **Ciblage Démographique** : Actions spécifiques envers les populations âgées, plus méfiantes, et intégration d'une éducation civique réaliste pour les jeunes générations.

---

### Références Principales
1.  Putnam, R. D. (1993). *Making Democracy Work*.
2.  Fukuyama, F. (1995). *Trust: The Social Virtues*.
3.  World Values Survey Association (2022). *WVS Time-Series 1981-2022*.
4.  Baron, R. M., & Kenny, D. A. (1986). *The Moderator-Mediator Variable Distinction*.
