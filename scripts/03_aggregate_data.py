"""
Script 3 : Agrégation des données par pays
Auteur : [Votre nom]
Date : [Date]
"""
import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print("AGRÉGATION DES DONNÉES PAR PAYS")
print("="*80)

# ============================================================================
# CONFIGURATION
# ============================================================================
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_CLEANSED = BASE_DIR / "data" / "cleansed"
DATA_CURATED = BASE_DIR / "data" / "curated"
DATA_CURATED.mkdir(parents=True, exist_ok=True)

# ============================================================================
# 1. CHARGEMENT DES DONNÉES NETTOYÉES
# ============================================================================
print("\n1. CHARGEMENT DES DONNÉES NETTOYÉES...")

try:
    # Essayer d'abord le format parquet (plus rapide)
    df = pd.read_parquet(DATA_CLEANSED / 'wvs_cleaned.parquet')
    print(f"✅ Données chargées depuis PARQUET : {df.shape[0]:,} lignes")
except:
    try:
        # Fallback sur CSV
        df = pd.read_csv(DATA_CLEANSED / 'wvs_cleaned.csv')
        print(f"✅ Données chargées depuis CSV : {df.shape[0]:,} lignes")
    except:
        print("❌ Aucun fichier de données nettoyées trouvé.")
        print("   Exécutez d'abord 02_clean_data.py")
        exit()

# Vérifier les colonnes disponibles
print(f"\nColonnes disponibles : {list(df.columns)}")

# ============================================================================
# 2. VÉRIFICATION DES VARIABLES REQUISES
# ============================================================================
print("\n2. VÉRIFICATION DES VARIABLES...")

variables_requises = ['confiance_generale', 'pays']
variables_manquantes = [v for v in variables_requises if v not in df.columns]

if variables_manquantes:
    print(f"❌ Variables manquantes : {variables_manquantes}")
    print("   Vérifiez le nettoyage des données.")
    exit()

# Variables sectorielles disponibles
variables_sectorielles = []
secteurs = {
    'Santé': 'Confidence_justicesystem',
    'Finance': 'confiance_banques',
    'Éducation': 'confiance_education',
    'Technologie': ['confiance_presse', 'science_technologie']
}

for secteur, vars_list in secteurs.items():
    if isinstance(vars_list, list):
        # Vérifier si au moins une variable est disponible
        vars_dispo = [v for v in vars_list if v in df.columns]
        if vars_dispo:
            variables_sectorielles.extend(vars_dispo)
            print(f"✅ {secteur:15s} : {vars_dispo}")
    elif vars_list in df.columns:
        variables_sectorielles.append(vars_list)
        print(f"✅ {secteur:15s} : {vars_list}")
    else:
        print(f"❌ {secteur:15s} : Variable non disponible")

print(f"\nTotal variables sectorielles : {len(variables_sectorielles)}")

# ============================================================================
# 3. AGRÉGATION PAR PAYS
# ============================================================================
print("\n3. CALCUL DES STATISTIQUES PAR PAYS...")

# Liste des métriques à calculer
metrics = {}

# Pour la confiance générale
metrics['trust_general_mean'] = ('confiance_generale', 'mean')
metrics['trust_general_std'] = ('confiance_generale', 'std')
metrics['trust_general_n'] = ('confiance_generale', 'count')

# Pour chaque variable sectorielle
for var in variables_sectorielles:
    var_name = var.replace('confiance_', '').replace('science_', '')
    metrics[f'{var_name}_mean'] = (var, 'mean')
    metrics[f'{var_name}_std'] = (var, 'std')
    metrics[f'{var_name}_n'] = (var, 'count')

# Ajouter les données démographiques si disponibles
demographic_vars = ['age', 'education', 'revenu']
for demo in demographic_vars:
    if demo in df.columns:
        metrics[f'{demo}_mean'] = (demo, 'mean')

# Ajouter la distribution par sexe si disponible
if 'sexe' in df.columns:
    # Calculer le pourcentage de femmes
    def pct_femmes(series):
        total = series.count()
        femmes = (series == 'Femme').sum()
        return (femmes / total * 100) if total > 0 else np.nan
    
    metrics['pct_femmes'] = ('sexe', pct_femmes)

# Grouper par pays
print(f"\n   Agrégation en cours pour {df['pays'].nunique()} pays...")
agg_results = df.groupby('pays').agg(**metrics).reset_index()

print(f"✅ Agrégation terminée : {agg_results.shape[0]} pays")

# ============================================================================
# 4. CALCUL DES CORRÉLATIONS PAR PAYS
# ============================================================================
print("\n4. CALCUL DES INDICATEURS DÉRIVÉS...")

# 4.1 Différence entre confiance sectorielle et générale
secteurs_vars = [v for v in variables_sectorielles if v.startswith('confiance_')]
for var in secteurs_vars:
    mean_col = f"{var.replace('confiance_', '')}_mean"
    if mean_col in agg_results.columns:
        diff_col = f"diff_{var.replace('confiance_', '')}"
        agg_results[diff_col] = agg_results[mean_col] - agg_results['trust_general_mean']

# 4.2 Ratio confiance sectorielle / générale
for var in secteurs_vars:
    mean_col = f"{var.replace('confiance_', '')}_mean"
    if mean_col in agg_results.columns:
        ratio_col = f"ratio_{var.replace('confiance_', '')}"
        agg_results[ratio_col] = agg_results[mean_col] / agg_results['trust_general_mean']

# 4.3 Catégorisation de la confiance générale
def categorize_trust_general(value):
    if pd.isna(value):
        return np.nan
    elif value > 2.5:  # Sur échelle 1-4 généralement
        return "Haute"
    elif value > 1.5:
        return "Moyenne"
    else:
        return "Basse"

agg_results['trust_category'] = agg_results['trust_general_mean'].apply(categorize_trust_general)

# 4.4 Classement des pays
agg_results['trust_general_rank'] = agg_results['trust_general_mean'].rank(ascending=False, method='min')
for var in secteurs_vars:
    mean_col = f"{var.replace('confiance_', '')}_mean"
    if mean_col in agg_results.columns:
        rank_col = f"{var.replace('confiance_', '')}_rank"
        agg_results[rank_col] = agg_results[mean_col].rank(ascending=False, method='min')

# ============================================================================
# 5. AJOUT D'INFORMATIONS SUPPLÉMENTAIRES
# ============================================================================
print("\n5. AJOUT D'INFORMATIONS SUPPLÉMENTAIRES...")

# 5.1 Nombre d'années d'enquête par pays
if 'annee' in df.columns:
    years_per_country = df.groupby('pays')['annee'].nunique().reset_index()
    years_per_country.columns = ['pays', 'n_years_surveyed']
    agg_results = agg_results.merge(years_per_country, on='pays', how='left')

# 5.2 Région géographique (simplifiée - à adapter)
# Créer un mapping simplifié pays -> région
regions_simplifiees = {
    'Europe': ['276', '246', '250', '208', '352', '372'],  # Allemagne, Finlande, France, Danemark, Islande, Irlande
    'Amérique': ['840', '124', '032'],  # USA, Canada, Argentine
    'Asie': ['156', '392', '410'],  # Chine, Japon, Corée du Sud
    'Afrique': ['710', '818'],  # Afrique du Sud, Égypte
}

# Inverser le mapping
pays_to_region = {}
for region, codes in regions_simplifiees.items():
    for code in codes:
        pays_to_region[code] = region

agg_results['region'] = agg_results['pays'].map(pays_to_region)

# 5.3 Code pays en clair (si disponible)
if 'vague' in df.columns:
    # Dernière année d'enquête par pays
    last_year = df.groupby('pays')['annee'].max().reset_index()
    last_year.columns = ['pays', 'last_survey_year']
    agg_results = agg_results.merge(last_year, on='pays', how='left')

# ============================================================================
# 6. STATISTIQUES DES AGRÉGATS
# ============================================================================
print("\n6. STATISTIQUES DES AGRÉGATS...")

print(f"\n📊 AGRÉGATS PAR CATÉGORIE DE CONFIANCE :")
if 'trust_category' in agg_results.columns:
    category_stats = agg_results.groupby('trust_category').agg(
        n_pays=('pays', 'count'),
        avg_trust_general=('trust_general_mean', 'mean'),
        avg_trust_sante=('sante_mean', 'mean') if 'sante_mean' in agg_results.columns else ('pays', 'first')
    ).round(3)
    print(category_stats)

print(f"\n📈 TOP 10 PAYS PAR CONFIANCE GÉNÉRALE :")
top10 = agg_results.nlargest(10, 'trust_general_mean')[['pays', 'trust_general_mean', 'trust_category']]
for i, row in top10.iterrows():
    print(f"   {row['pays']:10s} : {row['trust_general_mean']:.2f} ({row['trust_category']})")

print(f"\n📉 10 PAYS LES MOINS CONFIANTS :")
bottom10 = agg_results.nsmallest(10, 'trust_general_mean')[['pays', 'trust_general_mean', 'trust_category']]
for i, row in bottom10.iterrows():
    print(f"   {row['pays']:10s} : {row['trust_general_mean']:.2f} ({row['trust_category']})")

# ============================================================================
# 7. SAUVEGARDE DES AGRÉGATS
# ============================================================================
print("\n7. SAUVEGARDE DES DONNÉES AGRÉGÉES...")

# Sauvegarder en plusieurs formats
agg_results.to_parquet(DATA_CURATED / 'country_aggregates.parquet', index=False)
agg_results.to_csv(DATA_CURATED / 'country_aggregates.csv', index=False)

# Sauvegarder aussi un fichier simplifié pour analyse
colonnes_simplifiees = ['pays', 'region', 'trust_category', 
                       'trust_general_mean', 'trust_general_rank']

# Ajouter les variables sectorielles disponibles
for var in variables_sectorielles:
    mean_col = f"{var.replace('confiance_', '').replace('science_', '')}_mean"
    if mean_col in agg_results.columns:
        colonnes_simplifiees.append(mean_col)

agg_simple = agg_results[colonnes_simplifiees]
agg_simple.to_csv(DATA_CURATED / 'country_aggregates_simple.csv', index=False)

print(f"✅ Agrégats sauvegardés dans : {DATA_CURATED}")
print(f"   - country_aggregates.parquet : données complètes")
print(f"   - country_aggregates.csv : format CSV complet")
print(f"   - country_aggregates_simple.csv : version simplifiée")

# ============================================================================
# 8. RAPPORT D'AGRÉGATION
# ============================================================================
# Créer un rapport
rapport_aggregation = {
    'Statistique': [
        'Nombre total de pays',
        'Pays avec haute confiance',
        'Pays avec moyenne confiance',
        'Pays avec basse confiance',
        'Confiance générale moyenne',
        'Écart-type confiance générale'
    ],
    'Valeur': [
        len(agg_results),
        len(agg_results[agg_results['trust_category'] == 'Haute']) if 'trust_category' in agg_results.columns else 'N/A',
        len(agg_results[agg_results['trust_category'] == 'Moyenne']) if 'trust_category' in agg_results.columns else 'N/A',
        len(agg_results[agg_results['trust_category'] == 'Basse']) if 'trust_category' in agg_results.columns else 'N/A',
        f"{agg_results['trust_general_mean'].mean():.2f}" if 'trust_general_mean' in agg_results.columns else 'N/A',
        f"{agg_results['trust_general_mean'].std():.2f}" if 'trust_general_mean' in agg_results.columns else 'N/A'
    ]
}

rapport_df = pd.DataFrame(rapport_aggregation)
rapport_df.to_csv(DATA_CURATED / 'rapport_aggregation.csv', index=False)

print(f"\n📋 RAPPORT D'AGRÉGATION :")
print(rapport_df.to_string(index=False))

# ============================================================================
# 9. PROCHAINE ÉTAPE
# ============================================================================
print("\n" + "="*80)
print("PROCHAINE ÉTAPE")
print("="*80)

print(f"\n✅ AGRÉGATION TERMINÉE AVEC SUCCÈS !")
print(f"   Données agrégées pour {len(agg_results)} pays")

print(f"\n📋 PROCHAINE ÉTAPE :")
print("   Exécutez : python 04_statistical_analysis.py")
print("   pour les analyses statistiques approfondies")

print(f"\n🔍 DONNÉES DISPONIBLES POUR ANALYSE :")
print(f"   - Confiance générale : {agg_results['trust_general_mean'].notna().sum()} pays")
for var in variables_sectorielles:
    mean_col = f"{var.replace('confiance_', '').replace('science_', '')}_mean"
    if mean_col in agg_results.columns:
        n_pays = agg_results[mean_col].notna().sum()
        print(f"   - {var:25s} : {n_pays:>3} pays")