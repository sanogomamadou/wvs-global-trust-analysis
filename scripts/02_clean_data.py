"""
Script 2 : Nettoyage et filtrage des données WVS
Auteur : [Votre nom]
Date : [Date]
"""
import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print("NETTOYAGE ET FILTRAGE DES DONNÉES WVS")
print("="*80)

# ============================================================================
# CONFIGURATION
# ============================================================================
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_RAW = BASE_DIR / "data" / "raw"
DATA_CLEANSED = BASE_DIR / "data" / "cleansed"
DATA_CLEANSED.mkdir(parents=True, exist_ok=True)

# ============================================================================
# 1. CHARGEMENT DES DONNÉES ET DU MAPPING
# ============================================================================
print("\n1. CHARGEMENT DES DONNÉES...")

# Charger les données originales
df = pd.read_csv(DATA_RAW / "WVS_Time_Series_1981-2022_csv_v5_0.csv", 
                 low_memory=False, encoding='utf-8')
print(f"✅ Données chargées : {df.shape[0]:,} lignes")

# Charger le mapping des variables
mapping_path = DATA_CLEANSED / 'mapping_variables.csv'
if mapping_path.exists():
    mapping_df = pd.read_csv(mapping_path)
    # Convertir en dictionnaire
    variables_trouvees = dict(zip(mapping_df['variable_lisible'], 
                                  mapping_df['colonne_wvs']))
    print(f"✅ Mapping chargé : {len(variables_trouvees)} variables")
else:
    print("❌ Fichier mapping_variables.csv non trouvé.")
    print("   Exécutez d'abord 01_explore_wvs.py")
    exit()

# ============================================================================
# 2. VÉRIFICATION ET SÉLECTION DES VARIABLES
# ============================================================================
print("\n2. SÉLECTION DES VARIABLES...")

# Liste des variables essentielles (avec alternatives si besoin)
variables_essentielles = {
    'confiance_generale': None,
    'Confidence_justicesystem': None,
    'confiance_banques': None,
    'confiance_education': None,
    'confiance_presse': None,
    'science_technologie': None,
    'sexe': None,
    'age': None,
    'education': None,
    'revenu': None,
    'pays': None,
    'annee': None,
    'vague': None
}

# Assigner les colonnes trouvées
for var_lisible in variables_essentielles.keys():
    if var_lisible in variables_trouvees:
        variables_essentielles[var_lisible] = variables_trouvees[var_lisible]
        print(f"✅ {var_lisible:25s} → {variables_trouvees[var_lisible]}")
    else:
        print(f"❌ {var_lisible:25s} → MANQUANTE")

# Vérifier les variables critiques
variables_critiques = ['confiance_generale', 'pays', 'annee']
manquantes_critiques = [v for v in variables_critiques 
                       if variables_essentielles[v] is None]

if manquantes_critiques:
    print(f"\n⚠️  Variables critiques manquantes : {manquantes_critiques}")
    print("   Le script continuera avec les variables disponibles.")

# ============================================================================
# 3. CRÉATION DU DATASET DE TRAVAIL
# ============================================================================
print("\n3. CRÉATION DU DATASET DE TRAVAIL...")

# Collecter les colonnes disponibles
colonnes_a_garder = []
for var_lisible, col_wvs in variables_essentielles.items():
    if col_wvs is not None and col_wvs in df.columns:
        colonnes_a_garder.append(col_wvs)

# Créer le dataset de travail
df_work = df[colonnes_a_garder].copy()

# Renommer les colonnes pour plus de facilité
rename_dict = {v: k for k, v in variables_essentielles.items() if v is not None}
df_work = df_work.rename(columns=rename_dict)

print(f"✅ Dataset créé : {df_work.shape[1]} variables, {df_work.shape[0]:,} lignes")
print(f"   Variables : {list(df_work.columns)}")

# ============================================================================
# 4. FILTRAGE TEMPOREL (2017-2022)
# ============================================================================
print("\n4. FILTRAGE TEMPOREL...")

if 'annee' in df_work.columns:
    # Convertir en numérique
    df_work['annee'] = pd.to_numeric(df_work['annee'], errors='coerce')
    
    # Filtrer les années récentes
    df_recent = df_work[df_work['annee'] >= 2017].copy()
    
    print(f"   Période originale : {df_work['annee'].min():.0f} - {df_work['annee'].max():.0f}")
    print(f"   Après filtrage (≥2017) : {df_recent.shape[0]:,} lignes")
    print(f"   Pays après filtrage : {df_recent['pays'].nunique()}")
    
    # Distribution par année
    print(f"\n   Distribution par année :")
    for annee, count in df_recent['annee'].value_counts().sort_index().items():
        print(f"     {annee}: {count:,} réponses")
else:
    print("⚠️  Variable 'annee' non disponible, pas de filtrage temporel")
    df_recent = df_work.copy()

# ============================================================================
# 5. NETTOYAGE DES VALEURS WVS
# ============================================================================
print("\n5. NETTOYAGE DES VALEURS...")

def clean_wvs_value(x):
    """
    Nettoie les valeurs WVS selon la documentation :
    Valeurs négatives = réponses spéciales (à traiter comme NaN)
    """
    try:
        # Convertir en numérique
        x_num = pd.to_numeric(x, errors='coerce')
        
        # Dans WVS, valeurs < 0 sont :
        # -5 = Missing; Unknown
        # -4 = Not asked in survey
        # -3 = Not applicable
        # -2 = No answer
        # -1 = Don't know
        
        # Traiter toutes les valeurs négatives comme manquantes
        if pd.isna(x_num) or x_num < 0:
            return np.nan
        else:
            return x_num
    except:
        return np.nan

# Appliquer le nettoyage aux variables numériques
variables_numeriques = ['confiance_generale', 'Confidence_justicesystem', 
                       'confiance_banques', 'confiance_education',
                       'confiance_presse', 'science_technologie',
                       'age', 'education', 'revenu']

print("   Nettoyage des variables numériques...")
for var in variables_numeriques:
    if var in df_recent.columns:
        before = df_recent[var].notna().sum()
        df_recent[var] = df_recent[var].apply(clean_wvs_value)
        after = df_recent[var].notna().sum()
        print(f"     {var:25s} : {before:>7,} → {after:>7,} valeurs valides")
    else:
        print(f"     {var:25s} : NON DISPONIBLE")

# ============================================================================
# 6. ENCODAGE DES VARIABLES CATÉGORIELLES
# ============================================================================
print("\n6. TRAITEMENT DES VARIABLES CATÉGORIELLES...")

# Traitement du sexe
if 'sexe' in df_recent.columns:
    # Dans WVS : 1 = Male, 2 = Female
    df_recent['sexe'] = df_recent['sexe'].apply(lambda x: 'Homme' if x == 1 else 
                                                'Femme' if x == 2 else np.nan)
    print(f"   Sexe : {df_recent['sexe'].notna().sum():,} valeurs valides")

# Traitement du pays (garder les codes pour l'instant)
if 'pays' in df_recent.columns:
    # Convertir en string
    df_recent['pays'] = df_recent['pays'].astype(str)
    print(f"   Pays : {df_recent['pays'].nunique()} codes pays uniques")

# ============================================================================
# 7. STATISTIQUES APRÈS NETTOYAGE
# ============================================================================
print("\n7. STATISTIQUES APRÈS NETTOYAGE...")

# Taux de réponse par variable
print("\n   Taux de réponse par variable :")
print("   " + "-"*50)

for col in df_recent.columns:
    if col not in ['pays', 'annee', 'vague']:
        taux = (df_recent[col].notna().sum() / len(df_recent)) * 100
        if df_recent[col].dtype in [np.float64, np.int64]:
            moyenne = df_recent[col].mean()
            print(f"     {col:25s} : {taux:5.1f}% | Moyenne = {moyenne:.2f}")
        else:
            print(f"     {col:25s} : {taux:5.1f}%")

# ============================================================================
# 8. SAUVEGARDE DES DONNÉES NETTOYÉES
# ============================================================================
print("\n8. SAUVEGARDE DES DONNÉES...")

# Sauvegarder en plusieurs formats
df_recent.to_parquet(DATA_CLEANSED / 'wvs_cleaned.parquet', index=False)
df_recent.to_csv(DATA_CLEANSED / 'wvs_cleaned.csv', index=False)

print(f"✅ Données nettoyées sauvegardées dans : {DATA_CLEANSED}")
print(f"   - wvs_cleaned.parquet : format efficace (recommandé)")
print(f"   - wvs_cleaned.csv : format lisible")

# ============================================================================
# 9. SAUVEGARDE DES MÉTADONNÉES DE NETTOYAGE
# ============================================================================
# Créer un rapport de nettoyage
rapport = {
    'etape': ['Données originales', 'Après filtrage ≥2017', 'Après nettoyage'],
    'lignes': [len(df), len(df_work), len(df_recent)],
    'colonnes': [df.shape[1], df_work.shape[1], df_recent.shape[1]],
    'pays_uniques': [df['COUNTRY'].nunique() if 'COUNTRY' in df.columns else 'N/A',
                     df_work['pays'].nunique() if 'pays' in df_work.columns else 'N/A',
                     df_recent['pays'].nunique() if 'pays' in df_recent.columns else 'N/A']
}

rapport_df = pd.DataFrame(rapport)
rapport_df.to_csv(DATA_CLEANSED / 'rapport_nettoyage.csv', index=False)

print(f"\n✅ Rapport de nettoyage :")
print(rapport_df.to_string(index=False))

# ============================================================================
# 10. RECOMMANDATIONS POUR L'ÉTAPE SUIVANTE
# ============================================================================
print("\n" + "="*80)
print("RÉSUMÉ ET PROCHAINE ÉTAPE")
print("="*80)

print(f"\n📊 DONNÉES FINALES DISPONIBLES :")
print(f"   - {df_recent.shape[0]:,} observations")
print(f"   - {df_recent.shape[1]} variables")
print(f"   - {df_recent['pays'].nunique()} pays" if 'pays' in df_recent.columns else "")

print(f"\n🔍 VARIABLES CLÉS :")
variables_cles = ['confiance_generale', 'Confidence_justicesystem', 'confiance_banques', 
                  'confiance_education', 'confiance_presse']
for var in variables_cles:
    if var in df_recent.columns:
        non_null = df_recent[var].notna().sum()
        print(f"   {var:25s} : {non_null:>7,} valeurs")

print(f"\n📋 PROCHAINE ÉTAPE :")
print("   Exécutez : python 03_aggregate_data.py")
print("   pour créer les agrégats par pays")