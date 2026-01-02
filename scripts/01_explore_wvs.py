"""
Script 1 : Exploration des données WVS
Auteur : [Votre nom]
Date : [Date]
Description : Exploration initiale du fichier CSV WVS
"""
import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print("EXPLORATION DES DONNÉES WVS - Version CSV")
print("="*80)

# ============================================================================
# CONFIGURATION DES CHEMINS
# ============================================================================
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_RAW = BASE_DIR / "data" / "raw"
DATA_CLEANSED = BASE_DIR / "data" / "cleansed"
DATA_CLEANSED.mkdir(parents=True, exist_ok=True)

# ============================================================================
# 1. CHARGEMENT DES DONNÉES
# ============================================================================
print("\n1. CHARGEMENT DU FICHIER CSV...")
try:
    # Lire le fichier CSV (utiliser low_memory=False pour grands fichiers)
    df = pd.read_csv(DATA_RAW / "WVS_Time_Series_1981-2022_csv_v5_0.csv", 
                     low_memory=False, encoding='utf-8')
    print(f"✅ Fichier chargé avec succès !")
    print(f"   Dimensions : {df.shape[0]:,} lignes x {df.shape[1]} colonnes")
    
except FileNotFoundError:
    print(f"❌ Fichier non trouvé : {DATA_RAW / 'WVS_Time_Series_1981-2022_csv_v5_0.csv'}")
    print("   Vérifiez que le fichier est dans le dossier 'data/raw/'")
    exit()
except Exception as e:
    print(f"❌ Erreur lors du chargement : {e}")
    exit()

# ============================================================================
# 2. EXPLORATION DE BASE
# ============================================================================
print("\n2. EXPLORATION DE BASE...")

# Afficher les premières colonnes
print("\nLes 20 premières colonnes :")
print(df.columns[:20].tolist())

# Afficher quelques lignes
print("\nAperçu des données (5 premières lignes) :")
print(df.head())

# Informations sur les types de données
print("\nTypes de données :")
print(df.dtypes.value_counts())

# ============================================================================
# 3. IDENTIFICATION DES VARIABLES D'INTÉRÊT
# ============================================================================
print("\n3. RECHERCHE DES VARIABLES D'INTÉRÊT...")

# Liste des variables potentielles (noms peuvent varier)
variables_candidates = {
    'confiance_generale': ['A165'],
    'Confidence_justicesystem': ['E069_17'],
    'confiance_banques': ['E069_41'],
    'confiance_education': ['E069_54'],
    'confiance_presse': ['E069_04'],
    'science_technologie': ['E217'],
    'sexe': ['X001', 'x001', 'Q260', 'q260'],
    'age': ['X003', 'x003', 'Q262', 'q262'],
    'education': ['X025A_01'],
    'revenu': ['X047_WVS'],
    'pays': ['COUNTRY', 'country', 'S003', 's003'],
    'annee': ['S020', 's020', 'year_wave'],
    'vague': ['S002', 's002', 'wave','S002VS'],
    'code_pays': ['COUNTRY_ALPHA']
}

# Fonction pour trouver la variable dans le dataframe
def trouver_variable(candidates, df_columns):
    for cand in candidates:
        if cand in df_columns:
            return cand
    return None

# Chercher toutes les variables
variables_trouvees = {}
print("\nVariables trouvées :")
print("-" * 50)

for nom_var, candidates in variables_candidates.items():
    var_trouvee = trouver_variable(candidates, df.columns)
    if var_trouvee:
        variables_trouvees[nom_var] = var_trouvee
        print(f"✅ {nom_var:20s} → {var_trouvee}")
    else:
        print(f"❌ {nom_var:20s} → NON TROUVÉE")

# ============================================================================
# 4. ANALYSE DES VALEURS
# ============================================================================
print("\n4. ANALYSE DES VALEURS POUR LES VARIABLES TROUVÉES...")

if variables_trouvees:
    # Créer un DataFrame avec les statistiques descriptives
    stats_list = []
    
    for nom_lisible, nom_colonne in variables_trouvees.items():
        if nom_colonne in df.columns:
            # Statistiques de base
            non_null = df[nom_colonne].notna().sum()
            total = len(df)
            taux_reponse = (non_null / total) * 100 if total > 0 else 0
            
            # Types de valeurs uniques
            unique_values = df[nom_colonne].dropna().unique()
            n_unique = len(unique_values)
            
            # Aperçu des valeurs (limité à 5)
            preview = unique_values[:5] if n_unique > 0 else []
            
            stats_list.append({
                'Variable': nom_lisible,
                'Colonne': nom_colonne,
                'Type': str(df[nom_colonne].dtype),
                'Non-null': non_null,
                'Total': total,
                'Taux_réponse': f"{taux_reponse:.1f}%",
                'Valeurs_uniques': n_unique,
                'Exemples': str(preview[:3]) if len(preview) > 0 else 'Aucune'
            })
    
    # Afficher le tableau
    stats_df = pd.DataFrame(stats_list)
    print("\nStatistiques des variables :")
    print(stats_df.to_string(index=False))
    
else:
    print("Aucune variable trouvée. Vérifiez les noms de colonnes.")
    print("\nColonnes disponibles (premières 50) :")
    print(df.columns[:50].tolist())

# ============================================================================
# 5. ANALYSE TEMPORELLE ET GÉOGRAPHIQUE
# ============================================================================
print("\n5. ANALYSE TEMPORELLE ET GÉOGRAPHIQUE...")

# Vérifier les colonnes de pays et d'année
col_pays = variables_trouvees.get('pays', None)
col_annee = variables_trouvees.get('annee', None)

if col_pays and col_annee:
    # Nombre de pays uniques
    n_pays = df[col_pays].nunique()
    print(f"Nombre de pays uniques : {n_pays}")
    
    # Distribution temporelle
    if col_annee in df.columns:
        annees_uniques = sorted(df[col_annee].dropna().unique())
        print(f"Années couvertes : de {min(annees_uniques)} à {max(annees_uniques)}")
        print(f"Nombre d'années : {len(annees_uniques)}")
        
        # Compter les réponses par année
        reponses_par_annee = df[col_annee].value_counts().sort_index()
        print("\nRéponses par année :")
        for annee, count in reponses_par_annee.head(10).items():
            print(f"  {annee}: {count:,} réponses")
        if len(reponses_par_annee) > 10:
            print(f"  ... et {len(reponses_par_annee) - 10} autres années")
    
    # Top 10 des pays avec le plus de réponses
    top_pays = df[col_pays].value_counts().head(10)
    print("\nTop 10 des pays par nombre de réponses :")
    for pays, count in top_pays.items():
        print(f"  {pays}: {count:,} réponses")

# ============================================================================
# 6. SAUVEGARDE DES MÉTADONNÉES
# ============================================================================
print("\n6. SAUVEGARDE DES MÉTADONNÉES...")

# Sauvegarder la liste complète des colonnes
colonnes_df = pd.DataFrame({
    'colonne': df.columns,
    'type': [str(dtype) for dtype in df.dtypes],
    'non_null': df.notna().sum().values,
    'taux_null': (df.isna().sum() / len(df) * 100).values.round(2)
})
colonnes_df.to_csv(DATA_CLEANSED / 'liste_colonnes_complete.csv', index=False)

# Sauvegarder le mapping des variables
mapping_df = pd.DataFrame(list(variables_trouvees.items()), 
                          columns=['variable_lisible', 'colonne_wvs'])
mapping_df.to_csv(DATA_CLEANSED / 'mapping_variables.csv', index=False)

print(f"✅ Métadonnées sauvegardées dans : {DATA_CLEANSED}")
print(f"   - liste_colonnes_complete.csv : toutes les colonnes")
print(f"   - mapping_variables.csv : mapping des variables d'intérêt")

# ============================================================================
# 7. RECOMMANDATIONS POUR L'ÉTAPE SUIVANTE
# ============================================================================
print("\n" + "="*80)
print("RÉSUMÉ ET RECOMMANDATIONS")
print("="*80)

print("\n✅ CHARGEMENT RÉUSSI !")
print(f"   Dataset : {df.shape[0]:,} lignes x {df.shape[1]} colonnes")
print(f"   Variables clés trouvées : {len(variables_trouvees)}")

print("\n🔍 VÉRIFIEZ CES POINTS :")
print("1. La variable 'confiance_generale' est-elle correcte ?")
if 'confiance_generale' in variables_trouvees:
    col = variables_trouvees['confiance_generale']
    print(f"   → Colonne trouvée : {col}")
    print(f"   → Valeurs uniques : {df[col].dropna().unique()[:10]}")
else:
    print("   → Variable NON trouvée !")

print("\n2. Quelles variables manquent ?")
variables_manquantes = [k for k in variables_candidates.keys() 
                       if k not in variables_trouvees]
for var in variables_manquantes:
    print(f"   - {var}")

print("\n📋 PROCHAINE ÉTAPE :")
print("   Exécutez le script 02_clean_data.py")
print("   après avoir vérifié le mapping des variables ci-dessus.")

# Afficher un aperçu final
print("\n" + "="*80)
print("APERÇU FINAL DES VARIABLES CLÉS")
print("="*80)
print(mapping_df.to_string(index=False))