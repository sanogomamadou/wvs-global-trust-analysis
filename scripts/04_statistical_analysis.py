"""
Script 4 : Analyse statistique approfondie
Auteur : [Votre nom]
Date : [Date]
"""
import pandas as pd
import numpy as np
import scipy.stats as stats
from scipy.stats import pearsonr, spearmanr
import statsmodels.api as sm
from statsmodels.formula.api import ols
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print("ANALYSE STATISTIQUE APPROFONDIE")
print("="*80)

# ============================================================================
# CONFIGURATION
# ============================================================================
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_CURATED = BASE_DIR / "data" / "curated"
DATA_ANALYTICS = BASE_DIR / "data" / "analytics"
DATA_ANALYTICS.mkdir(parents=True, exist_ok=True)

# ============================================================================
# 1. CHARGEMENT DES DONNÉES AGRÉGÉES
# ============================================================================
print("\n1. CHARGEMENT DES DONNÉES AGRÉGÉES...")

try:
    df = pd.read_parquet(DATA_CURATED / 'country_aggregates.parquet')
    print(f"✅ Données agrégées chargées : {df.shape[0]} pays")
except:
    try:
        df = pd.read_csv(DATA_CURATED / 'country_aggregates.csv')
        print(f"✅ Données agrégées chargées : {df.shape[0]} pays")
    except:
        print("❌ Fichier d'agrégats non trouvé.")
        print("   Exécutez d'abord 03_aggregate_data.py")
        exit()

# Afficher les colonnes disponibles
print(f"\nColonnes disponibles ({len(df.columns)}) :")
print([col for col in df.columns if 'mean' in col or 'diff' in col or 'ratio' in col])

# ============================================================================
# 2. PRÉPARATION DES DONNÉES POUR L'ANALYSE
# ============================================================================
print("\n2. PRÉPARATION DES DONNÉES...")

# Identifier les variables sectorielles avec 'mean'
sector_vars = [col for col in df.columns if ('_mean' in col) and (col != 'trust_general_mean')]
print(f"\nVariables sectorielles identifiées :")
for var in sector_vars:
    print(f"  - {var}")

# Variables de différence
diff_vars = [col for col in df.columns if col.startswith('diff_')]
if diff_vars:
    print(f"\nVariables de différence identifiées :")
    for var in diff_vars:
        print(f"  - {var}")

# ============================================================================
# 3. ANALYSE DES CORRÉLATIONS
# ============================================================================
print("\n3. ANALYSE DES CORRÉLATIONS DE PEARSON...")

# Calculer les corrélations avec la confiance générale
correlation_results = []

for sector_var in sector_vars:
    # Préparer les données (supprimer les NaN)
    data = df[['trust_general_mean', sector_var]].dropna()
    
    if len(data) >= 5:  # Minimum 5 observations pour corrélation
        # Corrélation de Pearson
        corr_pearson, p_pearson = pearsonr(data['trust_general_mean'], data[sector_var])
        
        # Corrélation de Spearman (non-paramétrique)
        corr_spearman, p_spearman = spearmanr(data['trust_general_mean'], data[sector_var])
        
        # Nom du secteur
        sector_name = sector_var.replace('_mean', '').replace('_', ' ').title()
        
        correlation_results.append({
            'Secteur': sector_name,
            'Variable': sector_var,
            'N_pays': len(data),
            'Pearson_r': corr_pearson,
            'Pearson_p': p_pearson,
            'Spearman_rho': corr_spearman,
            'Spearman_p': p_spearman,
            'Significatif_5%': p_pearson < 0.05,
            'Significatif_1%': p_pearson < 0.01
        })

# Créer un DataFrame avec les résultats
corr_df = pd.DataFrame(correlation_results)

# Trier par corrélation de Pearson (valeur absolue)
corr_df['abs_pearson'] = corr_df['Pearson_r'].abs()
corr_df_sorted = corr_df.sort_values('abs_pearson', ascending=False)

print("\n" + "="*80)
print("RÉSULTATS DES CORRÉLATIONS")
print("="*80)
print("\nClassement par force de corrélation (Pearson) :")
print("-"*100)

for _, row in corr_df_sorted.iterrows():
    # Préparer l'affichage
    signe = "+" if row['Pearson_r'] > 0 else ""
    stars = ""
    if row['Pearson_p'] < 0.001:
        stars = "***"
    elif row['Pearson_p'] < 0.01:
        stars = "**"
    elif row['Pearson_p'] < 0.05:
        stars = "*"
    
    print(f"{row['Secteur']:20s} : r = {signe}{row['Pearson_r']:.3f}{stars} "
          f"(p = {row['Pearson_p']:.4f}), "
          f"N = {row['N_pays']:2d} pays")

# Sauvegarder les résultats
corr_df_sorted.to_csv(DATA_ANALYTICS / 'correlation_results.csv', index=False)
print(f"\n✅ Résultats de corrélation sauvegardés")

# ============================================================================
# 4. MATRICE DE CORRÉLATION COMPLÈTE
# ============================================================================
print("\n4. MATRICE DE CORRÉLATION COMPLÈTE...")

# Sélectionner les variables pour la matrice
matrix_vars = ['trust_general_mean'] + sector_vars
matrix_data = df[matrix_vars].dropna()

if len(matrix_data) > 0:
    # Calculer la matrice de corrélation
    corr_matrix = matrix_data.corr()
    
    print(f"\nMatrice de corrélation ({len(matrix_data)} pays) :")
    print("-"*80)
    
    # Afficher la matrice formatée
    print("Variables" + " " * 20, end="")
    for col in corr_matrix.columns:
        print(f"{col[:12]:>12}", end="")
    print()
    
    for i, row_name in enumerate(corr_matrix.index):
        print(f"{row_name:30s}", end="")
        for j, col_name in enumerate(corr_matrix.columns):
            if i == j:
                print(f"{'1.000':>12}", end="")
            else:
                print(f"{corr_matrix.iloc[i, j]:>12.3f}", end="")
        print()
    
    # Sauvegarder la matrice
    corr_matrix.to_csv(DATA_ANALYTICS / 'correlation_matrix.csv')
    print(f"\n✅ Matrice de corrélation sauvegardée")
else:
    print("❌ Pas assez de données pour la matrice de corrélation")

# ============================================================================
# 5. ANALYSE DE RÉGRESSION LINÉAIRE
# ============================================================================
print("\n5. ANALYSE DE RÉGRESSION LINÉAIRE...")

regression_results = []

for sector_var in sector_vars:
    # Préparer les données
    data = df[['trust_general_mean', sector_var]].dropna()
    
    if len(data) >= 10:  # Minimum 10 observations pour régression
        # Préparer X et y
        X = data['trust_general_mean']
        y = data[sector_var]
        X = sm.add_constant(X)  # Ajouter l'intercept
        
        # Ajuster le modèle
        model = sm.OLS(y, X).fit()
        
        # Extraire les résultats
        sector_name = sector_var.replace('_mean', '').replace('_', ' ').title()
        
        regression_results.append({
            'Secteur': sector_name,
            'Variable': sector_var,
            'N_pays': len(data),
            'Intercept': model.params['const'],
            'Pente': model.params['trust_general_mean'],
            'R2': model.rsquared,
            'R2_ajuste': model.rsquared_adj,
            'P_value_pente': model.pvalues['trust_general_mean'],
            'F_value': model.fvalue,
            'F_pvalue': model.f_pvalue
        })
        
        # Afficher les résultats pour les secteurs principaux
        if any(keyword in sector_var for keyword in ['justicesystem', 'banques', 'education', 'presse']):
            print(f"\n{sector_name}:")
            print(f"  Équation : y = {model.params['const']:.3f} + {model.params['trust_general_mean']:.3f} * x")
            print(f"  R² = {model.rsquared:.3f} | p = {model.pvalues['trust_general_mean']:.4f}")
            print(f"  N = {len(data)} pays")

# Sauvegarder les résultats de régression
if regression_results:
    reg_df = pd.DataFrame(regression_results)
    reg_df.to_csv(DATA_ANALYTICS / 'regression_results.csv', index=False)
    print(f"\n✅ Résultats de régression sauvegardés")

# ============================================================================
# 6. ANALYSE PAR GROUPE (CATÉGORIE DE CONFIANCE)
# ============================================================================
print("\n6. ANALYSE PAR CATÉGORIE DE CONFIANCE...")

if 'trust_category' in df.columns:
    # Statistiques descriptives par groupe
    group_stats = df.groupby('trust_category').agg({
        'trust_general_mean': ['count', 'mean', 'std', 'min', 'max'],
    }).round(3)
    
    print("\nStatistiques par catégorie de confiance :")
    print(group_stats)
    
    # Pour chaque variable sectorielle, calculer la moyenne par groupe
    sector_group_stats = {}
    for sector_var in sector_vars:
        if sector_var in df.columns:
            stats_by_group = df.groupby('trust_category')[sector_var].agg(['mean', 'std', 'count']).round(3)
            sector_group_stats[sector_var] = stats_by_group
    
    # Sauvegarder les statistiques par groupe
    group_stats.to_csv(DATA_ANALYTICS / 'group_stats_trust.csv')
    
    # Test ANOVA entre groupes
    print("\nTests ANOVA (différences entre groupes) :")
    anova_results = []
    
    for sector_var in sector_vars[:5]:  # Limiter aux 5 premières variables
        if sector_var in df.columns:
            # Préparer les données
            anova_data = df[['trust_category', sector_var]].dropna()
            
            if len(anova_data['trust_category'].unique()) >= 2:
                # Modèle ANOVA
                model = ols(f'{sector_var} ~ C(trust_category)', data=anova_data).fit()
                anova_table = sm.stats.anova_lm(model, typ=2)
                
                sector_name = sector_var.replace('_mean', '').replace('_', ' ').title()
                anova_results.append({
                    'Secteur': sector_name,
                    'F_value': anova_table['F']['C(trust_category)'],
                    'P_value': anova_table['PR(>F)']['C(trust_category)'],
                    'Significatif': anova_table['PR(>F)']['C(trust_category)'] < 0.05
                })
                
                if anova_table['PR(>F)']['C(trust_category)'] < 0.05:
                    print(f"  {sector_name:20s} : F = {anova_table['F']['C(trust_category)']:.2f}, "
                          f"p = {anova_table['PR(>F)']['C(trust_category)']:.4f} ***")
                else:
                    print(f"  {sector_name:20s} : F = {anova_table['F']['C(trust_category)']:.2f}, "
                          f"p = {anova_table['PR(>F)']['C(trust_category)']:.4f}")
    
    # Sauvegarder les résultats ANOVA
    if anova_results:
        anova_df = pd.DataFrame(anova_results)
        anova_df.to_csv(DATA_ANALYTICS / 'anova_results.csv', index=False)

# ============================================================================
# 7. ANALYSE DES DIFFÉRENCES SECTORIELLES
# ============================================================================
print("\n7. ANALYSE DES DIFFÉRENCES SECTORIELLES...")

if diff_vars:
    print("\nDifférences moyennes (secteur - confiance générale) :")
    diff_stats = []
    
    for diff_var in diff_vars:
        sector_name = diff_var.replace('diff_', '').replace('_', ' ').title()
        mean_diff = df[diff_var].mean()
        std_diff = df[diff_var].std()
        n = df[diff_var].notna().sum()
        
        # Test t pour savoir si la différence est significativement différente de 0
        t_stat, p_value = stats.ttest_1samp(df[diff_var].dropna(), 0)
        
        diff_stats.append({
            'Secteur': sector_name,
            'Différence_moyenne': mean_diff,
            'Écart_type': std_diff,
            'N_pays': n,
            't_stat': t_stat,
            'p_value': p_value,
            'Significatif': p_value < 0.05
        })
        
        signe = "+" if mean_diff > 0 else ""
        stars = "***" if p_value < 0.001 else "**" if p_value < 0.01 else "*" if p_value < 0.05 else ""
        
        print(f"  {sector_name:20s} : {signe}{mean_diff:.3f} ± {std_diff:.3f} {stars}")
    
    # Sauvegarder les résultats
    diff_df = pd.DataFrame(diff_stats)
    diff_df.to_csv(DATA_ANALYTICS / 'difference_analysis.csv', index=False)

# ============================================================================
# 8. ANALYSE DES OUTLIERS ET PAYS INTÉRESSANTS
# ============================================================================
print("\n8. IDENTIFICATION DES PAYS INTÉRESSANTS...")

# Pays avec la plus haute confiance générale
print("\n📈 TOP 5 - CONFIANCE GÉNÉRALE ÉLEVÉE :")
top_trust = df.nlargest(5, 'trust_general_mean')[['pays', 'trust_general_mean']]
for _, row in top_trust.iterrows():
    print(f"  {row['pays']:10s} : {row['trust_general_mean']:.2f}")

# Pays avec la plus basse confiance générale
print("\n📉 TOP 5 - CONFIANCE GÉNÉRALE FAIBLE :")
bottom_trust = df.nsmallest(5, 'trust_general_mean')[['pays', 'trust_general_mean']]
for _, row in bottom_trust.iterrows():
    print(f"  {row['pays']:10s} : {row['trust_general_mean']:.2f}")

# Pays avec les plus grandes différences positives (plus de confiance dans le secteur)
if diff_vars:
    print("\n🏆 PAYS AVEC PLUS DE CONFIANCE SECTORIELLE QUE GÉNÉRALE :")
    for diff_var in diff_vars[:3]:  # 3 premières différences
        sector_name = diff_var.replace('diff_', '').replace('_', ' ').title()
        top_diff = df.nlargest(3, diff_var)[['pays', diff_var]]
        print(f"\n  {sector_name} :")
        for _, row in top_diff.iterrows():
            print(f"    {row['pays']:10s} : +{row[diff_var]:.2f}")

# ============================================================================
# 9. SAUVEGARDE DU RAPPORT COMPLET
# ============================================================================
print("\n9. GÉNÉRATION DU RAPPORT COMPLET...")

# Créer un rapport synthétique
rapport_synthese = {
    'Section': [
        'Données de base',
        'Corrélations',
        'Régression',
        'Groupes',
        'Différences'
    ],
    'Résultat': [
        f"{df.shape[0]} pays analysés",
        f"{len(corr_df)} corrélations calculées",
        f"{len(regression_results)} régressions effectuées",
        f"{len(df['trust_category'].unique()) if 'trust_category' in df.columns else 0} groupes de confiance",
        f"{len(diff_vars)} différences sectorielles analysées"
    ],
    'Détails': [
        f"{df['trust_general_mean'].notna().sum()} pays avec données de confiance générale",
        f"Corrélation moyenne (absolue) : {corr_df['abs_pearson'].mean():.3f}",
        f"R² moyen : {reg_df['R2'].mean():.3f}" if regression_results else "N/A",
        f"Test ANOVA significatif pour {sum([r['Significatif'] for r in anova_results]) if 'anova_results' in locals() else 0} secteurs",
        f"{sum([d['Significatif'] for d in diff_stats]) if 'diff_stats' in locals() else 0} différences significatives"
    ]
}

rapport_df = pd.DataFrame(rapport_synthese)
rapport_df.to_csv(DATA_ANALYTICS / 'rapport_synthese.csv', index=False)

print(f"\n✅ Rapport synthétique sauvegardé")

# ============================================================================
# 10. PROCHAINE ÉTAPE
# ============================================================================
print("\n" + "="*80)
print("RÉSUMÉ DE L'ANALYSE STATISTIQUE")
print("="*80)

print(f"\n📊 PRINCIPAUX RÉSULTATS :")

# Afficher les corrélations les plus fortes
if len(corr_df_sorted) > 0:
    strongest = corr_df_sorted.iloc[0]
    weakest = corr_df_sorted.iloc[-1]
    
    print(f"\n1. CORRÉLATION LA PLUS FORTE :")
    print(f"   {strongest['Secteur']} : r = {strongest['Pearson_r']:.3f}")
    
    print(f"\n2. CORRÉLATION LA PLUS FAIBLE :")
    print(f"   {weakest['Secteur']} : r = {weakest['Pearson_r']:.3f}")

# Interprétation
print(f"\n🔍 INTERPRÉTATION :")
print(f"   - r > 0.5 : forte corrélation positive")
print(f"   - 0.3 < r < 0.5 : corrélation modérée")
print(f"   - 0.1 < r < 0.3 : faible corrélation")
print(f"   - r < 0.1 : corrélation négligeable")

print(f"\n📋 PROCHAINE ÉTAPE :")
print(f"   Exécutez : python 05_visualizations.py")
print(f"   pour générer les visualisations")

print(f"\n📁 FICHIERS GÉNÉRÉS DANS {DATA_ANALYTICS} :")
for file in ['correlation_results.csv', 'correlation_matrix.csv', 
             'regression_results.csv', 'rapport_synthese.csv']:
    file_path = DATA_ANALYTICS / file
    if file_path.exists():
        print(f"   ✓ {file}")