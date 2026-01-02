"""
Script 8 : Analyse Avancée - Corrélations partielles, Médiation et Modération
Objectif : Aller au-delà des corrélations simples pour comprendre les mécanismes
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import statsmodels.api as sm
from statsmodels.formula.api import ols
import warnings

warnings.filterwarnings('ignore')

print("="*80)
print("ANALYSE AVANCÉE : MÉDIATION & MODÉRATION")
print("="*80)

# ============================================================================
# CONFIGURATION
# ============================================================================
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_CLEANSED = BASE_DIR / "data" / "cleansed"
DATA_ANALYTICS = BASE_DIR / "data" / "analytics"
VISUALS_DIR = DATA_ANALYTICS / "visualizations"
VISUALS_DIR.mkdir(parents=True, exist_ok=True)

# Configuration graphique
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = [12, 8]

# ============================================================================
# 1. PRÉPARATION DES DONNÉES
# ============================================================================
print("\n1. PRÉPARATION DES DONNÉES...")

try:
    df = pd.read_parquet(DATA_CLEANSED / 'wvs_cleaned.parquet')
    print(f"✅ Données chargées : {df.shape[0]:,} observations")
except:
    print("❌ Erreur de chargement.")
    exit()

# Variables clés
target = 'confiance_generale'
mediator = 'Confidence_justicesystem'  # Justice comme médiateur probable
moderator = 'education'                # Éducation comme modérateur
control_vars = ['age', 'revenu']

# Créer un dataset propre
analysis_df = df[[target, mediator, moderator] + control_vars].dropna()
print(f"✅ Données prêtes pour analyse : {len(analysis_df):,} observations")

# Standardiser pour faciliter l'interprétation des coefficients (Beta)
analysis_std = (analysis_df - analysis_df.mean()) / analysis_df.std()

# ============================================================================
# 2. CORRÉLATIONS PARTIELLES
# ============================================================================
print("\n2. CORRÉLATIONS PARTIELLES (Contrôle: Age, Revenu)...")

# Matrice de corrélation simple
simple_corr = analysis_df.corr()

# Corrélation partielle : Confiance Générale vs Justice (contrôlant Age et Revenu)
# On utilise les résidus de régression linéaire
# 1. Regresser Target sur Controls
r1 = sm.OLS(analysis_df[target], sm.add_constant(analysis_df[control_vars])).fit().resid
# 2. Regresser Mediator sur Controls
r2 = sm.OLS(analysis_df[mediator], sm.add_constant(analysis_df[control_vars])).fit().resid
# 3. Corrélation des résidus
partial_corr = np.corrcoef(r1, r2)[0, 1]

print(f"   Corrélation simple (Générale vs Justice) : r = {simple_corr.loc[target, mediator]:.3f}")
print(f"   Corrélation partielle (contrôle Age/Rev): r = {partial_corr:.3f}")

# Visualisation heatmap partielle (simulée ici par matrice simple pour l'exemple)
plt.figure(figsize=(10, 8))
sns.heatmap(simple_corr, annot=True, cmap="coolwarm", fmt=".2f", vmin=-1, vmax=1)
plt.title("Matrice de Corrélation (Pearson)")
plt.savefig(VISUALS_DIR / '12_partial_correlations_heatmap.png', dpi=300)
plt.close()
print("✅ Heatmap sauvegardée : 12_partial_correlations_heatmap.png")

# ============================================================================
# 3. ANALYSE DE MÉDIATION
# ============================================================================
print("\n3. ANALYSE DE MÉDIATION...")
print("Hypothèse : L'âge influence la confiance générale VIA la confiance en la justice ?")
print("Chemin : Age (X) -> Justice (M) -> Confiance Générale (Y)")

# Étape 1 : X -> Y (Total Effect)
model_total = ols(f"{target} ~ age + revenu", data=analysis_std).fit()
c_path = model_total.params['age']

# Étape 2 : X -> M (a path)
model_m = ols(f"{mediator} ~ age + revenu", data=analysis_std).fit()
a_path = model_m.params['age']

# Étape 3 : M -> Y (b path) contrôlant pour X
model_y = ols(f"{target} ~ {mediator} + age + revenu", data=analysis_std).fit()
b_path = model_y.params[mediator]
c_prime_path = model_y.params['age'] # Direct effect

# Calculs
indirect_effect = a_path * b_path
total_effect_check = indirect_effect + c_prime_path
percent_mediated = (indirect_effect / total_effect_check) * 100 if abs(total_effect_check) > 0.001 else 0

with open(DATA_ANALYTICS / 'mediation_analysis_results.txt', 'w', encoding='utf-8') as f:
    f.write("="*80 + "\n")
    f.write("RÉSULTATS DE L'ANALYSE DE MÉDIATION (Baron & Kenny)\n")
    f.write("="*80 + "\n\n")
    f.write(f"Modèle : Age (X) -> Justice (M) -> Confiance Générale (Y)\n")
    f.write(f"Contrôle : Revenu\n\n")
    
    f.write(f"1. Effet Total (c) : {c_path:.4f} (p={model_total.pvalues['age']:.4f})\n")
    f.write(f"2. Effet X->M (a)  : {a_path:.4f} (p={model_m.pvalues['age']:.4f})\n")
    f.write(f"3. Effet M->Y (b)  : {b_path:.4f} (p={model_y.pvalues[mediator]:.4f})\n")
    f.write(f"4. Effet Direct (c'): {c_prime_path:.4f} (p={model_y.pvalues['age']:.4f})\n\n")
    
    f.write(f"Effet Indirect (a*b) : {indirect_effect:.4f}\n")
    f.write(f"% Médiatisé : {percent_mediated:.1f}%\n")
    
    if abs(indirect_effect) > 0.01 and model_m.pvalues['age'] < 0.05 and model_y.pvalues[mediator] < 0.05:
        f.write("\nCONCLUSION : Il y a un effet de médiation significatif.\n")
        f.write("Une partie de l'effet de l'âge sur la confiance générale passe par la perception de la justice.\n")
    else:
        f.write("\nCONCLUSION : Pas de médiation significative détectée.\n")

print("✅ Rapport de médiation généré : mediation_analysis_results.txt")

# ============================================================================
# 4. ANALYSE DE MODÉRATION
# ============================================================================
print("\n4. ANALYSE DE MODÉRATION...")
print("Hypothèse : L'éducation modère-t-elle le lien Justice -> Confiance Générale ?")

# Créer le terme d'interaction
analysis_std['interaction'] = analysis_std[mediator] * analysis_std[moderator]

# Modèle de modération
model_mod = ols(f"{target} ~ {mediator} + {moderator} + interaction + age + revenu", data=analysis_std).fit()

print(f"   Terme d'interaction : Beta = {model_mod.params['interaction']:.4f}, p = {model_mod.pvalues['interaction']:.4f}")

# Visualisation des effets d'interaction (Simple Slopes plot simplifié)
# On divise l'éducation en 3 groupes (Bas, Moyen, Haut)
pd.options.mode.chained_assignment = None
analysis_df['educ_group'] = pd.qcut(analysis_df[moderator], q=3, labels=['Faible', 'Moyenne', 'Haute'])

plt.figure(figsize=(10, 6))
sns.lmplot(x=mediator, y=target, hue='educ_group', data=analysis_df.sample(2000), # Sample pour lisibilité
           scatter_kws={'alpha': 0.1}, line_kws={'linewidth': 2},
           height=6, aspect=1.5, palette='viridis')

plt.title("Effet modérateur de l'éducation sur la relation Justice -> Confiance")
plt.xlabel("Confiance Justice")
plt.ylabel("Confiance Générale")
plt.tight_layout()
plt.savefig(VISUALS_DIR / '13_moderation_analysis.png', dpi=300)
plt.close()

print("✅ Graphique de modération sauvegardé : 13_moderation_analysis.png")

print("\n" + "="*80)
print("TERMINE")
print("="*80)
