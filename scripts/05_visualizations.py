"""
Script 5 : Génération des visualisations
Auteur : [Votre nom]
Date : [Date]
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print("GÉNÉRATION DES VISUALISATIONS")
print("="*80)

# ============================================================================
# CONFIGURATION
# ============================================================================
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_CURATED = BASE_DIR / "data" / "curated"
DATA_ANALYTICS = BASE_DIR / "data" / "analytics"
VISUALS_DIR = DATA_ANALYTICS / "visualizations"
VISUALS_DIR.mkdir(parents=True, exist_ok=True)

# Configuration matplotlib
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = [12, 8]
plt.rcParams['font.size'] = 11
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.titleweight'] = 'bold'

# ============================================================================
# 1. CHARGEMENT DES DONNÉES
# ============================================================================
print("\n1. CHARGEMENT DES DONNÉES...")

try:
    # Données agrégées
    df = pd.read_parquet(DATA_CURATED / 'country_aggregates.parquet')
    print(f"✅ Données agrégées : {df.shape[0]} pays")
    
    # Résultats de corrélation
    corr_results = pd.read_csv(DATA_ANALYTICS / 'correlation_results.csv')
    print(f"✅ Résultats de corrélation : {len(corr_results)} secteurs")
    
except Exception as e:
    print(f"❌ Erreur lors du chargement : {e}")
    print("   Assurez-vous d'avoir exécuté les scripts précédents")
    exit()

# ============================================================================
# 2. HEATMAP DES CORRÉLATIONS
# ============================================================================
print("\n2. CRÉATION DE LA HEATMAP DES CORRÉLATIONS...")

# Sélectionner les variables avec 'mean' pour la matrice
sector_vars = [col for col in df.columns if '_mean' in col and col != 'trust_general_mean']

if len(sector_vars) >= 3:  # Au moins 3 variables pour une heatmap intéressante
    # Préparer les données
    heatmap_data = df[['trust_general_mean'] + sector_vars[:8]].dropna()  # Limiter à 8 variables
    
    if len(heatmap_data) >= 5:
        # Calculer la matrice de corrélation
        corr_matrix = heatmap_data.corr()
        
        # Renommer les colonnes pour plus de clarté
        new_names = {}
        for col in corr_matrix.columns:
            new_name = col.replace('_mean', '').replace('_', ' ').title()
            new_name = new_name.replace('Trust General', 'Confiance Générale')
            new_names[col] = new_name
        
        corr_matrix_renamed = corr_matrix.rename(columns=new_names, index=new_names)
        
        # Créer la figure
        fig, ax = plt.subplots(figsize=(14, 10))
        
        # Heatmap
        sns.heatmap(corr_matrix_renamed, 
                   annot=True, 
                   fmt=".2f", 
                   cmap="RdBu_r",
                   center=0,
                   square=True,
                   linewidths=0.5,
                   linecolor='white',
                   cbar_kws={"shrink": 0.8, "label": "Coefficient de corrélation"},
                   ax=ax)
        
        # Titre
        ax.set_title("Matrice de corrélation : Confiance générale vs Secteurs d'activité\n",
                    fontsize=16, fontweight='bold', pad=20)
        
        # Améliorer la lisibilité
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        
        # Sauvegarder
        plt.tight_layout()
        plt.savefig(VISUALS_DIR / '1_correlation_heatmap.png', dpi=300, bbox_inches='tight')
        plt.savefig(VISUALS_DIR / '1_correlation_heatmap.pdf', bbox_inches='tight')
        plt.close()
        
        print(f"✅ Heatmap sauvegardée : 1_correlation_heatmap.png")
    else:
        print("⚠️  Pas assez de données pour la heatmap")
else:
    print("⚠️  Pas assez de variables sectorielles pour la heatmap")

# ============================================================================
# 3. SCATTER PLOTS PAR SECTEUR
# ============================================================================
print("\n3. CRÉATION DES SCATTER PLOTS PAR SECTEUR...")

# Définir les secteurs principaux à visualiser
secteurs_principaux = [
    ('Confidence_justicesystem_mean', 'Santé (Justice)', '#2E86AB'),
    ('banques_mean', 'Finance (Banques)', '#A23B72'),
    ('education_mean', 'Éducation', '#F18F01'),
    ('presse_mean', 'Médias/Presse', '#C73E1D')
]

# Filtrer les secteurs disponibles
secteurs_a_visualiser = []
for var, nom, couleur in secteurs_principaux:
    if var in df.columns:
        secteurs_a_visualiser.append((var, nom, couleur))

if len(secteurs_a_visualiser) >= 2:
    # Créer une figure avec subplots
    n_rows = (len(secteurs_a_visualiser) + 1) // 2
    fig, axes = plt.subplots(n_rows, 2, figsize=(16, 6 * n_rows))
    
    if n_rows == 1:
        axes = axes.reshape(1, -1)
    
    axes = axes.flatten()
    
    for idx, (var, nom, couleur) in enumerate(secteurs_a_visualiser):
        if idx < len(axes):
            ax = axes[idx]
            
            # Données pour ce secteur
            plot_data = df[['trust_general_mean', var, 'pays']].dropna()
            
            if len(plot_data) >= 5:
                # Scatter plot
                scatter = ax.scatter(plot_data['trust_general_mean'], 
                                    plot_data[var], 
                                    alpha=0.7, 
                                    color=couleur,
                                    s=80,  # Taille des points
                                    edgecolor='white',
                                    linewidth=0.5)
                
                # Ligne de régression
                z = np.polyfit(plot_data['trust_general_mean'], plot_data[var], 1)
                p = np.poly1d(z)
                x_range = np.linspace(plot_data['trust_general_mean'].min(), 
                                     plot_data['trust_general_mean'].max(), 100)
                ax.plot(x_range, p(x_range), 
                       color='darkred', 
                       linewidth=2.5, 
                       linestyle='--',
                       alpha=0.8,
                       label='Régression linéaire')
                
                # Calculer R²
                correlation = np.corrcoef(plot_data['trust_general_mean'], plot_data[var])[0,1]
                r_squared = correlation ** 2
                
                # Annoter quelques pays intéressants
                # Top 3 par confiance sectorielle
                top_countries = plot_data.nlargest(3, var)
                for _, row in top_countries.iterrows():
                    ax.annotate(row['pays'], 
                               xy=(row['trust_general_mean'], row[var]),
                               xytext=(5, 5), 
                               textcoords='offset points',
                               fontsize=8,
                               fontweight='bold',
                               alpha=0.8,
                               bbox=dict(boxstyle='round,pad=0.2', 
                                        facecolor='yellow', 
                                        alpha=0.3))
                
                # Configuration
                ax.set_xlabel('Confiance Générale (moyenne)', fontsize=11, fontweight='bold')
                ax.set_ylabel(f'Confiance {nom}', fontsize=11, fontweight='bold')
                ax.set_title(f'Confiance Générale vs {nom}', fontsize=13, fontweight='bold', pad=12)
                
                # Grille
                ax.grid(True, alpha=0.3, linestyle='--')
                
                # Légende avec R²
                ax.text(0.05, 0.95, f'R² = {r_squared:.3f}', 
                       transform=ax.transAxes,
                       fontsize=10,
                       fontweight='bold',
                       verticalalignment='top',
                       bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))
                
                # Ajuster les limites
                ax.set_xlim(plot_data['trust_general_mean'].min() - 0.1, 
                           plot_data['trust_general_mean'].max() + 0.1)
                ax.set_ylim(plot_data[var].min() - 0.1, 
                           plot_data[var].max() + 0.1)
                
                # Légende
                ax.legend(loc='lower right', fontsize=9)
            else:
                ax.text(0.5, 0.5, f'Données insuffisantes\npour {nom}', 
                       ha='center', va='center', fontsize=12)
                ax.set_title(f'Confiance Générale vs {nom}', fontsize=13, fontweight='bold')
    
    # Masquer les axes non utilisés
    for idx in range(len(secteurs_a_visualiser), len(axes)):
        axes[idx].set_visible(False)
    
    # Titre principal
    plt.suptitle("Relation entre confiance générale et confiance sectorielle", 
                fontsize=16, fontweight='bold', y=1.02)
    
    # Ajuster l'espacement
    plt.tight_layout()
    
    # Sauvegarder
    plt.savefig(VISUALS_DIR / '2_scatter_plots_sectors.png', dpi=300, bbox_inches='tight')
    plt.savefig(VISUALS_DIR / '2_scatter_plots_sectors.pdf', bbox_inches='tight')
    plt.close()
    
    print(f"✅ Scatter plots sauvegardés : 2_scatter_plots_sectors.png")
else:
    print("⚠️  Pas assez de secteurs pour les scatter plots")

# ============================================================================
# 4. BAR CHART DES CORRÉLATIONS
# ============================================================================
print("\n4. CRÉATION DU BAR CHART DES CORRÉLATIONS...")

if len(corr_results) > 0:
    # Trier par corrélation
    corr_sorted = corr_results.sort_values('Pearson_r', ascending=True)
    
    # Créer la figure
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Barres horizontales
    colors = []
    for r in corr_sorted['Pearson_r']:
        if r > 0.5:
            colors.append('#2E86AB')  # Bleu fort
        elif r > 0.3:
            colors.append('#5DADE2')  # Bleu moyen
        elif r > 0.1:
            colors.append('#AED6F1')  # Bleu clair
        elif r > -0.1:
            colors.append('#F7F9F9')  # Gris très clair
        elif r > -0.3:
            colors.append('#FADBD8')  # Rouge clair
        elif r > -0.5:
            colors.append('#F1948A')  # Rouge moyen
        else:
            colors.append('#E74C3C')  # Rouge fort
    
    bars = ax.barh(corr_sorted['Secteur'], corr_sorted['Pearson_r'], 
                   color=colors, edgecolor='black', linewidth=0.5)
    
    # Ajouter les valeurs sur les barres
    for i, (bar, row) in enumerate(zip(bars, corr_sorted.itertuples())):
        # Déterminer la position du texte
        x_pos = bar.get_width() + (0.02 if bar.get_width() >= 0 else -0.05)
        ha = 'left' if bar.get_width() >= 0 else 'right'
        
        # Texte avec corrélation et significativité
        text = f"r = {row.Pearson_r:.3f}"
        if hasattr(row, 'Pearson_p'):
            if row.Pearson_p < 0.001:
                text += "***"
            elif row.Pearson_p < 0.01:
                text += "**"
            elif row.Pearson_p < 0.05:
                text += "*"
        
        # Ajouter le nombre de pays
        if hasattr(row, 'N_pays'):
            text += f"\n(N={row.N_pays})"
        
        ax.text(x_pos, bar.get_y() + bar.get_height()/2, text,
                ha=ha, va='center', fontsize=9, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))
    
    # Ligne verticale à 0
    ax.axvline(x=0, color='black', linestyle='-', linewidth=1, alpha=0.5)
    
    # Configuration
    ax.set_xlabel('Coefficient de corrélation (Pearson)', fontsize=12, fontweight='bold')
    ax.set_title('Corrélations entre confiance générale et confiance sectorielle', 
                fontsize=14, fontweight='bold', pad=20)
    ax.set_xlim(-0.8, 0.8)
    
    # Grille
    ax.grid(True, axis='x', alpha=0.3, linestyle='--')
    
    # Légende de significativité
    ax.text(0.98, 0.02, "*** p < 0.001 | ** p < 0.01 | * p < 0.05",
            transform=ax.transAxes, ha='right', fontsize=9,
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(VISUALS_DIR / '3_correlation_barchart.png', dpi=300, bbox_inches='tight')
    plt.savefig(VISUALS_DIR / '3_correlation_barchart.pdf', bbox_inches='tight')
    plt.close()
    
    print(f"✅ Bar chart des corrélations sauvegardé : 3_correlation_barchart.png")
else:
    print("⚠️  Pas de résultats de corrélation à visualiser")

# ============================================================================
# 5. BOX PLOTS PAR CATÉGORIE DE CONFIANCE
# ============================================================================
print("\n5. CRÉATION DES BOX PLOTS PAR CATÉGORIE...")

if 'trust_category' in df.columns and len(secteurs_a_visualiser) > 0:
    # Limiter à 4 secteurs principaux
    sectors_to_plot = [var for var, _, _ in secteurs_a_visualiser[:4]]
    
    # Créer une figure
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    for idx, sector_var in enumerate(sectors_to_plot):
        if idx < len(axes):
            ax = axes[idx]
            
            # Nom du secteur
            sector_name = sector_var.replace('_mean', '').replace('_', ' ').title()
            
            # Préparer les données
            plot_data = df[['trust_category', sector_var]].dropna()
            
            if len(plot_data) > 0:
                # Box plot
                categories = sorted(plot_data['trust_category'].unique())
                box_data = [plot_data[plot_data['trust_category'] == cat][sector_var] 
                           for cat in categories]
                
                box = ax.boxplot(box_data, 
                                labels=categories,
                                patch_artist=True,
                                medianprops=dict(color='red', linewidth=2),
                                boxprops=dict(facecolor='lightblue', alpha=0.7))
                
                # Ajouter les points individuels (jitter)
                for i, cat in enumerate(categories):
                    cat_data = plot_data[plot_data['trust_category'] == cat][sector_var]
                    # Ajouter un peu de jitter
                    x = np.random.normal(i + 1, 0.04, size=len(cat_data))
                    ax.scatter(x, cat_data, alpha=0.5, color='gray', s=30, edgecolor='white')
                
                # Configuration
                ax.set_xlabel('Catégorie de confiance générale', fontsize=11)
                ax.set_ylabel(f'Confiance {sector_name}', fontsize=11)
                ax.set_title(f'Distribution de la confiance {sector_name}\npar niveau de confiance générale', 
                           fontsize=12, fontweight='bold', pad=10)
                
                # Grille
                ax.grid(True, alpha=0.3, axis='y', linestyle='--')
                
                # Ajouter la moyenne
                for i, cat in enumerate(categories):
                    mean_val = plot_data[plot_data['trust_category'] == cat][sector_var].mean()
                    ax.axhline(y=mean_val, xmin=(i+0.7)/len(categories), 
                              xmax=(i+1.3)/len(categories), 
                              color='green', linestyle='-', linewidth=2, 
                              alpha=0.7, label='Moyenne' if i == 0 else "")
                
                # Statistiques ANOVA (simplifiées)
                if len(categories) >= 2:
                    from scipy.stats import f_oneway
                    anova_data = [plot_data[plot_data['trust_category'] == cat][sector_var] 
                                 for cat in categories]
                    f_stat, p_val = f_oneway(*anova_data)
                    
                    # Afficher le résultat ANOVA
                    significance = ""
                    if p_val < 0.001:
                        significance = "***"
                    elif p_val < 0.01:
                        significance = "**"
                    elif p_val < 0.05:
                        significance = "*"
                    
                    ax.text(0.02, 0.98, f"ANOVA: p = {p_val:.4f}{significance}", 
                           transform=ax.transAxes, fontsize=9, fontweight='bold',
                           verticalalignment='top',
                           bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    # Masquer les axes non utilisés
    for idx in range(len(sectors_to_plot), len(axes)):
        axes[idx].set_visible(False)
    
    # Titre principal
    plt.suptitle("Distribution de la confiance sectorielle selon le niveau de confiance générale des pays", 
                fontsize=15, fontweight='bold', y=1.02)
    
    plt.tight_layout()
    plt.savefig(VISUALS_DIR / '4_boxplots_by_category.png', dpi=300, bbox_inches='tight')
    plt.savefig(VISUALS_DIR / '4_boxplots_by_category.pdf', bbox_inches='tight')
    plt.close()
    
    print(f"✅ Box plots sauvegardés : 4_boxplots_by_category.png")
else:
    print("⚠️  Pas de catégorie de confiance ou de secteurs à visualiser")

# ============================================================================
# 6. VISUALISATION DES DIFFÉRENCES SECTORIELLES
# ============================================================================
print("\n6. VISUALISATION DES DIFFÉRENCES SECTORIELLES...")

# Chercher les variables de différence
diff_vars = [col for col in df.columns if col.startswith('diff_')]

if len(diff_vars) >= 2:
    # Préparer les données
    diff_data = []
    for diff_var in diff_vars[:6]:  # Limiter à 6 différences
        sector_name = diff_var.replace('diff_', '').replace('_', ' ').title()
        mean_diff = df[diff_var].mean()
        std_diff = df[diff_var].std()
        diff_data.append({
            'Secteur': sector_name,
            'Différence moyenne': mean_diff,
            'Erreur standard': std_diff / np.sqrt(df[diff_var].notna().sum())
        })
    
    diff_df = pd.DataFrame(diff_data)
    
    # Trier par différence
    diff_df = diff_df.sort_values('Différence moyenne')
    
    # Créer la figure
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Barres avec erreurs
    x_pos = np.arange(len(diff_df))
    bars = ax.barh(x_pos, diff_df['Différence moyenne'], 
                  xerr=diff_df['Erreur standard'],
                  color=plt.cm.RdYlBu(np.linspace(0.2, 0.8, len(diff_df))),
                  edgecolor='black', linewidth=0.5,
                  error_kw=dict(ecolor='black', lw=1, capsize=3, capthick=1))
    
    # Ligne verticale à 0
    ax.axvline(x=0, color='black', linestyle='-', linewidth=1.5, alpha=0.7)
    
    # Ajouter les valeurs
    for i, (bar, row) in enumerate(zip(bars, diff_df.itertuples())):
        # Position du texte
        x_pos_text = bar.get_width() + (0.05 if bar.get_width() >= 0 else -0.1)
        ha = 'left' if bar.get_width() >= 0 else 'right'
        
        # Texte
        text = f"{row._2:.3f}"
        if row._2 > 0:
            text = "+" + text
        
        ax.text(x_pos_text, bar.get_y() + bar.get_height()/2, text,
                ha=ha, va='center', fontsize=10, fontweight='bold')
    
    # Configuration
    ax.set_yticks(x_pos)
    ax.set_yticklabels(diff_df['Secteur'], fontsize=11)
    ax.set_xlabel('Différence moyenne (Secteur - Confiance Générale)', 
                 fontsize=12, fontweight='bold')
    ax.set_title("Écart moyen entre confiance sectorielle et confiance générale", 
                fontsize=14, fontweight='bold', pad=20)
    
    # Grille
    ax.grid(True, axis='x', alpha=0.3, linestyle='--')
    
    # Zone colorée pour les différences positives/négatives
    ax.axvspan(0, ax.get_xlim()[1], alpha=0.1, color='green', label='Confiance sectorielle > Générale')
    ax.axvspan(ax.get_xlim()[0], 0, alpha=0.1, color='red', label='Confiance sectorielle < Générale')
    
    # Légende
    ax.legend(loc='upper right', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(VISUALS_DIR / '5_sectoral_differences.png', dpi=300, bbox_inches='tight')
    plt.savefig(VISUALS_DIR / '5_sectoral_differences.pdf', bbox_inches='tight')
    plt.close()
    
    print(f"✅ Différences sectorielles sauvegardées : 5_sectoral_differences.png")
else:
    print("⚠️  Pas assez de variables de différence")

# ============================================================================
# 7. RAPPORT DE SYNTHÈSE
# ============================================================================
print("\n7. CRÉATION DU RAPPORT DE SYNTHÈSE...")

# Générer un rapport texte avec les principales découvertes
with open(VISUALS_DIR / '6_synthese_resultats.txt', 'w', encoding='utf-8') as f:
    f.write("="*80 + "\n")
    f.write("RAPPORT DE SYNTHÈSE - ANALYSE WVS\n")
    f.write("="*80 + "\n\n")
    
    f.write("1. DONNÉES DE BASE\n")
    f.write("-"*40 + "\n")
    f.write(f"• Nombre de pays analysés : {df.shape[0]}\n")
    if 'trust_category' in df.columns:
        for category in df['trust_category'].value_counts().sort_index().items():
            f.write(f"• Pays avec confiance {category[0].lower()} : {category[1]}\n")
    
    f.write("\n2. CORRÉLATIONS PRINCIPALES\n")
    f.write("-"*40 + "\n")
    if len(corr_results) > 0:
        # Top 3 corrélations positives
        top_positive = corr_results.nlargest(3, 'Pearson_r')
        f.write("Corrélations positives les plus fortes :\n")
        for _, row in top_positive.iterrows():
            f.write(f"• {row['Secteur']} : r = {row['Pearson_r']:.3f}\n")
        
        # Top 3 corrélations négatives
        top_negative = corr_results.nsmallest(3, 'Pearson_r')
        if len(top_negative) > 0 and top_negative.iloc[0]['Pearson_r'] < 0:
            f.write("\nCorrélations négatives les plus fortes :\n")
            for _, row in top_negative.iterrows():
                if row['Pearson_r'] < 0:
                    f.write(f"• {row['Secteur']} : r = {row['Pearson_r']:.3f}\n")
    
    f.write("\n3. DIFFÉRENCES SECTORIELLES\n")
    f.write("-"*40 + "\n")
    if 'diff_vars' in locals() and len(diff_vars) > 0:
        for diff_var in diff_vars[:5]:
            sector_name = diff_var.replace('diff_', '').replace('_', ' ').title()
            mean_diff = df[diff_var].mean()
            if mean_diff > 0:
                f.write(f"• {sector_name} : +{mean_diff:.3f} (supérieure à la confiance générale)\n")
            else:
                f.write(f"• {sector_name} : {mean_diff:.3f} (inférieure à la confiance générale)\n")
    
    f.write("\n4. VISUALISATIONS GÉNÉRÉES\n")
    f.write("-"*40 + "\n")
    vis_files = list(VISUALS_DIR.glob('*.png'))
    for i, vis_file in enumerate(sorted(vis_files), 1):
        f.write(f"{i}. {vis_file.name}\n")
    
    f.write("\n5. RECOMMANDATIONS\n")
    f.write("-"*40 + "\n")
    f.write("• Les secteurs avec une forte corrélation positive peuvent bénéficier\n")
    f.write("  d'initiatives qui renforcent la confiance générale.\n")
    f.write("• Les secteurs avec une faible corrélation nécessitent des approches\n")
    f.write("  spécifiques et ciblées.\n")
    f.write("• Les pays avec une confiance générale élevée sont des terrains\n")
    f.write("  propices pour l'introduction de nouvelles institutions.\n")

print(f"✅ Rapport de synthèse sauvegardé : 6_synthese_resultats.txt")

# ============================================================================
# 8. PROCHAINE ÉTAPE
# ============================================================================
print("\n" + "="*80)
print("VISUALISATIONS TERMINÉES")
print("="*80)

print(f"\n✅ TOUTES LES VISUALISATIONS ONT ÉTÉ CRÉÉES DANS :")
print(f"   {VISUALS_DIR}")

print(f"\n📁 FICHIERS GÉNÉRÉS :")
vis_files = list(VISUALS_DIR.glob('*'))
for file in sorted(vis_files):
    size_kb = file.stat().st_size / 1024
    print(f"   • {file.name:30s} : {size_kb:6.1f} KB")

print(f"\n📋 PROCHAINE ÉTAPE :")
print(f"   Utilisez ces visualisations dans votre article scientifique.")
print(f"   Consultez le rapport de synthèse pour les résultats clés.")
print(f"   Structurez votre article selon le plan fourni précédemment.")

print(f"\n🎯 POINTS CLÉS POUR L'ARTICLE :")
print(f"   1. Présentez les corrélations principales (heatmap + bar chart)")
print(f"   2. Montrez les relations secteur par secteur (scatter plots)")
print(f"   3. Analysez les différences entre pays (box plots)")
print(f"   4. Formulez des recommandations par secteur")