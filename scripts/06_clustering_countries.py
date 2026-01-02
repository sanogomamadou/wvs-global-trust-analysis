"""
Script 6 : Apprentissage non supervisé - Clustering des pays
Objectif : Identifier des groupes de pays homogènes basés sur leurs niveaux de confiance
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import dendrogram, linkage
import pycountry
import warnings

warnings.filterwarnings('ignore')

print("="*80)
print("APPRENTISSAGE NON SUPERVISÉ : CLUSTERING DES PAYS")
print("="*80)

# ============================================================================
# CONFIGURATION
# ============================================================================
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_CURATED = BASE_DIR / "data" / "curated"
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
print("\n1. CHARGEMENT ET PRÉPARATION DES DONNÉES...")

try:
    # Charger les agrégats
    df = pd.read_parquet(DATA_CURATED / 'country_aggregates.parquet')
    print(f"✅ Données chargées : {df.shape[0]} pays")
except Exception as e:
    print(f"❌ Erreur de chargement : {e}")
    exit()

# Sélectionner les variables pour le clustering
# On utilise la moyenne de confiance générale et les institutions clés
features = ['trust_general_mean', 'Confidence_justicesystem_mean', 
            'banques_mean', 'education_mean', 'presse_mean']

# Vérifier quelles colonnes existent vraiment
available_features = [col for col in features if col in df.columns]
print(f"   Variables utilisées : {available_features}")

# ----------------------------------------------------------------------------
# AJOUT : Mapping des noms de pays
# ----------------------------------------------------------------------------
def get_country_name(code):
    try:
        # Essayer de convertir en entier si c'est une chaine
        code_int = int(str(code).split('.')[0])
        # Chercher dans pycountry (numeric)
        country = pycountry.countries.get(numeric=str(code_int).zfill(3))
        if country:
            return country.name
    except:
        pass
    
    # Si échec, retourner le code original
    return f"Country_{code}"

print("   Ajout des noms de pays réels...")
df['country_name'] = df['pays'].apply(get_country_name)
df['label'] = df['country_name'] + " (" + df['pays'].astype(str) + ")"

# Créer le dataset de clustering (sans NaN)
X_raw = df[['label'] + available_features].dropna().set_index('label')
print(f"   Pays inclus après nettoyage : {len(X_raw)}")

if len(X_raw) < 10:
    print("❌ Pas assez de données pour le clustering (min 10 pays).")
    exit()

# Standardiser les données
scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X_raw), 
                       columns=X_raw.columns, 
                       index=X_raw.index)

print(f"✅ Données standardisées")

# ============================================================================
# 2. DÉTERMINATION DU NOMBRE OPTIMAL DE CLUSTERS
# ============================================================================
print("\n2. RECHERCHE DU NOMBRE DE CLUSTERS (K)...")

inertias = []
silhouettes = []
k_range = range(2, min(11, len(X_raw)))

for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    inertias.append(kmeans.inertia_)
    silhouettes.append(silhouette_score(X_scaled, kmeans.labels_))

# Visualiser Elbow et Silhouette
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

# Elbow Method
ax1.plot(k_range, inertias, 'bo-')
ax1.set_title('Méthode du Coude (Elbow Method)')
ax1.set_xlabel('Nombre de clusters (k)')
ax1.set_ylabel('Inertie')
ax1.grid(True)

# Silhouette Score
ax2.plot(k_range, silhouettes, 'rx-')
ax2.set_title('Score de Silhouette')
ax2.set_xlabel('Nombre de clusters (k)')
ax2.set_ylabel('Score Moyen')
ax2.grid(True)

plt.tight_layout()
plt.savefig(VISUALS_DIR / '6_clustering_elbow_silhouette.png', dpi=300)
plt.close()
print(f"✅ Graphique d'optimisation sauvegardé : 6_clustering_elbow_silhouette.png")

# Choisir K optimal (celui avec le meilleur score silhouette par défaut)
best_k = k_range[np.argmax(silhouettes)]
print(f"   Meilleur k suggéré (Silhouette) : {best_k}")

# ============================================================================
# 3. K-MEANS CLUSTERING
# ============================================================================
print(f"\n3. APPLICATION DE K-MEANS (k={best_k})...")

kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
clusters = kmeans.fit_predict(X_scaled)

# Ajouter au dataframe
X_raw['cluster'] = clusters

# Comme X_raw est indexé par le label (Nom + Code), on peut sauvegarder direct
# Mais si on veut le merger au df original, il faut faire attention
# Pour la simplicité, on sauvegarde X_raw qui contient tout ce qu'il faut (Index=Label)

# Sauvegarder
X_raw[['cluster']].to_csv(DATA_ANALYTICS / 'countries_clusters.csv')
print(f"✅ Clusters sauvegardés dans countries_clusters.csv")

# Statistiques par cluster
cluster_stats = X_raw.groupby('cluster').mean()
print("\nProfil moyen des clusters (données brutes) :")
print(cluster_stats)

# ============================================================================
# 4. ANALYSE PCA
# ============================================================================
print("\n4. VISUALISATION PCA...")

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
explained_var = pca.explained_variance_ratio_

print(f"   Variance expliquée : {sum(explained_var)*100:.1f}% (PC1: {explained_var[0]*100:.1f}%, PC2: {explained_var[1]*100:.1f}%)")

# Créer dataframe pour plot
pca_df = pd.DataFrame(X_pca, columns=['PC1', 'PC2'], index=X_scaled.index)
pca_df['cluster'] = clusters

# Plot
plt.figure(figsize=(14, 10))
sns.scatterplot(data=pca_df, x='PC1', y='PC2', hue='cluster', palette='viridis', s=100, alpha=0.8)

# Ajouter les noms des pays
for i, txt in enumerate(pca_df.index):
    plt.annotate(txt, (pca_df.iloc[i]['PC1'], pca_df.iloc[i]['PC2']), 
                 fontsize=8, alpha=0.7, xytext=(5, 5), textcoords='offset points')

# Ajouter les vecteurs des variables (biplot)
scale_factor = 3  # Pour rendre les flèches visibles
components = pca.components_.T
for i, feature in enumerate(X_raw.columns[:-1]): # Exclure 'cluster'
    plt.arrow(0, 0, components[i, 0]*scale_factor, components[i, 1]*scale_factor, 
              color='r', alpha=0.5, head_width=0.1)
    plt.text(components[i, 0]*scale_factor*1.1, components[i, 1]*scale_factor*1.1, 
             feature.replace('_mean', ''), color='darkred', weight='bold')

plt.title(f'PCA des Pays - Clusters de Confiance (Variance expliquée: {sum(explained_var)*100:.1f}%)', fontsize=15)
plt.savefig(VISUALS_DIR / '7_pca_clusters_visualization.png', dpi=300)
plt.close()
print(f"✅ Graphique PCA sauvegardé : 7_pca_clusters_visualization.png")

# ============================================================================
# 5. CLUSTERING HIÉRARCHIQUE
# ============================================================================
print("\n5. DENDROGRAMME HIÉRARCHIQUE...")

# Linkage matrix
Z = linkage(X_scaled, method='ward')

plt.figure(figsize=(15, 8))
dendrogram(Z, labels=X_scaled.index, leaf_rotation=90, leaf_font_size=8)
plt.title('Dendrogramme de Classification Hiérarchique des Pays')
plt.xlabel('Pays')
plt.ylabel('Distance (Ward)')
plt.tight_layout()
plt.savefig(VISUALS_DIR / '8_dendrogram_hierarchical.png', dpi=300)
plt.close()
print(f"✅ Dendrogramme sauvegardé : 8_dendrogram_hierarchical.png")

# ============================================================================
# 6. INTERPRÉTATION ET RAPPORT
# ============================================================================
print("\n6. GÉNÉRATION DU RAPPORT D'INTERPRÉTATION...")

with open(DATA_ANALYTICS / 'clusters_interpretation.txt', 'w', encoding='utf-8') as f:
    f.write("="*80 + "\n")
    f.write("INTERPRÉTATION DES CLUSTERS DE CONFIANCE\n")
    f.write("="*80 + "\n\n")
    
    f.write(f"Nombre de pays analysés : {len(X_raw)}\n")
    f.write(f"Nombre optimal de clusters identifié : {best_k}\n\n")
    
    for c in sorted(X_raw['cluster'].unique()):
        # Pays du cluster (Index est maintenant le label)
        countries = X_raw[X_raw['cluster'] == c].index.tolist()
        
        # Moyennes du cluster
        means = X_raw[X_raw['cluster'] == c].mean(numeric_only=True)
        
        f.write(f"CLUSTER {c} ({len(countries)} pays)\n")
        f.write("-" * 40 + "\n")
        
        # Profil
        f.write("Profil moyen :\n")
        for var in available_features:
            global_mean = X_raw[var].mean()
            diff = means[var] - global_mean
            diff_pct = (diff / global_mean) * 100
            
            sign = "+" if diff > 0 else ""
            f.write(f"  • {var:30s} : {means[var]:.2f} ({sign}{diff_pct:.1f}% vs moyenne globale)\n")
            
        f.write(f"\nPays membres : {', '.join(countries[:10])}")
        if len(countries) > 10:
            f.write(f"... et {len(countries)-10} autres")
        f.write("\n\n")

print(f"✅ Rapport généré : clusters_interpretation.txt")

print("\n" + "="*80)
print("TERMINE")
print("="*80)
