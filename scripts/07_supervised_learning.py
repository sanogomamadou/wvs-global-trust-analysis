"""
Script 7 : Apprentissage supervisé - Prédiction de la confiance générale
Objectif : Prédire le niveau de confiance générale d'un individu à partir de ses caractéristiques
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import warnings

warnings.filterwarnings('ignore')

print("="*80)
print("APPRENTISSAGE SUPERVISÉ : PRÉDICTION DE LA CONFIANCE")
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
print("\n1. PRÉPARATION DES DONNÉES INDIVIDUELLES...")

try:
    # Charger les données nettoyées
    df = pd.read_parquet(DATA_CLEANSED / 'wvs_cleaned.parquet')
    print(f"✅ Données chargées : {df.shape[0]:,} observations")
except Exception as e:
    print(f"❌ Erreur de chargement : {e}")
    exit()

# Sélectionner les variables
# On utilise les noms exacts du script de nettoyage
target = 'confiance_generale'
features = ['Confidence_justicesystem', 'confiance_banques', 'confiance_education',
            'confiance_presse', 'science_technologie', 'age', 'education', 'revenu', 'sexe']

print(f"   Target : {target}")
print(f"   Features potentielles : {len(features)}")

# Vérifier présence
available_features = [f for f in features if f in df.columns]
missing_features = [f for f in features if f not in df.columns]

if missing_features:
    print(f"⚠️  Features manquantes : {missing_features}")

# Créer dataset ML
ml_data = df[[target] + available_features].copy()

# Encodage du sexe (Homme/Femme -> 0/1)
if 'sexe' in ml_data.columns:
    ml_data['sexe_encoded'] = ml_data['sexe'].apply(lambda x: 1 if x == 'Femme' else 0)
    available_features.remove('sexe')
    available_features.append('sexe_encoded')

# Supprimer les lignes avec NaN
ml_data = ml_data[[target] + available_features].dropna()
print(f"✅ Données prêtes après nettoyage : {len(ml_data):,} observations")

if len(ml_data) < 1000:
    print("⚠️  Attention : Peu de données disponibles pour le ML.")

# Séparation X/y
X = ml_data[available_features]
y = ml_data[target]

# Split Train/Test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"   Train set : {len(X_train):,}")
print(f"   Test set  : {len(X_test):,}")

# Standardisation
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns)
X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns)

# ============================================================================
# 2. ENTRAÎNEMENT & ÉVALUATION DES MODÈLES
# ============================================================================
print("\n2. ENTRAÎNEMENT ET COMPARASON DES MODÈLES...")

models = {
    'Linear Regression': LinearRegression(),
    'Ridge': Ridge(alpha=1.0),
    'Lasso': Lasso(alpha=0.01),
    'Decision Tree': DecisionTreeRegressor(max_depth=5, random_state=42),
    'Random Forest': RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42)
}

results = []

for name, model in models.items():
    print(f"   Training {name}...")
    
    # Entraînement
    model.fit(X_train_scaled, y_train)
    
    # Prédictions
    y_pred = model.predict(X_test_scaled)
    
    # Métriques
    r2 = r2_score(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    
    results.append({
        'Modèle': name,
        'R2': r2,
        'MSE': mse,
        'MAE': mae
    })

# Créer DataFrame des résultats
results_df = pd.DataFrame(results).sort_values('R2', ascending=False)
results_df.to_csv(DATA_ANALYTICS / 'ml_models_comparison.csv', index=False)

print("\n🏆 RÉSULTATS COMPARATIFS :")
print(results_df.to_string(index=False))

# Sélectionner le meilleur modèle
best_model_name = results_df.iloc[0]['Modèle']
best_model = models[best_model_name]
print(f"\n✅ Meilleur modèle sélectionné : {best_model_name}")

# ============================================================================
# 3. ANALYSE D'IMPORTANCE DES FEATURES
# ============================================================================
print("\n3. ANALYSE D'IMPORTANCE DES VARIABLES...")

feature_importance = None

if hasattr(best_model, 'feature_importances_'):
    # Pour arbres/forêts
    importances = best_model.feature_importances_
    feature_importance = pd.DataFrame({'feature': available_features, 'importance': importances})
elif hasattr(best_model, 'coef_'):
    # Pour modèles linéaires
    importances = np.abs(best_model.coef_)
    feature_importance = pd.DataFrame({'feature': available_features, 'importance': importances})

if feature_importance is not None:
    feature_importance = feature_importance.sort_values('importance', ascending=False)
    
    # Sauvegarder
    feature_importance.to_csv(DATA_ANALYTICS / 'feature_importance.csv', index=False)
    
    # Plot
    plt.figure(figsize=(10, 6))
    sns.barplot(data=feature_importance, x='importance', y='feature', palette='viridis')
    plt.title(f'Importance des variables ({best_model_name})')
    plt.tight_layout()
    plt.savefig(VISUALS_DIR / '9_feature_importance.png', dpi=300)
    plt.close()
    
    print("✅ Graphique d'importance sauvegardé : 9_feature_importance.png")
    print("Top 3 variables prédictives :")
    for i, row in feature_importance.head(3).iterrows():
        print(f"   {i+1}. {row['feature']} ({row['importance']:.3f})")

# ============================================================================
# 4. ANALYSE DES PRÉDICTIONS
# ============================================================================
print("\n4. ANALYSE DES ERREURS DE PRÉDICTION...")

# Refaire prédictions avec le meilleur modèle
y_pred_best = best_model.predict(X_test_scaled)

# Scatter plot Prédictions vs Réel
plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_pred_best, alpha=0.1, color='blue', s=10)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel('Valeurs réelles')
plt.ylabel('Valeurs prédites')
plt.title(f'Prédictions vs Réalité ({best_model_name})')
plt.savefig(VISUALS_DIR / '10_predictions_scatter.png', dpi=300)
plt.close()

# Distribution des résidus
residuals = y_test - y_pred_best
plt.figure(figsize=(10, 6))
sns.histplot(residuals, kde=True, color='purple')
plt.title(f'Distribution des résidus ({best_model_name})')
plt.xlabel('Erreur (Réel - Prédit)')
plt.savefig(VISUALS_DIR / '11_residuals_distribution.png', dpi=300)
plt.close()

print("✅ Graphiques d'analyse d'erreur sauvegardés")

# ============================================================================
# 5. RECOMMANDATIONS
# ============================================================================
print("\n5. GÉNÉRATION DES RECOMMANDATIONS ML...")

with open(DATA_ANALYTICS / 'ml_recommendations.txt', 'w', encoding='utf-8') as f:
    f.write("="*80 + "\n")
    f.write("RECOMMANDATIONS BASÉES SUR LE MACHINE LEARNING\n")
    f.write("="*80 + "\n\n")
    
    f.write(f"Meilleur modèle : {best_model_name} (R2 = {results_df.iloc[0]['R2']:.3f})\n\n")
    
    f.write("FACTEURS CLÉS D'INFLUENCE :\n")
    if feature_importance is not None:
        for i, row in feature_importance.head(5).iterrows():
            f.write(f"• {row['feature']} : Impact majeur sur la confiance générale.\n")
    
    f.write("\nINTERVENTIONS SUGGÉRÉES :\n")
    f.write("1. Prioriser les réformes dans les secteurs identifiés ci-dessus.\n")
    f.write("2. Utiliser ce modèle pour simuler l'impact de politiques publiques.\n")
    f.write("   (Ex: Si on augmente la confiance en justice de 1 point, de combien monte la confiance générale ?)\n")

print(f"✅ Rapport généré : ml_recommendations.txt")

print("\n" + "="*80)
print("TERMINE")
print("="*80)
