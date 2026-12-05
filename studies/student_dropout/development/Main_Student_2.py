############ Chargement des packages ############
import numpy as np
import pandas as pd
from sklearn import preprocessing
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import make_pipeline

from sklearn.neighbors import KNeighborsClassifier

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, mean_squared_error
from sklearn.metrics import r2_score

import tensorflow 
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

from sklearn.ensemble import RandomForestRegressor
from sklearn.naive_bayes import GaussianNB

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis

from lifelines import KaplanMeierFitter
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from deap import base, creator, tools, algorithms
import random

############ Chargement des données ############

chemin = "/Users/charles/Desktop/Nanterre/2024-2025/s2/Analyse_Bayesienne/projet/Projet_Drop_Student/Data/"
fichier_complet = "data.csv"
etudiants_complet = pd.read_csv(chemin + fichier_complet, sep=';')

# Nettoyage des noms de colonnes
etudiants_complet.columns = etudiants_complet.columns.str.strip().str.replace('"', '').str.replace('\t', '').str.strip()

########## Nettoyage des données ##########

# Remplacer les , par des points pour les valeurs mal encodées
for column in etudiants_complet.columns:
    if etudiants_complet[column].astype(str).str.contains(',').any():
        etudiants_complet[column] = etudiants_complet[column].str.replace(',', '.').astype(float)

########## Partitionnement train / test ##########
etudiants_entrainement, etudiants_test = train_test_split(
    etudiants_complet,
    test_size=0.3,
    stratify=etudiants_complet['Target'],
    random_state=42
)


######## Il est nécessaire de trinariser la colonne cible : ########
'''
0 → Enrolled  
1 → Dropout  
2 → Graduate
'''

########## Matrice de corrélation ##########
# Encodage temporaire pour visualisation
mapping_target = {'Enrolled': 0, 'Dropout': 1, 'Graduate': 2}
etudiants_corr = etudiants_entrainement.copy()
etudiants_corr['Target'] = etudiants_corr['Target'].map(mapping_target)

# Garder uniquement les colonnes numériques
etudiants_corr_numeric = etudiants_corr.select_dtypes(include=['number'])
matrice_corr = etudiants_corr_numeric.corr()

# Corrélation avec la variable cible
variable_cible = 'Target'
correlations = matrice_corr[variable_cible].drop(variable_cible).abs()
correlations_triees = correlations.sort_values(ascending=False)
print(correlations_triees)

# Heatmap
plt.figure(figsize=(34,9))
sns.heatmap(matrice_corr.abs(), annot=True, cmap='coolwarm', fmt='.2f')
plt.title("matrice de corrélation")
plt.show()

########## Enregistrement des fichiers ##########
etudiants_entrainement.to_csv(chemin + "fichier_entrainement.csv", index=False, sep=';')
etudiants_test.to_csv(chemin + "fichier_test.csv", index=False, sep=';')

########## Trinarisation manuelle de la Target ##########
etudiants_entrainement['Target'] = etudiants_entrainement['Target'].map(mapping_target)
etudiants_test['Target'] = etudiants_test['Target'].map(mapping_target)

cible_train = 'Target'
cible_test = 'Target'

X_train = etudiants_entrainement.drop(columns=[cible_train])
y_train = etudiants_entrainement[cible_train]
X_test = etudiants_test.drop(columns=[cible_test])
y_test = etudiants_test[cible_test]

########## Algorithme génétique ##########
NUM_FEATURES = X_train.shape[1]

def evaluate_Logistic_Regression(individual):
    selected_features = [index for index, bit in enumerate(individual) if bit == 1]
    if len(selected_features) == 0:
        return (0,)

    X_train_selected = X_train.iloc[:, selected_features]
    X_test_selected = X_test.iloc[:, selected_features]

    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, multi_class='multinomial'))
    pipe.fit(X_train_selected, y_train)
    y_pred = pipe.predict(X_test_selected)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy de régression logistique: {accuracy:.4f}")
    return (accuracy,)

creator.create("FitnessMax", base.Fitness, weights=(1.0,))
creator.create("Individual", list, fitness=creator.FitnessMax)

toolbox = base.Toolbox()
toolbox.register("attr_bool", random.randint, 0, 1)
toolbox.register("individual", tools.initRepeat, creator.Individual, toolbox.attr_bool, n=NUM_FEATURES)
toolbox.register("population", tools.initRepeat, list, toolbox.individual)

toolbox.register("mate", tools.cxTwoPoint)
toolbox.register("mutate", tools.mutFlipBit, indpb=0.1)
toolbox.register("select", tools.selTournament, tournsize=3)
toolbox.register("evaluate", evaluate_Logistic_Regression)

population = toolbox.population(n=20)
NGEN = 10
CXPB = 0.5
MUTPB = 0.2

for gen in range(NGEN):
    offspring = algorithms.varAnd(population, toolbox, cxpb=CXPB, mutpb=MUTPB)
    fits = map(toolbox.evaluate, offspring)
    for ind, fit in zip(offspring, fits):
        ind.fitness.values = fit
    population = toolbox.select(offspring, k=len(population))

best_individual = tools.selBest(population, k=1)[0]
selected_features = [index for index, bit in enumerate(best_individual) if bit == 1]
print("Variables sélectionnées :", X_train.columns[selected_features])

X_train = X_train.iloc[:, selected_features]
X_test = X_test.iloc[:, selected_features]

########## Régression logistique ##########
pipe = make_pipeline(StandardScaler(), LogisticRegression(multi_class='multinomial'))
pipe.fit(X_train, y_train)
print("Accuracy de régression logistique finale :", pipe.score(X_test, y_test))



########## Matrice de confusion  ##########

from sklearn.metrics import confusion_matrix, classification_report

# Prédictions
y_pred = pipe.predict(X_test)

# Matrice de confusion
cm = confusion_matrix(y_test, y_pred)
print("\nMatrice de confusion :")
print(cm)

# Rapport détaillé
print("\nRapport de classification :")
print(classification_report(y_test, y_pred, target_names=['Enrolled', 'Dropout', 'Graduate']))


sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Enrolled', 'Dropout', 'Graduate'],
            yticklabels=['Enrolled', 'Dropout', 'Graduate'])
plt.xlabel('Prédictions')
plt.ylabel('Vraies classes')
plt.title('Matrice de confusion')
plt.show()

