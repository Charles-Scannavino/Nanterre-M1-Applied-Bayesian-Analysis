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
from tensorflow.keras.utils import to_categorical

from sklearn.ensemble import RandomForestRegressor
from sklearn.naive_bayes import GaussianNB

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis

from lifelines import KaplanMeierFitter
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from deap import base, creator, tools, algorithms
import random

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict, Counter
import math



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
#etudiants_corr_numeric = etudiants_corr.select_dtypes(include=['number'])
matrice_corr = etudiants_corr.corr()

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


# Suppression des colonnes à faible corrélation
colonnes_a_supprimer = [
    "Application order",
    "Curricular units 2nd sem (evaluations)",
    "Curricular units 1st sem (evaluations)",
    "Displaced",
    "Curricular units 2nd sem (without evaluations)",
    "Curricular units 1st sem (without evaluations)",
    "Mother's occupation",
    "Curricular units 2nd sem (credited)",
    "Curricular units 1st sem (credited)",
    "Father's occupation",
    "Previous qualification",
    "Unemployment rate",
    "Marital status",
    "Daytime/evening attendance",
    "GDP",
    "Educational special needs",
    "Inflation rate",
    "Father's qualification",
    "Course",
    "Nacionality",
    "International",
    "Mother's qualification"
]

etudiants_entrainement = etudiants_entrainement.drop(columns=colonnes_a_supprimer)
etudiants_test = etudiants_test.drop(columns=colonnes_a_supprimer)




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

############ K Nearest Neighbors ############
model_knn = KNeighborsClassifier(n_neighbors=5)
model_knn.fit(X_train, y_train)
y_pred_knn = model_knn.predict(X_test)
accuracy_knn = accuracy_score(y_test, y_pred_knn)
print(f'Accuracy de KNN : {accuracy_knn:.4f}')

############ Régression linéaire ############
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
print(f'Mean Squared Error de la Régression linéaire: {mse}')

############ Random Forest ############
model_random_forest = RandomForestRegressor(n_estimators=100, random_state=42)
model_random_forest.fit(X_train, y_train)
y_pred_random_forest = model_random_forest.predict(X_test)
mse_random_forest = mean_squared_error(y_test, y_pred_random_forest)
print(f'Mean Squared Error Random Forest: {mse_random_forest}')

############ Analyse bayésienne (NB) ############
model_NB = GaussianNB()
model_NB.fit(X_train, y_train)
y_pred_NB = model_NB.predict(X_test)
accuracy_score_NB = accuracy_score(y_test, y_pred_NB)
print(f'Accuracy NB: {accuracy_score_NB}')

############ Méthode LDA ############
model_lda = LinearDiscriminantAnalysis()
model_lda.fit(X_train, y_train)
y_pred_lda = model_lda.predict(X_test)
accuracy_lda = accuracy_score(y_test, y_pred_lda)
print(f'Accuracy LDA : {accuracy_lda:.4f}')

############ Méthode QDA ############
model_qda = QuadraticDiscriminantAnalysis()
model_qda.fit(X_train, y_train)
y_pred_qda = model_qda.predict(X_test)
accuracy_qda = accuracy_score(y_test, y_pred_qda)
print(f'Accuracy QDA : {accuracy_qda:.4f}')

############ Réseau de neurones ############
# One-hot encoding des classes
y_train_cat = to_categorical(y_train, num_classes=3)
y_test_cat = to_categorical(y_test, num_classes=3)

model_res_neurones = Sequential()
model_res_neurones.add(Dense(64, input_dim=X_train.shape[1], activation='relu'))
model_res_neurones.add(Dense(32, activation='relu'))
model_res_neurones.add(Dense(3, activation='softmax'))
model_res_neurones.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model_res_neurones.fit(X_train, y_train_cat, epochs=50, batch_size=32, validation_split=0.2)

y_pred_prob = model_res_neurones.predict(X_test)
y_pred_classes = np.argmax(y_pred_prob, axis=1)

accuracy_score_res_neurones = accuracy_score(y_test, y_pred_classes)
print(f'Accuracy Réseau de neurones: {accuracy_score_res_neurones:.4f}')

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

########## Comparaison des performances ##########
performances = {
    'KNN': accuracy_knn,
    'Naive Bayes': accuracy_score_NB,
    'LDA': accuracy_lda,
    'QDA': accuracy_qda,
    'Réseau de neurones': accuracy_score_res_neurones,
    'Régression logistique': pipe.score(X_test, y_test)
}

plt.figure(figsize=(10, 6))
plt.plot(list(performances.keys()), list(performances.values()), marker='o', linestyle='-', linewidth=2)
plt.title("Comparaison des performances des modèles")
plt.xlabel("Modèles")
plt.ylabel("Accuracy")
plt.ylim(0, 1.0)
plt.grid(True)
plt.tight_layout()
plt.show()



############ Analyse Bayesienne à la Markov ############

class MarkovBayesClassifier:
    def __init__(self):
        self.class_counts = Counter()
        self.transition_counts = defaultdict(lambda: defaultdict(Counter))
        self.start_counts = defaultdict(Counter)
        self.classes = set()

    def fit(self, sequences, y):
        for seq, label in zip(sequences, y):
            self.class_counts[label] += 1
            self.start_counts[label][seq[0]] += 1
            for i in range(1, len(seq)):
                prev = seq[i - 1]
                curr = seq[i]
                self.transition_counts[label][prev][curr] += 1
            self.classes.add(label)

    def predict(self, seq):
        log_probs = {}
        total_classes = sum(self.class_counts.values())
        for cls in self.classes:
            log_prob = math.log(self.class_counts[cls] / total_classes)
            if seq[0] in self.start_counts[cls]:
                log_prob += math.log(self.start_counts[cls][seq[0]] / sum(self.start_counts[cls].values()))
            else:
                log_prob += math.log(1e-6)
            for i in range(1, len(seq)):
                prev = seq[i - 1]
                curr = seq[i]
                if curr in self.transition_counts[cls][prev]:
                    log_prob += math.log(
                        self.transition_counts[cls][prev][curr] /
                        sum(self.transition_counts[cls][prev].values())
                    )
                else:
                    log_prob += math.log(1e-6)
            log_probs[cls] = log_prob
        return max(log_probs, key=log_probs.get)

def transformer_donnees_markov(df, target_column='Target'):
    df = df.copy()
    colonnes_numeriques = df.select_dtypes(include='number').columns.drop(target_column, errors='ignore')
    colonnes_categoriel = df.select_dtypes(include='object').columns

    df_seq = pd.DataFrame()
    for col in colonnes_numeriques:
        try:
            df_seq[col] = pd.qcut(df[col], q=3, labels=['Low', 'Med', 'High'])
        except ValueError:
            df_seq[col] = 'Unique'
    for col in colonnes_categoriel:
        df_seq[col] = df[col].astype(str)

    sequences = []
    for _, row in df_seq.iterrows():
        seq = [f"{col}_{val}" for col, val in row.items()]
        sequences.append(seq)

    y_seq = df[target_column].tolist()
    return sequences, y_seq

# Fonction d'affichage de DataFrame en image
def afficher_tableau_image(df, title):
    fig, ax = plt.subplots(figsize=(min(20, len(df.columns) * 2), min(0.5 * len(df), 50)))
    ax.axis('off')
    ax.set_title(title, fontsize=14, fontweight='bold', pad=10)
    table = ax.table(cellText=df.values,
                     colLabels=df.columns,
                     cellLoc='center',
                     loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.2)
    plt.show()

# Affichage propre des vecteurs/matrices
def afficher_tables_markov(model):
    for cls in model.classes:
        total_starts = sum(model.start_counts[cls].values())
        df_initial = pd.DataFrame([
            {'État initial': state, 'Probabilité': count / total_starts}
            for state, count in model.start_counts[cls].items()
        ]).sort_values(by='Probabilité', ascending=False).reset_index(drop=True)

        afficher_tableau_image(df_initial, f"Vecteur initial - Classe {cls}")

        transitions = []
        for prev_state, next_states in model.transition_counts[cls].items():
            total_transitions = sum(next_states.values())
            for next_state, count in next_states.items():
                transitions.append({
                    'État précédent': prev_state,
                    'État suivant': next_state,
                    'Probabilité': count / total_transitions
                })
        df_transition = pd.DataFrame(transitions).sort_values(by=['État précédent', 'Probabilité'], ascending=[True, False]).reset_index(drop=True)
        afficher_tableau_image(df_transition, f"Matrice de transition - Classe {cls}")

# Exemple d'utilisation (tu dois avoir etudiants_complet déjà chargé)
X_seq, y_seq = transformer_donnees_markov(etudiants_complet, target_column='Target')

model_markov = MarkovBayesClassifier()
model_markov.fit(X_seq, y_seq)

exemple = X_seq[0]
prediction = model_markov.predict(exemple)
print("Exemple de séquence :", exemple)
print("Classe prédite :", prediction)
print("Classe réelle :", y_seq[0])


y_pred_markov = [model_markov.predict(seq) for seq in X_seq]
accuracy_markov = accuracy_score(y_seq, y_pred_markov)
print(f"Accuracy Markov Bayes : {accuracy_markov:.4f}")

# Génération des tableaux visuels
afficher_tables_markov(model_markov)

