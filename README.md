# Techniques d'apprentissage - Projet final de cours

## Université de Sherbrooke

### Description
Ce projet s'inscrit dans le cadre du cours **Techniques d'apprentissage** à l'Université de Sherbrooke. L'objectif principal est d'explorer des approches scientifiques en utilisant le **Kaggle Leaf Dataset**. Ce dataset contient des images de feuilles de différentes espèces, et notre projet portera sur l'analyse et la classification des données pour mieux comprendre et appliquer les techniques d'apprentissage automatique.

---

## Membres du groupe
- **`Nom`: Kemmegne Tchassem Johan&nbsp; &nbsp; &nbsp; &nbsp; `CIP`: kemj1301**
- **`Nom`: Halah Magri&nbsp;&nbsp; &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; &nbsp; &nbsp; `CIP`: magh2282**
- **`Nom`: Kouadio Enock Kouame&nbsp;&nbsp; &nbsp; &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; &nbsp; `CIP`: kouk1708**
- **`Nom`: Mamadou Senghor&nbsp;&nbsp;&nbsp;&nbsp; &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; &nbsp; &nbsp; `CIP`: senm1912**


---

## Objectifs du projet
1. Comprendre et préparer les données du Kaggle Leaf Dataset.
2. Appliquer des techniques de prétraitement d'images et d'extraction de caractéristiques.
3. Expérimenter avec des algorithmes d'apprentissage automatique et d'apprentissage profond.
4. Évaluer les performances des modèles à l'aide de métriques standard (précision, rappel, F1-score, etc.).
5. Comparer et interpréter les résultats obtenus pour identifier la meilleure approche.

---

## Plan de travail
1. **Analyse exploratoire des données (EDA)** :
   - Chargement et visualisation des données.
   - Analyse statistique des caractéristiques.

2. **Prétraitement des données** :
   - Nettoyage des données.
   - Extraction ou transformation des caractéristiques.

3. **Modélisation** :
   - Entraînement de modèles (KNN, SVM, CNN, etc.).
   - Validation croisée et optimisation des hyperparamètres.

4. **Évaluation** :
   - Rapport des métriques de performance.
   - Discussion des résultats.

5. **Documentation et présentation** :
   - Préparation des livrables finaux.

---

## Technologies et outils
- **Langage** : Python
- **Bibliothèques** :
  - `numpy`, `pandas`, `matplotlib`, `seaborn` : Préparation et visualisation des données.
  - `scikit-learn` : Modélisation et entraînement des modèles.
- **Plateforme** : *`Kaggle`* pour les données.

---

## Dataset
- **Nom** : [Kaggle Leaf Dataset](https://www.kaggle.com/competitions/leaf-classification)
- **Description** : Ce dataset contient des caractéristiques mesurées à partir de feuilles, telles que la forme, la texture et les informations géométriques.

---

## Instructions pour exécuter le projet
1. Clonez ce dépôt :
 - Utilisant HTTPS:
   ```bash
   git clone https://depot.dinf.usherbrooke.ca/dinf/cours/a24/ift603-ift712/kemj1301/projet-final.git
   cd project-final
 - Utilisant SSH (**Meilleur option** mais rassurez vous d'avoir ssh configuré):
   ```bash
     git clone git@depot.dinf.usherbrooke.ca:dinf/cours/a24/ift603-ift712/kemj1301/projet-final.git
     cd project-final
2. Créez un environnement virtuel `venv` à partir du dossier 
   ```bash
   python -m venv env 

3. Activez l'environnement virtuel :
 - Sous Windows
   ```bash
   .\env\Scripts\activate
 - Sous macOs/Linux
   ```bash
   source env/bin/activate

4. Installez les dépendances :
   ```bash
   pip install -r requirements.txt

5. Lancez le notebook pour executer les analyses (**`leaf-classficiation.ipynb`**)
   ```bash
   jupyter notebook

6. Une fois terminé, désactivez l'environnement virtuel :
   ```bash
    deactivacte

### **Remarques importantes :**
- `venv` est plus léger que Conda et est inclus par défaut avec Python.
- Cette configuration suppose que `Python` et `pip` sont déjà installés sur votre système. Si ce n'est pas le cas, installez-les avant de continuer.
