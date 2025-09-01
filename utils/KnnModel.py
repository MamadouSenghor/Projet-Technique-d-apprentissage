# Note this adaboost model uses DecisionTreeClassifier as estimator
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt 
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from utils.model import BaseModel
from utils.util import return_json_content, load_model
from sklearn.metrics import  f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, ShuffleSplit


class KnnModel(BaseModel):

    def __init__(self, X_train, X_test, y_train, y_test):

        super().__init__(None, X_train, X_test, y_train, y_test)
        self.model = KNeighborsClassifier()
        self.best_params = None
        self.results = None
        self.gird_knn = None

        self.best_saved_params = return_json_content("../senm1912_best_params.json")
        self.best_saved_model = load_model("../knn_best_model.pkl")

    def grid_search(self, plot=False):

        # Optimisation des paramètres pour KNN
        knn_grid = {'n_neighbors': np.arange(2, 20), 
                    'weights': ['uniform', 'distance'],
                    'metric': ['euclidean','manhattan','minkowski']}
        cv = ShuffleSplit(10, test_size=0.1, random_state=5)
        grid_knn = GridSearchCV(self.model, knn_grid, cv=cv, scoring='accuracy', return_train_score=True)
        grid_knn.fit(self.X_train, self.y_train)
        print("Meilleurs paramètres pour KNN :", grid_knn.best_params_)
        print("Meilleurs score pour KNN :", grid_knn.best_score_)
        self.gird_knn = grid_knn

        # Save the best parameters as a JSON file
        self.best_params = grid_knn.best_params_

        if plot:
            
            resultats_knn = pd.DataFrame(grid_knn.cv_results_)

            # Vusialisation des courbes d'entrainnement 
            sns.lineplot(
                data=resultats_knn,
                x=resultats_knn['param_n_neighbors'],
                y=resultats_knn["mean_train_score"],
            
            )
            sns.lineplot(
                data=resultats_knn,
                x=resultats_knn['param_n_neighbors'],
                y=resultats_knn['mean_test_score'],
                
                
                
            )
            # Ajouter des détails
            plt.title('Train vs Validation Scores knn')
            plt.xlabel('Parmetre nombre de voisin')
            plt.ylabel('Accuracy')
            plt.legend(title="train_vs_test", loc="best")
            plt.grid(True)
            plt.show()
            # Performance des métrique pour knn
            sns.lineplot(
                x=resultats_knn["param_n_neighbors"],
                y=resultats_knn["mean_test_score"],
                hue=resultats_knn["param_metric"]
            )
            plt.xlabel("Parmetre nombre de voisin")
            plt.ylabel("Accuracy")
            plt.title("Performance des métrique pour knn")
            plt.legend(title="metric")
            plt.grid(True)
            plt.show()

    # Prédiction et Évaluation pour Knn
    def evaluation_knn(self):
        model_knn = self.gird_knn
        knn_model = model_knn.best_estimator_
                # Prédiction
        y_pred = knn_model.predict(self.X_test)
                # Évalution 
        presicion = precision_score(self.y_test, y_pred, average='macro')
        rappel = recall_score(self.y_test, y_pred, average='macro')
        f_score = f1_score(self.y_test, y_pred, average='macro')
        print(f'précision : {presicion}')
        print(f'Rappel : {rappel}')
        print(f'F1_score : {f_score}')







        