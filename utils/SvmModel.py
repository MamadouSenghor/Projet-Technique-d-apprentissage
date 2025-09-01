import pandas as pd
import seaborn as sns 
import matplotlib.pyplot as plt 
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV
from sklearn.svm import SVC

from utils.model import BaseModel
from utils.util import load_model, return_json_content


class SvmModel(BaseModel):

    def __init__(self, X_train, X_test, y_train, y_test):
        
        super().__init__(None, X_train, X_test, y_train, y_test)
        self.model = SVC()
        self.gird_svm = None

        self.best_saved_params = return_json_content("../senm1912_best_params.json")
        self.best_saved_model = load_model("../Svm_best_model.pkl")


    def grid_search(self, plot=False):

        svm_grid = [
        {
            'kernel': ['linear'],          
            'C': [0.001, 0.01, 0.1, 10,20,30,100]
        },
        {
            'kernel': ['rbf'],             
            'C': [0.001, 0.01, 0.1, 10,20,30,100],
            'gamma': ['scale', 'auto']
        },
        {
            'kernel': ['poly'],            
            'C': [0.001, 0.01, 0.1, 10,20,30,100],
            'gamma': ['scale', 'auto'],
            'degree': [2, 3, 4]            
        },
        {
            'kernel': ['sigmoid'],         
            'C': [0.001, 0.01, 0.1, 10,20,30,100],
            'gamma': ['scale', 'auto']
        }
    ]
        grid_svm = GridSearchCV(self.model, svm_grid, cv=4, return_train_score=True)
        grid_svm.fit(self.X_train, self.y_train)
        print("Meilleurs paramètres pour SVM :", grid_svm.best_params_)
        print("Meilleurs score pour SVM :", grid_svm.best_score_)
        self.gird_svm = grid_svm

        # Save the best parameters as a JSON file
        self.best_params = grid_svm.best_params_

        # if plot:
        #     mean_test_scores = grid_svm.cv_results_['mean_test_score']
        #     self.plot(mean_test_scores)


        if plot:

            # Vusialisation des Résultats de GridSearch pour SVM
            svm_resultats = pd.DataFrame(grid_svm.cv_results_)
            
            # Vusialisation des courbes d'entrainnement 
            sns.lineplot(
                data=svm_resultats,
                x=svm_resultats['param_kernel'],
                y=svm_resultats["mean_train_score"],
            )

            sns.lineplot(
                data=svm_resultats,
                x=svm_resultats['param_kernel'],
                y=svm_resultats['mean_test_score'],   
            )

            # Ajout des détails
            plt.title('Train vs Validation Scores SVM')
            plt.xlabel('param_kernel')
            plt.ylabel('Accuracy')
            plt.legend(title="train_&_test", loc="best")
            plt.grid(True)
            plt.show()

            # Vusialisation de la Performance du SVM en validation croisée

            sns.lineplot(
                x=svm_resultats["param_C"],
                y=svm_resultats["mean_test_score"],
                hue=svm_resultats["param_kernel"]
            )
            plt.xlabel("param_C")
            plt.ylabel("Score moyen de validation")
            plt.title("Performance du SVM en validation croisée")
            plt.legend(title="Noyau")
            plt.grid(True)
            plt.show()
            


    def evaluation_svm(self):
        model_svm = self.gird_svm
        svm_model = model_svm.best_estimator_
        # Prédiction
        y_pred = svm_model.predict(self.X_test)
        # Évalution 
        presicion = precision_score(self.y_test, y_pred, average='macro')
        rappel = recall_score(self.y_test, y_pred, average='macro')
        f_score = f1_score(self.y_test, y_pred, average='macro')
        print(f'précision : {presicion}')
        print(f'Rappel : {rappel}')
        print(f'F1_score : {f_score}')

