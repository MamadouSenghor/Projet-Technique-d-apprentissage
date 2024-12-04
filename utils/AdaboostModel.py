# Note this adaboost model uses DecisionTreeClassifier as estimator
from utils.model import BaseModel
from utils.util import return_json_content, load_model
from sklearn.dummy import DummyClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV


class AdaboostModel(BaseModel):

    def __init__(self, X_train, X_test, y_train, y_test):

        super().__init__(None, X_train, X_test, y_train, y_test)
        self.model = AdaBoostClassifier(estimator=DecisionTreeClassifier(random_state=42), random_state=self.seed)
        self.best_params = None
        self.best_strategy = None
        self.results = None

        self.best_saved_params = return_json_content("../kemj1301_best_params.json")
        self.best_saved_model = load_model("../adaboost_best_model.pkl")

    def grid_search(self, plot=False):
        param_grid = {
            'n_estimators': [50, 100, 200, 300],  # Number of estimators
            'learning_rate': [0.001, 0.01, 0.1, 1.0],  # Learning rate
            'estimator__max_depth': [1, 2, 3, 4, 5]  # Depth of the decision tree (use double underscore)
        }

        print("Starting gridsearchcv")
        # Set up GridSearchCV
        search = GridSearchCV(
            estimator=self.model,  # AdaBoost model to tune
            param_grid=param_grid,  # Hyperparameter grid
            cv=4,  # 4-fold cross-validation
            scoring='accuracy',  # Evaluation metric
            verbose=2,  # Display progress
            n_jobs=-1  # Use all available processors
        )

        # Fit GridSearchCV on the training data
        search.fit(self.X_train, self.y_train)

        # Save the best parameters as a JSON file
        self.best_params = search.best_params_

        if plot:
            mean_test_scores = search.cv_results_['mean_test_score']
            self.plot(mean_test_scores)

