from utils.model import BaseModel
from sklearn.dummy import DummyClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix


class DummyModel(BaseModel):
    model = DummyClassifier()

    def __init__(self, model, X_train, X_test, y_train, y_test):
        super().__init__(model, X_train, X_test, y_train, y_test)
        self.best_strategy = None
        self.results = None
        self.best_saved_params = {"strategy": "uniform"}
        self.best_saved_model = None
        self.model_name = "DummyModel"

    def __str__(self):
        return 'Dummy Model'

    def grid_search(self, plot=False):
        strategies = ['most_frequent', 'stratified', 'uniform', 'constant']
        results = {}
        for strategy in strategies:
            # Handle constant strategy separately (it requires a constant value)
            print(f"Trying strategy {strategy}")
            if strategy == 'constant':
                dummy_clf = DummyClassifier(strategy=strategy, constant=0, random_state=self.seed)
            else:
                dummy_clf = DummyClassifier(strategy=strategy, random_state=self.seed)

            # Fit and predict
            dummy_clf.fit(self.X_train, self.y_train)
            y_pred = dummy_clf.predict(self.X_test)

            # Evaluate
            accuracy = accuracy_score(self.y_test, y_pred)
            results[strategy] = {
                'accuracy': accuracy,
                'classification_report': classification_report(self.y_test, y_pred, output_dict=True),
                'confusion_matrix': confusion_matrix(self.y_test, y_pred).tolist()  # Convert to list for readability
            }

            self.results = results
            self.best_strategy = max(results, key=lambda x: results[x]['accuracy'])

            self.model = DummyClassifier(strategy=self.best_strategy, random_state=self.seed)

    def plot(self, mean_test=None):
        print(
            "Nothing to visualize in Dummy model, since there was no actual k-fold cross validation implemented for the dummy model")
        return None
