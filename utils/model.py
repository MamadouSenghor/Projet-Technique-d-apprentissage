import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import pickle
import os
from datetime import datetime
import sklearn
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


class BaseModel:
    def __init__(self, model, X_train, X_test, y_train, y_test):
        self.model = model
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test
        self.model = None
        self.best_params = None
        self.best_saved_params = None
        self.best_saved_model = None
        self.seed = 42
        self.model_name = "BaseModel"

    def __call__(self):
        """
        Fits the data into to the model
        """
        return self.model.fit(self.X_train, self.y_train)

    def fit(self):
        return self.__call__()

    def predict(self):
        return self.model.predict(self.X_test)

    def __str__(self):
        """
        :return: model name, if random_forest, return "RandomForest" as name
        """

    def grid_search(self, plot=False):
        """
        Implementer cross validation pour chaque classe,
        si plot est true, passer le mean_test
        """
        pass

    def plot(self, mean_test):
        losses = 1 - np.array(mean_test)
        plt.figure(figsize=(10, 6))
        plt.plot(losses, marker='o', linestyle='-', label='Loss (1 - Accuracy)')
        plt.title('Loss Reduction During Hyperparameter Tuning')
        plt.xlabel('Hyperparameter Configuration Index')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid()
        plt.show()


    def save_model(self):
        """
        Saves self.model to the current directory as a .pkl file.
        The filename is generated using self.model_name and the current timestamp.
        """
        if self.model is None:
            raise ValueError("No model found to save.")

        # Get the current timestamp
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

        # Create the filename using model_name and timestamp
        file_name = f"{self.model_name}_{timestamp}.pkl"

        # Save the model to the current directory
        with open(file_name, 'wb') as f:
            pickle.dump(self.model, f)

        print(f"Model saved as {file_name} in {os.getcwd()}")
