import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import sklearn
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
class DataLoader():

    def __init__(self, path_str='./leaf-classification/datasets/train.csv'):
        self.path_str = path_str
        self.data_df = pd.read_csv(path_str)
        self.X = self.data_df.drop(columns=['id', 'species'])
        self.y = self.data_df['species']
        self.encoder = LabelEncoder()
        self.y_encoded = None
        self.scaler = StandardScaler()
        self.seed = 42
    def set_random_seed(self, seed):
        self.seed = seed

    def encode_y(self):
        y_encoded = self.encoder.fit_transform(self.y)
        return y_encoded

    def fit_transform(self):
        fit_transform_data = self.scaler.fit_transform(self.X)
        return fit_transform_data

    def transform(self,x):
        transformed_data = self.scaler.transform(x)
        return transformed_data

    def split_data(self, test_size=0.2):
        if self.y_encoded is None:
            self.y_encoded = self.encoder.fit_transform(self.y)
        return train_test_split(self.X, self.y_encoded, test_size=test_size, random_state=self.seed)

    def generate(self):
        X_train, X_test, y_train, y_test = self.split_data()
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        return X_train_scaled, X_test_scaled, y_train, y_test



