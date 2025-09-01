# from utils import DummyModel, AdaboostModel
from utils.SvmModel import SvmModel
from utils.KnnModel import KnnModel 

from utils.DummyModel import DummyModel
from utils.AdaboostModel import AdaboostModel
from utils.dataloader import DataLoader

if __name__ == '__main__':
    dataloader = DataLoader()
    X_train, X_test, y_train, y_test = dataloader.generate()

    #ada_model = AdaboostModel(X_train, X_test, y_train, y_test)
    model_knn = KnnModel(X_train, X_test, y_train, y_test)

    #ada_model.grid_search(plot=True)
    model_knn.grid_search(plot=True)
    model_knn.evaluation_knn()
    # svm = SvmModel(X_train, X_test, y_train, y_test)
    # svm.grid_search(plot=True)
    # svm.evaluation_svm()