class Model():
    def __init__(self,model, train, test):
        self.model = model
        self.train = train
        self.test = test
        self.subtrain = None
        self.subtest = None
    def split_data(self):
        """
        Splits train data into subtrain and test sets
        :return:
        """
        # todo: diviser les donnees train en subtrain et subtest
        pass

    def __call__(self):
        """
        Fits the data into to the model
        """
        return self.model.fit(self.subtrain, self.subtest)

    # @abstractmethod
    def cross_validate(self):
        """
        Implementer cross validation pour chaque classe
        """
        pass

