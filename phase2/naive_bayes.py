# phase2/naive_bayes.py

'''
A naive bayes classifier.

The class C, at risk, is the root and every attribute X_i is a child of C.
The att's are independent of each other given the class.

P(C | x_1..x_n) = alpha * P(C) * prod_i P(x_i | C)
Max-likelihood parameters observed.
Every count starts at 1, instead of 0, to avoid zero probs for vals not seen in training.
'''
import numpy as np

class NaiveBayes:

    def __init__(self, cards):
        '''
        cards: dict attribute --> num of vals
        '''
        self.cards = cards
        self.attributes = None
        self.log_prior = None
        self.log_cond = None

    def fit(self, X, y):
        '''
        X: DataFrame of integer codes
        y: 0/1 array
        '''
        y = np.asarray(y)
        self.attributes = list(X.columns)
        class_counts = np.array([(y == c).sum() for c in (0, 1)], dtype = float) + 1.0
        self.log_prior = np.log(class_counts / class_counts.sum())
        self.log_cond = {}
        for a in self.attributes:
            k = self.cards[a]
            col = X[a].values
            counts = np.ones((2, k))
            for c in (0, 1):
                counts[c] += np.bincount(col[y == c], minlength = k)
            self.log_cond[a] = np.log(counts / counts.sum(axis = 1, keepdims = True))
        return self
    

    def log_joint(self, X):
        '''
        log P(C = c, x) for c = 0,1.
        '''
        out = np.tile(self.log_prior, (len(X), 1))
        for a in self.attributes:
            out += self.log_cond[a][:, X[a].values].T
        return out
    
    def predict_proba1(self, X):
        '''
        P(at_risk = 1 | x) with normalizing over the two classes.
        '''
        lj = self.log_joint(X)
        lj -= lj.max(axis = 1, keepdims = True)
        p = np.exp(lj)
        return p[:, 1] / p.sum(axis = 1)
    
    
    def predict(self, X):
        return (self.predict_proba1(X) >= 0.5).astype(int)

    def log_likelihood(self, X, y):
        '''
        Total log P(x, c) of the rows under the model.
        '''
        lj = self.log_joint(X)
        return float(lj[np.arange(len(X)), np.asarray(y)].sum())
