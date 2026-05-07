import random
import pandas as pd
from collections import Counter
from c45 import c45


class RandomForest:
    def __init__(self, m, k, N, splitting_metric='gain_ratio', threshold=0.0):
        self.m = m                          # number of attributes per tree
        self.k = k                          # data points per tree: >1 = absolute, 0<k<=1 = fraction
        self.N = N                          # number of trees
        self.splitting_metric = splitting_metric
        self.threshold = threshold
        self.trees = []
        self.feature_subsets = []
        self.col_types = {}
        self.feature_cols = []

    def fit(self, X, Y, col_types=None):
        self.col_types = col_types or {}
        self.feature_cols = list(X.columns)
        n_samples = len(X)
        n_features = len(self.feature_cols)

        k_samples = max(1, int(self.k * n_samples) if self.k <= 1.0 else int(self.k))
        m_attrs = min(self.m, n_features)

        self.trees = []
        self.feature_subsets = []

        for _ in range(self.N):
            indices = random.choices(range(n_samples), k=k_samples)
            X_boot = X.iloc[indices].reset_index(drop=True)
            Y_boot = Y.iloc[indices].reset_index(drop=True)

            attrs = random.sample(self.feature_cols, m_attrs)
            X_sub = X_boot[attrs]
            sub_col_types = {a: self.col_types[a] for a in attrs if a in self.col_types}

            tree = c45(metric=self.splitting_metric, threshold=self.threshold)
            tree.fit(X_sub, Y_boot, col_types=sub_col_types)

            self.trees.append(tree)
            self.feature_subsets.append(attrs)

        return self

    def predict(self, X):
        all_preds = []
        for tree, attrs in zip(self.trees, self.feature_subsets):
            available = [a for a in attrs if a in X.columns]
            preds = tree.predict(X[available])
            all_preds.append(preds)

        results = []
        for i in range(len(X)):
            votes = [all_preds[t][i] for t in range(self.N)]
            counts = Counter(votes)
            max_count = max(counts.values())
            candidates = sorted(k for k, v in counts.items() if v == max_count)
            results.append(candidates[0])

        return results
