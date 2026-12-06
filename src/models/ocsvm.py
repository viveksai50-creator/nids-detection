"""One-Class SVM on a seeded benign subsample (OCSVM_BENIGN_SUBSAMPLE). """
from __future__ import annotations

import numpy as np
from sklearn.svm import OneClassSVM

from src import config as C
from src.models.base import BaseDetector


class OCSVMDetector(BaseDetector):
    name = "ocsvm"
    benign_only = True

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        Xb = self.benign(X_train, y_train)
        n = min(C.OCSVM_BENIGN_SUBSAMPLE, len(Xb))
        rng = np.random.default_rng(self.seed)
        idx = rng.choice(len(Xb), size=n, replace=False)
        self.n_fit_rows = int(n)
        hp = self.hp
        self.model = OneClassSVM(kernel="rbf", nu=float(hp.get("nu", 0.01)), gamma=hp.get("gamma", "scale"), cache_size=2000)
        self.model.fit(Xb[idx])

    def score(self, X):
        return -self.model.decision_function(X)