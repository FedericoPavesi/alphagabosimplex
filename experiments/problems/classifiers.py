"""
Mixture of simple classifiers (Sec. 5.3): wall-following robot navigation data (OpenML "wall-robot-navigation").

Eight classifiers are trained once per run on a stratified 60/20/20 split (seeded with the run seed). The objective
is the validation log-loss of the mixture sum_k w_k p_k(y | x) of their predicted probabilities, with w in Delta^7.
"""

from functools import lru_cache

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

import sklearn

from alphagabo import Simplex
from problems import Problem

# multi_class="multinomial" was the paper setting; since scikit-learn 1.5 it is the default for lbfgs (and the
# argument is deprecated).
_MULTINOMIAL = {"multi_class": "multinomial"} if tuple(map(int, sklearn.__version__.split(".")[:2])) < (1, 5) else {}

CLASSIFIER_NAMES = [
    "multinomial logistic regression", "linear SVM (calibrated)", "Gaussian naive Bayes", "k-NN (k=7)",
    "decision tree (depth 1)", "decision tree (depth 2)", "QDA (reg. 0.1)", "multinomial logistic regression (C=0.05)",
]


@lru_cache(maxsize=None)
def load_openml(name):
    import openml
    dataset = openml.datasets.get_dataset(name)
    X, y, _, _ = dataset.get_data(target=dataset.default_target_attribute)
    y = LabelEncoder().fit_transform(y)
    X = np.array(X, dtype=object)
    for j in range(X.shape[1]):  # encode categorical columns
        v = X[0, j]
        if isinstance(v, (str, bool)) or v is None:
            try:
                X[:, j] = LabelEncoder().fit_transform(X[:, j])
            except Exception:
                pass
    return X.astype(float), y


def make_classifiers(seed):
    return [
        make_pipeline(StandardScaler(), LogisticRegression(solver="lbfgs", max_iter=2000, **_MULTINOMIAL)),
        make_pipeline(StandardScaler(), CalibratedClassifierCV(LinearSVC(dual=False, max_iter=5000, random_state=seed),
                                                               method="sigmoid", cv=3)),
        GaussianNB(),
        make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7)),
        DecisionTreeClassifier(max_depth=1, random_state=seed),
        DecisionTreeClassifier(max_depth=2, random_state=seed),
        QuadraticDiscriminantAnalysis(reg_param=0.1),
        make_pipeline(StandardScaler(), LogisticRegression(solver="lbfgs", max_iter=2000, C=0.05,
                                                           **_MULTINOMIAL)),
    ]


class ClassifierMixtureProblem(Problem):
    maximize = False

    def __init__(self, dataset, seed, split_ratio=(0.6, 0.2, 0.2)):
        self.name = f"classifiers_{dataset}"
        X, y = load_openml(dataset)
        tr, val, te = split_ratio
        X_train, X_tmp, y_train, y_tmp = train_test_split(X, y, test_size=1 - tr, stratify=y, random_state=seed)
        X_val, X_test, y_val, y_test = train_test_split(X_tmp, y_tmp, test_size=1 - val / (val + te),
                                                        stratify=y_tmp, random_state=seed + 1)
        self.y_val, self.y_test = y_val, y_test

        models = make_classifiers(seed)
        for m in models:
            m.fit(X_train, y_train)
        self.classes = models[0].classes_
        self.val_probas = np.asarray([self._aligned_proba(m, X_val) for m in models])
        self.test_probas = np.asarray([self._aligned_proba(m, X_test) for m in models])
        self.domain = [Simplex(len(models))]

    def _aligned_proba(self, model, X):
        proba = model.predict_proba(X)
        if np.array_equal(model.classes_, self.classes):
            return proba
        aligned = np.zeros((proba.shape[0], len(self.classes)))
        for i, c in enumerate(model.classes_):
            aligned[:, np.where(self.classes == c)[0][0]] = proba[:, i]
        return aligned

    @staticmethod
    def _normalize(w):
        w = np.maximum(np.asarray(w, dtype=float).ravel(), 0.0)
        return np.ones_like(w) / len(w) if w.sum() == 0 else w / w.sum()

    def __call__(self, z):
        w = self._normalize(z)
        return float(log_loss(self.y_val, np.tensordot(w, self.val_probas, axes=(0, 0)), labels=self.classes))

    def test_accuracy(self, z):
        w = self._normalize(z)
        return float(accuracy_score(self.y_test, np.argmax(np.tensordot(w, self.test_probas, axes=(0, 0)), axis=1)))

    def extra(self, result):
        single = [{"classifier": name,
                   "val_log_loss": float(log_loss(self.y_val, p, labels=self.classes)),
                   "test_accuracy": float(accuracy_score(self.y_test, np.argmax(q, axis=1)))}
                  for name, p, q in zip(CLASSIFIER_NAMES, self.val_probas, self.test_probas)]
        return {"test_accuracy_best": self.test_accuracy(result["best_z"]), "single_classifiers": single,
                "best_single_val_log_loss": min(s["val_log_loss"] for s in single)}
