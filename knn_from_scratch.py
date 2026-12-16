import numpy as np

class KNNFromScratch:
    """
    Simple binary-classification KNN implementation using NumPy only.
    No scikit-learn neighbor-search or classifier code is used.
    """

    def __init__(self, n_neighbors=5, p=2, weights="uniform"):
        if n_neighbors < 1:
            raise ValueError("n_neighbors must be >= 1")
        if p not in (1, 2):
            raise ValueError("p must be 1 (Manhattan) or 2 (Euclidean)")
        if weights not in ("uniform", "distance"):
            raise ValueError("weights must be 'uniform' or 'distance'")
        self.n_neighbors = n_neighbors
        self.p = p
        self.weights = weights
        self.X_train = None
        self.y_train = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        if X.ndim != 2:
            raise ValueError("X must be a 2D array")
        if y.ndim != 1 or not np.isin(y, [0, 1]).all():
            raise ValueError("y must be a vector of binary labels")
        if len(X) != len(y):
            raise ValueError("X and y must contain the same number of rows")
        if self.n_neighbors > len(X):
            raise ValueError("n_neighbors cannot exceed training row count")
        self.X_train = X
        self.y_train = y
        return self

    def _distances(self, x):
        differences = np.abs(self.X_train - x)
        if self.p == 1:
            return np.sum(differences, axis=1)
        return np.sqrt(np.sum(differences ** 2, axis=1))

    def predict_proba(self, X):
        if self.X_train is None:
            raise RuntimeError("Call fit before predict_proba")
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.X_train.shape[1]:
            raise ValueError("X must have the same feature count as training")
        probabilities = np.zeros((len(X), 2), dtype=float)

        for row_index, x in enumerate(X):
            distances = self._distances(x)
            neighbor_idx = np.argpartition(
                distances, self.n_neighbors - 1
            )[:self.n_neighbors]

            neighbor_labels = self.y_train[neighbor_idx]
            neighbor_distances = distances[neighbor_idx]

            if self.weights == "uniform":
                positive_probability = np.mean(neighbor_labels)
            else:
                zero = neighbor_distances == 0
                weights = zero.astype(float) if zero.any() else 1.0 / neighbor_distances
                positive_probability = np.sum(
                    weights * neighbor_labels
                ) / np.sum(weights)

            probabilities[row_index, 1] = positive_probability
            probabilities[row_index, 0] = 1.0 - positive_probability

        return probabilities

    def predict(self, X, threshold=0.5):
        # Match the library convention for an exact vote tie at 0.5.
        scores = self.predict_proba(X)[:, 1]
        return (scores > threshold if threshold == 0.5 else scores >= threshold).astype(int)
