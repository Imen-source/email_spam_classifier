import numpy as np

class LinearRegressionScratch:
    """
    Linear Regression implemented from scratch using Gradient Descent.

    Parameters
    ----------
    lr : float, default=0.01
        Learning rate for gradient descent.

    n_iters : int, default=1000
        Maximum number of iterations.

    early_stopping : bool, default=False
        Whether to stop training early when loss stops improving.

    patience : int, default=10
        Number of iterations to wait before early stopping is triggered.

    min_delta : float, default=1e-5
        Minimum change in loss to qualify as improvement.

    normalize : bool, default=False
        If True, features are normalized using mean/std.
    """

    def __init__(self, lr=0.01, n_iters=1000,
                 early_stopping=False, patience=10, min_delta=1e-5,
                 normalize=False):

        self.lr = lr
        self.n_iters = n_iters
        self.early_stopping = early_stopping
        self.patience = patience
        self.min_delta = min_delta
        self.normalize = normalize

        # Tracking variables
        self.loss_history = []
        self.best_loss = float("inf")
        self.no_improve_count = 0


    def _normalize(self, X):
        """Normalize features using training mean and std."""
        self.mean = X.mean(axis=0)
        self.std = X.std(axis=0) + 1e-8
        return (X - self.mean) / self.std


    def _add_bias(self, X):
        """Add column of ones for bias term."""
        return np.c_[np.ones((X.shape[0], 1)), X]


    def fit(self, X, y):
        """
        Fit the linear regression model to the training data.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
        y : array-like, shape (n_samples,)
        """

        X = np.array(X)
        y = np.array(y)

        # Normalize if needed
        if self.normalize:
            X = self._normalize(X)

        # Add bias
        X = self._add_bias(X)

        # Weight initialization (one weight per feature + bias)
        self.weights = np.zeros(X.shape[1])

        # Training loop
        for i in range(self.n_iters):

            # Predictions
            y_pred = X.dot(self.weights)

            # Compute error
            error = y_pred - y

            # Compute gradient
            gradient = (1 / len(y)) * X.T.dot(error)

            # Update weights
            self.weights -= self.lr * gradient

            # Compute loss (MSE)
            loss = (error ** 2).mean()
            self.loss_history.append(loss)

            # Early stopping
            if self.early_stopping:
                if abs(self.best_loss - loss) < self.min_delta:
                    self.no_improve_count += 1
                else:
                    self.no_improve_count = 0
                    self.best_loss = loss

                if self.no_improve_count >= self.patience:
                    print(f"Early stopping triggered at iteration {i}.")
                    break

        print(f"Training completed. Final loss: {self.loss_history[-1]:.5f}")


    def predict(self, X):
        """
        Predict target values for new input features.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
        """

        X = np.array(X)

        # Normalize if model was trained with normalization
        if self.normalize:
            X = (X - self.mean) / self.std

        X = self._add_bias(X)
        return X.dot(self.weights)


    def get_weights(self):
        """Return learned weights (including bias)."""
        return self.weights


    def score(self, X, y):
        """
        Compute R² score (coefficient of determination).

        A score of:
        - 1.0 means perfect prediction
        - 0 means model predicts as bad as mean
        - negative means worse than mean
        """

        y_pred = self.predict(X)
        u = ((y - y_pred) ** 2).sum()
        v = ((y - y.mean()) ** 2).sum()
        return 1 - (u / v)
