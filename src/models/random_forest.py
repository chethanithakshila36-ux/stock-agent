"""Random Forest direction model using the agreed fit / predict_proba interface."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import log_loss

SEED = 42
DEPTHS = (2, 3, 5)


class RandomForestModel:
    """Tunes tree depth on the validation window only."""

    def fit(self, X_tr, y_tr, X_val, y_val):
        if len(np.unique(y_tr)) < 2:
            raise ValueError("Training window needs both UP and DOWN days.")
        best_loss = np.inf
        for depth in DEPTHS:
            model = RandomForestClassifier(
                n_estimators=300, max_depth=depth, min_samples_leaf=20,
                random_state=SEED)
            model.fit(X_tr, y_tr)
            loss = log_loss(y_val, model.predict_proba(X_val)[:, 1], labels=[0, 1])
            if loss < best_loss:
                best_loss, self.model, self.depth = loss, model, depth
        return self

    def predict_proba(self, X) -> np.ndarray:
        """Return P(up) for each row."""
        return self.model.predict_proba(X)[:, 1]
