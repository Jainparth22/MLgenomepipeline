"""
Pathogenicity classifier for the synthetic variant dataset.

With TensorFlow installed this trains a two-branch network (dense layers plus a
Conv1D/LSTM branch); without it, a scikit-learn gradient boosting model.
Both branches of the network read the same six numbers. No DNA sequence is used.
"""

from typing import Dict, NamedTuple, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, log_loss,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

try:
    import tensorflow as tf
    from tensorflow.keras.callbacks import EarlyStopping
    from tensorflow.keras.layers import Conv1D, Dense, Dropout, Input, LSTM, concatenate
    from tensorflow.keras.models import Model
    from tensorflow.keras.optimizers import Adam
    HAS_TENSORFLOW = True
except ImportError:
    HAS_TENSORFLOW = False
    from sklearn.ensemble import GradientBoostingClassifier


class Split(NamedTuple):
    """Scaled features and labels for the three disjoint cohorts."""
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray


def score(y_true: np.ndarray, prob: np.ndarray) -> Dict[str, float]:
    """Metrics that stay informative when one class is rare."""
    pred = (prob >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "roc_auc": float(roc_auc_score(y_true, prob)),
        "average_precision": float(average_precision_score(y_true, prob)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "log_loss": float(log_loss(y_true, prob, labels=[0, 1])),
    }


def baselines(split: Split) -> Dict[str, Dict[str, float]]:
    """What the main model has to beat."""
    majority = np.full(len(split.y_test), split.y_train.mean())
    logistic = LogisticRegression(max_iter=1000).fit(split.X_train, split.y_train)
    return {
        "Always benign": score(split.y_test, majority),
        "Logistic regression": score(split.y_test, logistic.predict_proba(split.X_test)[:, 1]),
    }


class PathogenicityPredictor:
    """Classifies synthetic variants as pathogenic (1) or benign (0)."""

    FEATURES = ['AF', 'DP', 'QUAL', 'CADD_PHRED', 'SIFT_score', 'PolyPhen_score']

    def __init__(self, seed: int = 42):
        self.seed = seed
        self.model = None
        self.scaler = StandardScaler()
        self.history: Optional[Dict[str, list]] = None  # only ever real training records
        self.use_tf = HAS_TENSORFLOW
        self.name = "MLP + Conv1D/LSTM (TensorFlow)" if self.use_tf else "Gradient boosting (scikit-learn)"

    def prepare_data(self, data: pd.DataFrame, test_size: float = 0.2, val_size: float = 0.2) -> Split:
        """
        Splits into train, validation and test, then scales with statistics
        taken from the training rows only. `val_size` is a share of what is left
        after the test rows are set aside.
        """
        X = data[self.FEATURES].values
        y = data['is_pathogenic'].values

        X_rest, X_test, y_rest, y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.seed, stratify=y
        )
        X_train, X_val, y_train, y_val = train_test_split(
            X_rest, y_rest, test_size=val_size, random_state=self.seed, stratify=y_rest
        )
        self.scaler.fit(X_train)

        print("\n[+] Data preparation:")
        print(f"    - Variants: {len(data)} ({y.sum()} pathogenic, {len(y) - y.sum()} benign)")
        print(f"    - Train / validation / test: {len(y_train)} / {len(y_val)} / {len(y_test)}")

        return Split(self.scaler.transform(X_train), y_train,
                     self.scaler.transform(X_val), y_val,
                     self.scaler.transform(X_test), y_test)

    def build_model(self, input_shape: int):
        if not self.use_tf:
            print("\n[*] TensorFlow not installed: using scikit-learn gradient boosting.")
            self.model = GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=self.seed)
            return

        tf.keras.utils.set_random_seed(self.seed)

        input_mlp = Input(shape=(input_shape,), name="input_mlp")
        x_mlp = Dense(64, activation='relu', name="dense_mlp1")(input_mlp)
        x_mlp = Dropout(0.3, name="dropout_mlp")(x_mlp)
        x_mlp = Dense(32, activation='relu', name="dense_mlp2")(x_mlp)

        # Treats the six features as a short sequence. Their order has no biological meaning.
        input_cnn = Input(shape=(input_shape, 1), name="input_cnn")
        x_cnn = Conv1D(filters=32, kernel_size=3, activation='relu', name="conv1d_1")(input_cnn)
        x_cnn = Conv1D(filters=64, kernel_size=3, activation='relu', name="conv1d_2")(x_cnn)
        x_cnn = LSTM(32, name="lstm_layer")(x_cnn)

        combined = concatenate([x_mlp, x_cnn], name="fusion_layer")
        output = Dense(1, activation='sigmoid', name="pathogenicity_output")(combined)

        self.model = Model(inputs=[input_mlp, input_cnn], outputs=output)
        self.model.compile(optimizer=Adam(learning_rate=0.001), loss='binary_crossentropy',
                           metrics=['accuracy'])
        self.model.summary()

    def train_model(self, split: Split, epochs: int = 50, batch_size: int = 32):
        """Trains. Early stopping watches the validation rows, never the test rows."""
        if not self.use_tf:
            print("[*] Fitting gradient boosting...")
            self.model.fit(split.X_train, split.y_train)
            self.history = None  # there are no epochs, so there is no curve to draw
            return

        print(f"[*] Training for up to {epochs} epochs...")
        early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
        fitted = self.model.fit(
            self._inputs(split.X_train), split.y_train,
            validation_data=(self._inputs(split.X_val), split.y_val),
            epochs=epochs, batch_size=batch_size, callbacks=[early_stop], verbose=2,
        )
        self.history = fitted.history

    @staticmethod
    def _inputs(X_scaled: np.ndarray):
        return [X_scaled, X_scaled.reshape(X_scaled.shape[0], X_scaled.shape[1], 1)]

    def predict_scaled(self, X_scaled: np.ndarray) -> np.ndarray:
        """P(pathogenic) for rows that are already scaled (the output of prepare_data)."""
        if self.use_tf:
            return self.model.predict(self._inputs(X_scaled), verbose=0).ravel()
        return self.model.predict_proba(X_scaled)[:, 1]

    def predict(self, data: pd.DataFrame) -> np.ndarray:
        """P(pathogenic) for unscaled feature rows."""
        return self.predict_scaled(self.scaler.transform(data[self.FEATURES].values))

    def evaluate(self, split: Split) -> Dict[str, float]:
        """Metrics on the held-out test rows."""
        return score(split.y_test, self.predict_scaled(split.X_test))
