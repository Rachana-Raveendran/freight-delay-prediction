import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
import tensorflow as tf
from tensorflow import keras
import joblib
import json

from feature_engineering import build_features, DATA_PATH

OUTPUTS = Path(__file__).parent.parent / 'outputs'
OUTPUTS.mkdir(exist_ok=True)

def train_logistic_regression(X_train, y_train, X_test, y_test):
    print("\n── Logistic Regression ──")
    model = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_prob)
    print(classification_report(y_test, y_pred))
    print(f"ROC-AUC: {auc:.4f}")
    joblib.dump(model, OUTPUTS / 'logistic_model.pkl')
    return {'model': 'Logistic Regression', 'auc': round(auc, 4),
            'report': classification_report(y_test, y_pred, output_dict=True)}

def train_neural_network(X_train, y_train, X_test, y_test):
    print("\n── Neural Network (TensorFlow) ──")
    model = keras.Sequential([
        keras.layers.Input(shape=(X_train.shape[1],)),
        keras.layers.Dense(128, activation='relu'),
        keras.layers.BatchNormalization(),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(64, activation='relu'),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(32, activation='relu'),
        keras.layers.Dense(1, activation='sigmoid'),
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy',
                  metrics=['accuracy', tf.keras.metrics.AUC(name='auc')])

    neg, pos = np.bincount(y_train)
    class_weight = {0: 1.0, 1: neg / pos}

    history = model.fit(
        X_train, y_train,
        validation_split=0.15,
        epochs=20,
        batch_size=512,
        class_weight=class_weight,
        callbacks=[keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)],
        verbose=1,
    )

    y_prob = model.predict(X_test).flatten()
    y_pred = (y_prob > 0.5).astype(int)
    auc = roc_auc_score(y_test, y_prob)
    print(classification_report(y_test, y_pred))
    print(f"ROC-AUC: {auc:.4f}")
    model.save(OUTPUTS / 'nn_model.keras')
    return {'model': 'Neural Network', 'auc': round(auc, 4),
            'report': classification_report(y_test, y_pred, output_dict=True)}

if __name__ == '__main__':
    print("Loading data...")
    df = pd.read_csv(DATA_PATH)
    X, y, _ = build_features(df, fit=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X.values, y.values, test_size=0.2, random_state=42, stratify=y)

    print(f"Train: {len(X_train):,} | Test: {len(X_test):,}")
    print(f"Delay rate — Train: {y_train.mean():.1%} | Test: {y_test.mean():.1%}")

    lr_results = train_logistic_regression(X_train, y_train, X_test, y_test)
    nn_results = train_neural_network(X_train, y_train, X_test, y_test)

    results = [lr_results, nn_results]
    with open(OUTPUTS / 'results.json', 'w') as f:
        json.dump(results, f, indent=2, default=str)

    print(f"\n✓ Models saved to {OUTPUTS}")
    print(f"  Logistic Regression AUC: {lr_results['auc']}")
    print(f"  Neural Network AUC:      {nn_results['auc']}")
    improvement = (nn_results['auc'] - lr_results['auc']) / lr_results['auc'] * 100
    print(f"  Improvement: {improvement:.1f}%")
