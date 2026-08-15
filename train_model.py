import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

def main():
    data = np.load("data/features.npz")
    X, y = data["X"], data["y"]

    if len(X) >= 20:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        clf = LogisticRegression(class_weight="balanced")
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        print("=== TEST SET EVALUATION ===")
        print(classification_report(y_test, y_pred))
    else:
        clf = LogisticRegression(class_weight="balanced")
        clf.fit(X, y)
        y_pred = clf.predict(X)
        print("=== TRAINING EVALUATION ===")
        print(classification_report(y, y_pred))

    joblib.dump(clf, "ai_detector_clf.joblib")
    print("✅ Retrained classifier saved to 'ai_detector_clf.joblib'")

if __name__ == "__main__":
    main()
