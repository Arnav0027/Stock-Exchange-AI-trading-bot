import numpy as np
import joblib
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score
from dataset import generate, FEATURES


def to_arrays(data):
    X = np.array([[r[name] for name in FEATURES] for r in data])
    y = np.array([r["label"] for r in data])
    return X, y


def report(name, model, X_train, y_train, X_test, y_test):
    train_acc = accuracy_score(y_train, model.predict(X_train))
    test_acc = accuracy_score(y_test, model.predict(X_test))
    print(f"{name}: train accuracy {train_acc:.3f}, test accuracy {test_acc:.3f}")


if __name__ == "__main__":
    train_data = generate(30000, seed=1)
    test_data = generate(30000, seed=2)
    X_train, y_train = to_arrays(train_data)
    X_test, y_test = to_arrays(test_data)

    majority = max(y_test.mean(), 1 - y_test.mean())
    print(f"always guess the majority class on test: {majority:.3f}")

    logreg = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    logreg.fit(X_train, y_train)
    report("logistic regression", logreg, X_train, y_train, X_test, y_test)

    coefs = logreg[-1].coef_[0]
    for name, c in sorted(zip(FEATURES, coefs), key=lambda p: -abs(p[1])):
        print(f"  {name}: {c:+.3f}")

    mlp = make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=300, early_stopping=True, random_state=0),
    )
    mlp.fit(X_train, y_train)
    report("small neural network", mlp, X_train, y_train, X_test, y_test)

    joblib.dump(logreg, "logreg.joblib")
    joblib.dump(mlp, "mlp.joblib")
    print("saved logreg.joblib and mlp.joblib")
