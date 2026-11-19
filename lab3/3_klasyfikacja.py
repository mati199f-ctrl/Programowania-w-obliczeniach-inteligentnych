import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report


def klasyfikuj_tekstury(plik_csv: str) -> None:
    df = pd.read_csv(plik_csv)

    X = df.drop(columns=["kategoria"])
    y = df["kategoria"]

    # Podział na zbiór treningowy (70%) i testowy (30%) z zachowaniem proporcji klas
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    # Model 1: Support Vector Machine (SVM z jądrem RBF) + standaryzacja
    model_svm = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, random_state=42))
    model_svm.fit(X_train, y_train)
    y_pred_svm = model_svm.predict(X_test)
    acc_svm = accuracy_score(y_test, y_pred_svm)

    print(f"Dokładność klasyfikatora SVM: {acc_svm * 100:.2f}%")
    print("\nSzczegółowy raport klasyfikacji (SVM):")
    print(classification_report(y_test, y_pred_svm))

    # Model 2: K-Nearest Neighbors (k-NN) jako punkt odniesienia
    model_knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
    model_knn.fit(X_train, y_train)
    y_pred_knn = model_knn.predict(X_test)
    acc_knn = accuracy_score(y_test, y_pred_knn)

    print(f"Dokładność klasyfikatora k-NN (k=5): {acc_knn * 100:.2f}%")


if __name__ == "__main__":
    klasyfikuj_tekstury("cechy_tekstur.csv")