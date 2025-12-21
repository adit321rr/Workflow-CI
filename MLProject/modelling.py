import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import mlflow
import mlflow.sklearn

mlflow.autolog()

def train_model():
    print("Memulai Training Model di CI Pipeline...")
    try:
        df = pd.read_csv('/Users/nasyrunadetiya/Documents/Magang/ASAH/Submmition/submission/Workflow-CI/MLProject/Churn_Modelling_preprocessing/train_processed.csv')
    except FileNotFoundError:
        print("Error: File 'train_processed.csv' tidak ditemukan.")
        return

    target_col = 'Exited' 
    X = df.drop(target_col, axis=1)
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    with mlflow.start_run():
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)

        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        print(f"Model Accuracy: {acc}")

if __name__ == "__main__":
    train_model()