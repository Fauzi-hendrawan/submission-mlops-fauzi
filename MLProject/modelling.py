import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import mlflow
import mlflow.sklearn

# KONFIGURASI MLFLOW
# mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("Heart_Failure_Prediction_Basic")

# 1. Load Data
train_path = 'heart_failure_preprocessing/train_data.csv'
test_path = 'heart_failure_preprocessing/test_data.csv'

print("Loading data...")
train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

X_train = train_df.drop('DEATH_EVENT', axis=1)
y_train = train_df['DEATH_EVENT']
X_test = test_df.drop('DEATH_EVENT', axis=1)
y_test = test_df['DEATH_EVENT']

# 2. Training dengan Autolog
mlflow.sklearn.autolog()

with mlflow.start_run(run_name="Basic_RF_Real_Test"):
    print("Training Model Basic...")
    # 1. Definisikan & Latih Model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # 2. Evaluasi menggunakan Data TEST
    y_pred = model.predict(X_test)
    test_accuracy = accuracy_score(y_test, y_pred)
    
    from sklearn.metrics import f1_score
    test_f1 = f1_score(y_test, y_pred, average='weighted') 
    
    mlflow.log_metric("accuracy_test", test_accuracy)
    # mlflow.log_metric("f1_score_test", test_f1) 
    
    print(f"Model Basic Selesai. Accuracy pada Test Set: {test_accuracy}")

print("Run Basic selesai. Data terkirim ke MLflow.")