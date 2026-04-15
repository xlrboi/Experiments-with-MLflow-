import mlflow
import mlflow.sklearn
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import dagshub

dagshub.init(repo_owner='xlrboi', repo_name='Experiments-with-MLflow-', mlflow=True)

mlflow.set_tracking_uri("https://dagshub.com/xlrboi/Experiments-with-MLflow-.mlflow")

# Load Wine dataset
wine = load_wine()
X = wine.data
y = wine.target

# Train test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.10, random_state=42)

# Define the params for RF model
max_depth = 20
n_estimators = 20

# Mention your experiment below
mlflow.autolog()
mlflow.set_experiment('exp1')

with mlflow.start_run():
    # Train the model
    rf = RandomForestClassifier(max_depth=max_depth, n_estimators=n_estimators, random_state=42)
    rf.fit(X_train, y_train)

    # Predict and evaluate
    y_pred = rf.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    # Log parameters and metrics to MLflow
    # mlflow.log_param("max_depth", max_depth)
    # mlflow.log_param("n_estimators", n_estimators)
    # mlflow.log_metric("accuracy", accuracy)
    
    # confusion matrix plot
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=wine.target_names, yticklabels=wine.target_names)
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')

    # save plot
    plt.savefig("confusion_matrix.png")
    
    # log artifact using mlflow 
    # mlflow.log_artifact("confusion_matrix.png")
    mlflow.log_artifact(__file__)    
    
    # tags
    mlflow.set_tags({"Author":"Anik Gupta", "Project":"Wine Classification"})
    
    #log the model
    # mlflow.sklearn.log_model(rf, "random_forest_model")
    print(accuracy)

    