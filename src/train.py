import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import yaml
import joblib

with open("params.yaml", "r") as file:
    params = yaml.safe_load(file)

df = pd.read_csv("./data/IRIS.csv")

lbe = LabelEncoder()
df['NameEncoded'] = lbe.fit_transform(df['species'])

X = df[["sepal_length","sepal_width","petal_length","petal_width"]]
y = df['NameEncoded']

X_train, X_test, y_train, y_test = train_test_split(
    X, 
    y, 
    test_size=params['train']['test_size'], 
    random_state=params['train']['random_state'], 
    stratify=y
)

gnb = GaussianNB()
y_pred = gnb.fit(X_train, y_train).predict(X_test)

print(f"Accuracy: {accuracy_score(y_test, y_pred)}")

display_labels = lbe.classes_
disp = ConfusionMatrixDisplay.from_predictions(
    y_test, 
    y_pred, 
    display_labels=display_labels, 
    cmap=plt.cm.Blues 
)
disp.ax_.set_title("Confusion Matrix")
disp.ax_.set_xlabel("Predicted Label")
disp.ax_.set_ylabel("True Label")
plt.show()

joblib.dump(gnb, './models/iris.joblib')