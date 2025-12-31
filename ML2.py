import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

df = pd.read_csv("gender_classification.csv")

X = df[['long_hair','forehead_width_cm','forehead_height_cm','nose_wide','nose_long','lips_thin','distance_nose_to_lip_long']]
y = df['gender']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
knn = KNeighborsClassifier(n_neighbors=7)
knn.fit(X_train, y_train)
y_pred = knn.predict(X_test)

accuracy = accuracy_score(y_test, y_pred, )
precision = precision_score(y_test, y_pred, pos_label='Male')
recall = recall_score(y_test, y_pred, pos_label='Male')
f1 = f1_score(y_test, y_pred, pos_label='Male')

print("Accuracy:", accuracy)
print("precision:", precision)
print("recall:", recall)
print("F1 Score:", f1)