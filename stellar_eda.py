#Step: 1 Importing libraries, loading dataset and exploring the dataset
import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt 
import seaborn as sns

df = pd.read_csv("D:\\Stellar_Class\\data\\train.csv")
print(df.head())
print(df.shape)
print(df.info())
print(df.describe())

print(df.isnull().sum())
print(df['class'].value_counts())
print(df['spectral_type'].value_counts())
print(df['galaxy_population'].value_counts())

#Step: 2 Data Preprocessing

df['spectral_type'] = df['spectral_type'].map({'M': 0, 'A/F': 1, 'G/K': 2, 'O/B': 3})
df['galaxy_population'] = df['galaxy_population'].map({'Red_Sequence': 0, 'Blue_Cloud': 1})
df.drop(columns = ['id'], inplace = True)
print(df.columns)

#Step: 3 Feature Selection and Target Variable

Features = ['alpha', 'delta', 'u', 'g', 'r', 'i', 'z', 'redshift', 'spectral_type', 'galaxy_population']
X =df[Features]
y = df['class']


#Step: 4 Splitting the dataset into training and testing sets

#using label ecoder to decode the predicted labels
from sklearn.preprocessing import LabelEncoder 
le = LabelEncoder()
y = le.fit_transform(y)

from sklearn.model_selection import train_test_split 
X_train, X_test, y_train, y_test = train_test_split(X,y, test_size = 0.2, random_state = 42)
print(X_train.shape)
print(X_test.shape)

#Step: 5 Model Building and Evaluation - XGBoost Classifier
import xgboost as xgb 
from xgboost import XGBClassifier 
model = XGBClassifier(n_estimators = 200, learning_rate = 0.2, random_state = 42, max_depth = 6)

model.fit(X_train, y_train)
preds = model.predict(X_test)
print("Model trained!")
print("Predictions: ", preds)

from sklearn.metrics import balanced_accuracy_score
Balanced_accuracy = balanced_accuracy_score(y_test, preds)
print(f"Balanced Accuracy: {Balanced_accuracy:.2f}")

#confusion matrix
from sklearn.metrics import confusion_matrix
cm = confusion_matrix(y_test, preds)
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()


print("Feature Importances:")
for feature, importance in zip(Features, model.feature_importances_):
    print(f"{feature}: {importance:.4f}")


#   DATAA LEAKAGE ISSUE - 0.5 SPECTRAL TYPE


#Evaluate on the test.csv file 

test_df = pd.read_csv("D:\\Stellar_Class\\data\\test (1).csv")
test_df['spectral_type'] = test_df['spectral_type'].map({'M': 0, 'A/F': 1, 'G/K': 2, 'O/B': 3})
test_df['galaxy_population'] = test_df['galaxy_population'].map({'Red_Sequence': 0, 'Blue_Cloud': 1})

test_ids = test_df['id']
test_df.drop(columns = ['id'], inplace = True)


features = ['alpha', 'delta', 'u', 'g', 'r', 'i', 'z', 'redshift', 'spectral_type', 'galaxy_population']
X_test_final = test_df[features]

predictions_final = model.predict(X_test_final)
print("Final Predictions: ", predictions_final)

predictions_labels = le.inverse_transform(predictions_final)
print("Final Predictions (Labels): ", predictions_labels)

#submission file creation
submission = pd.DataFrame({
    'id': test_ids,
    'class': predictions_labels
})

submission.to_csv(r"D:\Stellar_Class\submission.csv", index=False)
print("Submission saved!")
 