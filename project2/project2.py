import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from imblearn.over_sampling import SMOTE

df=pd.read_excel("dataset.xlsx")

# Demo target
df["HighValueOrder"]=(df["TotalPrice"]>df["TotalPrice"].median()).astype(int)

X=df.drop(columns=["HighValueOrder","OrderID","TrackingNumber","ShippingAddress","Date"],errors="ignore")
y=df["HighValueOrder"]

for c in X.select_dtypes(include="object").columns:
    X[c]=LabelEncoder().fit_transform(X[c].astype(str))

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
sm=SMOTE(random_state=42)
X_train,y_train=sm.fit_resample(X_train,y_train)

lr=LogisticRegression(max_iter=1000)
lr.fit(X_train,y_train)
rf=RandomForestClassifier(random_state=42)
rf.fit(X_train,y_train)

print("Logistic Regression")
print(classification_report(y_test,lr.predict(X_test)))
print("Random Forest")
print(classification_report(y_test,rf.predict(X_test)))

pred=df.copy()
pred["Prediction"]=rf.predict(X)
pred.to_csv("predictions.csv",index=False)
print("Done")
