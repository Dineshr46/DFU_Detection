import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report,accuracy_score

# Load dataset
data = pd.read_csv("dataset/clinical_data.csv")

X = data.drop("dfu",axis=1)
y = data["dfu"]

# Train test split
X_train,X_test,y_train,y_test = train_test_split(
    X,y,test_size=0.2,random_state=42,stratify=y
)

# Scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Model
model = RandomForestClassifier(
    n_estimators=300,
    max_depth=8,
    class_weight="balanced",
    random_state=42
)

# Train
model.fit(X_train,y_train)

# Evaluate
pred = model.predict(X_test)

print("Accuracy:",accuracy_score(y_test,pred))
print(classification_report(y_test,pred))

# Save model
joblib.dump(model,"models/clinical_model.pkl")
joblib.dump(scaler,"models/scaler.pkl")

print("Clinical Model Saved")