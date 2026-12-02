import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix)

# ── 1. Load Dataset ───────────────────────────────────────────────
df = pd.read_csv('fertilizer_dataset.csv')
print("✅ Dataset loaded!")
print(f"   Shape: {df.shape}\n")

# ── 2. Encode Categorical Columns ─────────────────────────────────
le_soil = LabelEncoder()
le_crop = LabelEncoder()
le_fert = LabelEncoder()

df['Soil_Encoded'] = le_soil.fit_transform(df['Soil_Type'])
df['Crop_Encoded'] = le_crop.fit_transform(df['Crop_Type'])
df['Fertilizer_Encoded'] = le_fert.fit_transform(df['Fertilizer'])

print("✅ Encoding done!")
print(f"   Soil classes : {list(le_soil.classes_)}")
print(f"   Crop classes : {list(le_crop.classes_)}")
print(f"   Fertilizers  : {list(le_fert.classes_)}\n")

# ── 3. Features & Target ──────────────────────────────────────────
feature_cols = ['Soil_Encoded', 'Crop_Encoded', 'Temperature',
                'Humidity', 'Moisture', 'Nitrogen',
                'Phosphorus', 'Potassium', 'pH', 'Rainfall']

X = df[feature_cols]
y = df['Fertilizer_Encoded']

# ── 4. Train / Test Split ─────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

print(f"✅ Data split — Train: {X_train.shape[0]} rows | Test: {X_test.shape[0]} rows\n")

# ── 5. Train Random Forest ────────────────────────────────────────
print("⏳ Training Random Forest model ...")
model = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)
print("✅ Model trained!\n")

# ── 6. Evaluate ───────────────────────────────────────────────────
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"🎯 Accuracy: {acc * 100:.2f}%\n")
print("📊 Classification Report:")
print(classification_report(y_test, y_pred,
                             target_names=le_fert.classes_))

# ── 7. Confusion Matrix Plot ──────────────────────────────────────
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(10, 7))
sns.heatmap(cm, annot=True, fmt='d', cmap='Greens',
            xticklabels=le_fert.classes_,
            yticklabels=le_fert.classes_)
plt.title('Confusion Matrix — Fertilizer Prediction')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150)
plt.close()
print("✅ Confusion matrix saved as confusion_matrix.png\n")

# ── 8. Feature Importance Plot ────────────────────────────────────
importances = model.feature_importances_
feat_df = pd.DataFrame({
    'Feature'   : feature_cols,
    'Importance': importances
}).sort_values('Importance', ascending=False)

plt.figure(figsize=(10, 6))
sns.barplot(data=feat_df, x='Importance', y='Feature',
            palette='viridis')
plt.title('Feature Importance — Random Forest')
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=150)
plt.close()
print("✅ Feature importance chart saved as feature_importance.png\n")

# ── 9. Save Model & Encoders ──────────────────────────────────────
joblib.dump(model,   'fertilizer_model.pkl')
joblib.dump(le_soil, 'le_soil.pkl')
joblib.dump(le_crop, 'le_crop.pkl')
joblib.dump(le_fert, 'le_fert.pkl')

print("✅ Model and encoders saved!")
print("\n🎉 Training complete! Files created:")
print("   - fertilizer_model.pkl")
print("   - le_soil.pkl / le_crop.pkl / le_fert.pkl")
print("   - confusion_matrix.png")
print("   - feature_importance.png")