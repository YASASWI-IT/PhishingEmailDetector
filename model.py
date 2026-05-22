# 📦 Libraries import చేయడం
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# 📁 Dataset load చేయడం
df = pd.read_csv("emails.csv")

# 🧠 Labels convert చేయడం (safe = 0, phishing = 1)
df['label'] = df['label'].map({
    'safe': 0,
    'phishing': 1
})

# 📊 Input (X) and Output (y)
X = df['text']
y = df['label']

# ✂️ Train & Test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 🔤 Text → Numbers (TF-IDF)
vectorizer = TfidfVectorizer(stop_words='english')

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# 🤖 Model create చేయడం
model = LogisticRegression()

# 🏋️ Model training
model.fit(X_train_tfidf, y_train)

# 🔮 Prediction
y_pred = model.predict(X_test_tfidf)

# 📊 Accuracy check
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

# 📉 Confusion Matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# 📋 Full report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# 🧪 Custom email test
print("\n--- Custom Email Test ---")

email = ["Your bank account is blocked. Click here to verify immediately http://fake.com"]

email_tfidf = vectorizer.transform(email)

result = model.predict(email_tfidf)

if result[0] == 1:
    print("❌ Phishing Email")
else:
    print("✅ Safe Email")