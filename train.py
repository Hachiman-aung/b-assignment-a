import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.metrics import classification_report


df['Category'] = df['Category'].map({'ham': 0, 'spam': 1})


X_train, X_test, y_train, y_test = train_test_split(
    df['Message'], df['Category'],
    test_size=0.2, random_state=42, stratify=df['Category']
)


tfidf = TfidfVectorizer(stop_words='english')
X_train_vectorized = tfidf.fit_transform(X_train)
X_test_vectorized = tfidf.transform(X_test)


model.fit(X_train_vectorized, y_train)


y_pred = model.predict(X_test_vectorized)
print("--- Classification Report ---")
print(classification_report(y_test, y_pred))

# 7. MANDATORY: Check if fitted before saving
if hasattr(tfidf, 'vocabulary_'):
    print("Vectorizer is fitted. Saving...")
    joblib.dump(model, 'spam_model.pkl', compress=3)
    joblib.dump(tfidf, 'tfidf_vectorizer.pkl', compress=3)
    print("Files saved successfully!")
else:
    print("ERROR: Vectorizer is NOT fitted. Check your code flow.")
