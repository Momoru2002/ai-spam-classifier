from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
import pandas as pd

data = {
    "text": ["Win money now", "Hello friend", "Claim prize", "Meeting tomorrow"],
    "label": [1, 0, 1, 0]
}

df = pd.DataFrame(data)

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df["text"])

model = MultinomialNB()
model.fit(X, df["label"])

msg = input("Enter message: ")
pred = model.predict(vectorizer.transform([msg]))

print("Spam" if pred[0] else "Not Spam")
