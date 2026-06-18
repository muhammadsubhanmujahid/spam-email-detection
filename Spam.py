from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# Simple dataset
emails = [
    "Win money now",
    "Congratulations you won a prize",
    "Click here to claim reward",
    "Meeting tomorrow at 10am",
    "Please send report",
    "Let's have lunch today"
]

labels = [
    "spam",
    "spam",
    "spam",
    "ham",
    "ham",
    "ham"
]

# Text to numbers
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(emails)

# Model train
model = MultinomialNB()
model.fit(X, labels)

# User input
msg = input("Enter email text: ")

# Prediction
msg_vec = vectorizer.transform([msg])
result = model.predict(msg_vec)

print("Result:", result[0])