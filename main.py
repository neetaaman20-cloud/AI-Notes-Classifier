from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

texts = [
    "I have an exam tomorrow",
    "Complete office report by Monday",
    "Buy groceries and vegetables",
    "New startup idea for an AI app",
    "Study machine learning concepts",
    "Team meeting at 10 AM",
    "Call mom in the evening",
    "Think about a new business model"
]

labels = [
    "Study",
    "Work",
    "Personal",
    "Idea",
    "Study",
    "Work",
    "Personal",
    "Idea"
]

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(texts)

model = MultinomialNB()
model.fit(X, labels)

print("AI Notes Classifier")
print("-------------------")

while True:
    note = input("\nEnter a note (or type 'exit'): ")
    if note.lower() == "exit":
        print("Goodbye!")
        break

    note_vector = vectorizer.transform([note])
    prediction = model.predict(note_vector)
    print(f"Category: {prediction[0]}")