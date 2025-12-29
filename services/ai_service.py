from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
import pickle

def train_model(data):
    texts = [d["text"] for d in data]
    labels = [d["label"] for d in data]

    vectorizer = CountVectorizer()
    X = vectorizer.fit_transform(texts)

    model = MultinomialNB()
    model.fit(X, labels)

    with open("model/sentiment_model.pkl", "wb") as f:
        pickle.dump((model, vectorizer), f)

    return (model, vectorizer)

def predict_sentiment(model_data, text):
    model, vectorizer = model_data
    X_test = vectorizer.transform([text])
    return model.predict(X_test)[0]
