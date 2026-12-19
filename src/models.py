from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


def build_baseline():
    vectorizer = CountVectorizer()
    classifier = MultinomialNB(alpha=1.0)

    return Pipeline([("vectorizer", vectorizer), ("classifier", classifier)])
