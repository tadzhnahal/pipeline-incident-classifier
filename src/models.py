from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline


def build_baseline():
    vectorizer = CountVectorizer()
    classifier = MultinomialNB(alpha=1.0)

    return Pipeline([("vectorizer", vectorizer), ("classifier", classifier)])


def build_candidate():
    words = TfidfVectorizer(ngram_range=(1, 2))
    chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))

    features = FeatureUnion([("words", words), ("chars", chars)])
    classifier = LogisticRegression(alpha=0.2, max_iter=1000, random_state=42)

    return Pipeline([("features", features), ("classifier", classifier)])


def build_dummy():
    vectorizer = CountVectorizer()
    classifier = DummyClassifier(strategy="most_frequent")

    return Pipeline([("vectorizer", vectorizer), ("classifier", classifier)])
