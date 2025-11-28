import streamlit as st
import nltk
import numpy as np
import pandas as pd
import textstat
import feedparser
import random
import difflib
from urllib.parse import quote_plus

from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

nltk.download("punkt")
nltk.download("stopwords")
stop_words = set(stopwords.words("english"))

def extract_features(text):
    sentences = sent_tokenize(text)
    words = [w for w in word_tokenize(text) if w.isalpha()]
    
    if not words:
        return [0] * 6
    
    avg_sentence_length = len(words) / len(sentences) if sentences else 0
    avg_word_length = np.mean([len(w) for w in words])
    vocab_diversity = len(set(words)) / len(words)
    syllables_per_word = np.mean([textstat.syllable_count(w) for w in words])
    stopword_ratio = sum(1 for w in words if w.lower() in stop_words) / len(words)
    
    return [
        avg_sentence_length, avg_word_length,
        vocab_diversity, syllables_per_word,
        stopword_ratio, len(sentences)
    ]


def fetch_arxiv_abstracts(query, max_results=20):
    encoded_query = quote_plus(query)
    url = f"http://export.arxiv.org/api/query?search_query=all:{encoded_query}&start=0&max_results={max_results}"
    feed = feedparser.parse(url)

    abstracts = []
    for entry in feed.entries:
        abstracts.append({
            "title": entry.title,
            "summary": entry.summary,
            "pdf": entry.id.replace("abs", "pdf")
        })

    random.shuffle(abstracts)
    return abstracts


def fetch_arxiv_title_search(title_query, max_results=20, fuzzy=True):
    encoded_title = quote_plus(title_query)
    url = f"http://export.arxiv.org/api/query?search_query=ti:{encoded_title}&start=0&max_results={max_results}"
    feed = feedparser.parse(url)

    raw_results = []
    for entry in feed.entries:
        raw_results.append({
            "title": entry.title,
            "summary": entry.summary,
            "pdf": entry.id.replace("abs", "pdf")
        })

    if not fuzzy or not raw_results:
        random.shuffle(raw_results)
        return raw_results

    filtered = []
    for paper in raw_results:
        score = difflib.SequenceMatcher(None, paper["title"].lower(), title_query.lower()).ratio()
        if score > 0.4:
            filtered.append(paper)

    if not filtered:
        filtered = raw_results

    random.shuffle(filtered)
    return filtered

def build_dataset(abstracts, feature_cols):
    rows = []
    for paper in abstracts:
        text = paper["summary"]
        features = extract_features(text)
        smog = textstat.smog_index(text)
        flesch = textstat.flesch_reading_ease(text)
        fog = textstat.gunning_fog(text)
        ari = textstat.automated_readability_index(text)

        rows.append(features + [smog, flesch, fog, ari])
    
    df = pd.DataFrame(rows, columns=feature_cols + ["smog", "flesch", "fog", "ari"])
    return df

def train_model(df, feature_cols, target="smog"):
    X = df[feature_cols]
    y = df[target]
    
    if len(df) < 5:
        st.warning("⚠️ Need at least 5 papers to train the model!")
        return None
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    model = Ridge(alpha=1.0)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    
    st.write(f"### Ridge Regression Model Trained ({target})")
    st.write(f"**MSE:** {mse:.4f}") 
    st.write(f"**Coefficients:** {model.coef_}\n")
    
    return model

def app():
    st.title("📘 ArXiv Paper Readability Predictor")

    st.subheader("🔍 Search Options")

    title_query = st.text_input("Search by Paper Title:")
    query = st.text_input("Keyword / Topic Search:")

    abstracts = []

    if title_query:
        with st.spinner("Searching papers by title..."):
            abstracts = fetch_arxiv_title_search(title_query, max_results=15)

    elif query:
        with st.spinner("Fetching papers by keyword..."):
            abstracts = fetch_arxiv_abstracts(query, max_results=15)

    if abstracts:
        st.write(f"### Found {len(abstracts)} papers (randomized):")

        for i, paper in enumerate(abstracts[:10]):
            st.subheader(f"{i+1}. {paper['title']}")
            st.write(f"**Summary:** {paper['summary']}")
            st.markdown(f"[PDF Link]({paper['pdf']})")

        feature_cols = [
            "avg_sentence_len", "avg_word_len",
            "vocab_diversity", "syllables_per_word",
            "stopword_ratio", "num_sentences"
        ]
        
        df = build_dataset(abstracts, feature_cols)
        st.write("### Dataset Preview")
        st.write(df.head())

        model = train_model(df, feature_cols, target="smog")

        if model:

            st.subheader("⚙️ Choose Readability Metric")
            metric_choice = st.selectbox(
                "Select metric:",
                ["Predicted SMOG", "SMOG", "Flesch", "Gunning Fog", "ARI"]
            )

            st.write("## 📊 Paper Readability Predictions")

            for i, paper in enumerate(abstracts[:10]):
                features = extract_features(paper["summary"])
                pred_score = model.predict([features])[0]
                
                st.subheader(f"{i+1}. {paper['title']}")

                true_smog = textstat.smog_index(paper["summary"])
                flesch = textstat.flesch_reading_ease(paper["summary"])
                fog = textstat.gunning_fog(paper["summary"])
                ari = textstat.automated_readability_index(paper["summary"])

                st.write(f"**True SMOG:** {true_smog:.2f}")
                st.write(f"**Predicted SMOG:** {pred_score:.2f}")
                st.write(f"**Flesch:** {flesch:.2f}")
                st.write(f"**Gunning Fog:** {fog:.2f}")
                st.write(f"**ARI:** {ari:.2f}")
                st.markdown(f"[PDF Link]({paper['pdf']})")

                if metric_choice == "Predicted SMOG":
                    metric_value = pred_score
                elif metric_choice == "SMOG":
                    metric_value = true_smog
                elif metric_choice == "Flesch":
                    metric_value = flesch
                elif metric_choice == "Gunning Fog":
                    metric_value = fog
                elif metric_choice == "ARI":
                    metric_value = ari

                if metric_choice == "Flesch":
                    if metric_value >= 60:
                        st.success(f"Readability Level: Easy ({metric_value:.2f})")
                    elif metric_value >= 30:
                        st.info(f"Readability Level: Moderate ({metric_value:.2f})")
                    elif metric_value >= 0:
                        st.warning(f"Readability Level: Hard ({metric_value:.2f})")
                    else:
                        st.error(f"Readability Level: Very Hard ({metric_value:.2f})")
                else:
                    if metric_value <= 5:
                        st.success(f"Readability Level: Easy ({metric_value:.2f})")
                    elif metric_value <= 10:
                        st.info(f"Readability Level: Moderate ({metric_value:.2f})")
                    elif metric_value > 15:
                        st.error(f"Readability Level: Very Hard ({metric_value:.2f})")
                    else:
                        st.warning(f"Readability Level: Hard ({metric_value:.2f})")


if __name__ == "__main__":
    app()
