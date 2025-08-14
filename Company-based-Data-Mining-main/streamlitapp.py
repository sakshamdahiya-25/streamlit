# === STREAMLIT DATA MINING PROTOTYPE WITH SCRAPERAPI + SNSCRAPE ===
import streamlit as st
import pandas as pd
import requests
from bs4 import BeautifulSoup
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# --- Fetch Tweet via ScraperAPI ---
def fetch_tweet_data(tweet_id):
    payload = {
        'api_key': '88b7f2eb8a8a6dad2b0da2aa2885894d',  # Replace with your actual ScraperAPI key
        'url': f'https://twitter.com/anyuser/status/{tweet_id}',
        'render': 'false'
        
    }

    r = requests.get('https://api.scraperapi.com', params=payload)

    try:
        html = r.text

        # 🔍 Save raw HTML for debugging
        with open("debug_response.html", "w", encoding="utf-8") as f:
            f.write(html)

        soup = BeautifulSoup(html, 'html.parser')

        # Try meta-based extraction
        tweet_text = None
        meta_tag = soup.find("meta", attrs={"property": "og:description"})
        if meta_tag:
            tweet_text = meta_tag.get("content")

        # Fallback to div-based extraction if meta fails
        if not tweet_text:
            div = soup.find("div", attrs={"data-testid": "tweetText"})
            if div:
                tweet_text = div.get_text()

        if tweet_text:
            return pd.DataFrame([{"description": tweet_text}])
        else:
            return pd.DataFrame()
    except Exception as e:
        print("Error:", e)
        return pd.DataFrame()


# --- ML Model Training ---
def train_icp_classifier(data_df):
    data_df["label"] = [1 if i % 2 == 0 else 0 for i in range(len(data_df))]  # Simulated labels
    X_train, X_test, y_train, y_test = train_test_split(
        data_df["description"], data_df["label"], test_size=0.3, random_state=42)

    vectorizer = TfidfVectorizer()
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = LogisticRegression()
    model.fit(X_train_vec, y_train)
    y_pred = model.predict(X_test_vec)

    report = classification_report(y_test, y_pred, output_dict=True)
    return model, vectorizer, report

# --- Streamlit UI ---
st.title("🐦 Tweet Classifier Prototype (ScraperAPI + snscrape Fallback)")

tweet_id = st.text_input("Enter Tweet ID (pid):", "1631781099415257088")

if st.button("Fetch & Train"):
    tweet_data = fetch_tweet_data(tweet_id)

    

    if not tweet_data.empty:
        st.subheader("✅ Fetched Tweet Data")
        st.dataframe(tweet_data)

        if "description" in tweet_data.columns and len(tweet_data) >= 1:
            model, vec, report = train_icp_classifier(tweet_data)
            st.subheader("📊 ICP Classifier Performance")
            st.json(report)
        else:
            st.warning("No valid text data to train the model.")
    else:
        st.error("No data could be fetched from  ScraperAPI .")
