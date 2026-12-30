# Fake News Detection Using NLP and Machine Learning

A system that uses NLP and ML to classify news articles as Real or Fake, with a Streamlit web app for live predictions.

**Live demo:** _add your Streamlit link here after deploying_

## Screenshots

### Home
![Home page](screenshots/home.png)

### Real news prediction
![Real news result](screenshots/real-result.png)

### Fake news prediction
![Fake news result](screenshots/fake-result.png)

### Guard against non-news text
![Warning for non-news input](screenshots/guard-warning.png)

## How it works

1. **Data:** ISOT Fake and Real News Dataset from Kaggle (about 44,000 articles).
2. **Cleaning:** remove empty articles and duplicates, merge title and text, lowercase, and remove the Reuters tag.
3. **TF-IDF:** converts text into numerical features.
4. **Logistic Regression:** classifies the article as Real or Fake.
5. **Streamlit app:** the user pastes an article and gets a prediction with a confidence score.

## Data leakage fixes

The raw dataset has shortcuts that make a model look better than it is. These were fixed:

- **Reuters tag:** about 99.8% of Real articles contained "Reuters", against about 1.4% of Fake ones. It was removed.
- **Empty text:** 630 of the 631 empty articles were Fake, so they were removed.
- **Subject column:** Fake and Real use completely different subjects, so it was not given to the model.
- **Duplicates:** 209 duplicate rows were removed so test articles do not appear in training.

## Results

After cleaning, the dataset has 44,058 articles (22,848 Fake and 21,210 Real). It was split 80/20 into 35,246 training and 8,812 test articles.

- **Test accuracy:** 98.04%
- **Precision, recall and F1:** 0.98 for both classes

| | Predicted Fake | Predicted Real |
|---|---|---|
| **Actual Fake** | 4469 | 101 |
| **Actual Real** | 72 | 4170 |

## Limitations

- The model detects **writing style and word patterns**. It does **not fact-check**. A false story written in a news-wire style is predicted as Real.
- All Real articles in the dataset come from one news agency, so the model largely learns "agency style versus blog style".
- It is trained on English US political news and is unreliable on other languages, topics or very short text.

| Test text | Prediction | Confidence |
|---|---|---|
| News-wire style article | Real | 99.9% |
| Blog or clickbait style text | Fake | 100.0% |
| False story in news-wire style | Real | 100.0% |

## Project structure

    fake-news-detector/
    ├── .streamlit/config.toml
    ├── screenshots/
    ├── app.py
    ├── requirements.txt
    ├── model.pkl
    └── vectorizer.pkl

## Run locally

    pip install -r requirements.txt
    streamlit run app.py

## Tech stack

Python, pandas, scikit-learn, TF-IDF, Logistic Regression, Streamlit

## Author

Danish Ali
