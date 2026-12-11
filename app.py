from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load Models
model1 = pickle.load(open('models/model1.pkl', 'rb'))
model2 = pickle.load(open('models/model2.2.pkl', 'rb'))

# Load Vectorizers
vectorizer1 = pickle.load(open('models/vectorizer1.pkl', 'rb'))
vectorizer2 = pickle.load(open('models/vectorizer2.pkl', 'rb'))

# Prediction History
history = []

@app.route('/')
def home():
    return render_template('index.html', history=history)

@app.route('/predict', methods=['POST'])
def predict():

    news = request.form['news']

    # Input Validation
    if news.strip() == "":
        return render_template(
            'index.html',
            prediction="Please enter valid news.",
            history=history
        )

    if len(news.split()) < 5:
        return render_template(
            'index.html',
            prediction="News text is too short.",
            history=history
        )

    # NEWS CATEGORY DETECTION
    category = "General"

    if "election" in news.lower() or "government" in news.lower():
        category = "Politics"

    elif "cricket" in news.lower() or "football" in news.lower():
        category = "Sports"

    elif "technology" in news.lower() or "ai" in news.lower():
        category = "Technology"

    elif "movie" in news.lower() or "actor" in news.lower():
        category = "Entertainment"

    try:

        # MODEL 1
        transformed_news1 = vectorizer1.transform([news])

        pred1 = model1.predict(transformed_news1)[0]

        prob1 = model1.predict_proba(transformed_news1)

        confidence = round(np.max(prob1) * 100, 2)

        result = "Real News" if pred1 == 1 else "Fake News"

    except:

        try:

            # MODEL 2
            transformed_news2 = vectorizer2.transform([news])

            pred2 = model2.predict(transformed_news2)[0]

            prob2 = model2.predict_proba(transformed_news2)

            confidence = round(np.max(prob2) * 100, 2)

            result = "Real News" if pred2 == 1 else "Fake News"

        except:

            result = "Not Known"
            confidence = 0

    # SAVE HISTORY
    history.insert(0, {
        'news': news[:100],
        'result': result
    })

    return render_template(
        'index.html',
        prediction=result,
        confidence=confidence,
        category=category,
        history=history
    )

if __name__ == '__main__':
    app.run(debug=True)