import csv
import io
import pickle
import re
import sqlite3
from typing import Iterable

from flask import Flask, render_template, request, session


app = Flask(__name__)
app.secret_key = "sentiment-analytics-capstone"

DB_PATH = "reviews.db"
MODEL_PATH = "sentiment_model.pkl"
VECTORIZER_PATH = "vectorizer.pkl"
SENTIMENT_ORDER = ["Positive", "Neutral", "Negative"]
RATING_ORDER = [1, 2, 3, 4, 5]
SENTIMENT_COLORS = {
    "Positive": "#22c55e",
    "Neutral": "#f59e0b",
    "Negative": "#ef4444",
}
RATING_COLORS = ["#f97316", "#fb923c", "#fbbf24", "#facc15", "#fde047"]
NEGATIVE_PHRASES = (
    "very bad",
    "bad quality",
    "worst",
    "broken",
    "not worth",
    "waste of money",
    "poor quality",
    "terrible",
    "awful",
    "not good",
    "doesn't work",
    "does not work",
)
POSITIVE_PHRASES = (
    "very useful",
    "highly recommend",
    "works great",
    "easy to use",
    "amazing",
    "excellent",
    "love it",
)
NEUTRAL_PHRASES = (
    "it was ok",
    "it was okay",
    "not too good not too bad",
    "average",
    "fine",
)
NEGATIVE_WORDS = {
    "bad",
    "broken",
    "worst",
    "poor",
    "waste",
    "awful",
    "terrible",
    "refund",
    "issue",
    "issues",
    "slow",
    "disappointed",
    "useless",
}
POSITIVE_WORDS = {
    "amazing",
    "great",
    "excellent",
    "good",
    "nice",
    "love",
    "useful",
    "perfect",
    "happy",
    "recommended",
}
NEUTRAL_WORDS = {
    "ok",
    "okay",
    "average",
    "fine",
}


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS reviews (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            review TEXT NOT NULL,
            sentiment TEXT NOT NULL,
            rating INTEGER,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
        """
    )

    columns = {
        row["name"] for row in cursor.execute("PRAGMA table_info(reviews)").fetchall()
    }
    if "rating" not in columns:
        cursor.execute("ALTER TABLE reviews ADD COLUMN rating INTEGER")
    if "created_at" not in columns:
        cursor.execute("ALTER TABLE reviews ADD COLUMN created_at TEXT")
        cursor.execute(
            "UPDATE reviews SET created_at = CURRENT_TIMESTAMP WHERE created_at IS NULL"
        )

    conn.commit()
    conn.close()


init_db()

with open(MODEL_PATH, "rb") as model_file:
    model = pickle.load(model_file)

with open(VECTORIZER_PATH, "rb") as vectorizer_file:
    vectorizer = pickle.load(vectorizer_file)


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-zA-Z ]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def normalize_rating(value):
    if value is None:
        return None

    if isinstance(value, str):
        value = value.strip()
        if not value:
            return None

    try:
        rating = int(round(float(value)))
    except (TypeError, ValueError):
        return None

    if rating not in RATING_ORDER:
        return None
    return rating


def convert_sentiment(rating):
    if rating <= 2:
        return "Negative"
    if rating == 3:
        return "Neutral"
    return "Positive"


def apply_sentiment_heuristic(review: str, predicted_sentiment: str) -> str:
    cleaned = clean_text(review)
    words = set(cleaned.split())

    negative_score = sum(2 for phrase in NEGATIVE_PHRASES if phrase in cleaned)
    positive_score = sum(2 for phrase in POSITIVE_PHRASES if phrase in cleaned)
    neutral_score = sum(2 for phrase in NEUTRAL_PHRASES if phrase in cleaned)
    negative_score += sum(1 for word in NEGATIVE_WORDS if word in words)
    positive_score += sum(1 for word in POSITIVE_WORDS if word in words)
    neutral_score += sum(1 for word in NEUTRAL_WORDS if word in words)

    if negative_score >= positive_score + 1 and negative_score >= 2:
        return "Negative"
    if positive_score >= negative_score + 1 and positive_score >= 2:
        return "Positive"
    if neutral_score >= 2 and abs(positive_score - negative_score) <= 1:
        return "Neutral"
    return predicted_sentiment


def analyze_reviews(review_items: Iterable):
    cleaned_reviews = []
    normalized_items = []

    for item in review_items:
        if isinstance(item, dict):
            review = str(item.get("review", "")).strip()
            rating = normalize_rating(item.get("rating"))
        else:
            review = str(item).strip()
            rating = None

        if not review:
            continue

        normalized_items.append({"review": review, "rating": rating})
        cleaned_reviews.append(clean_text(review))

    if not normalized_items:
        return []

    vectors = vectorizer.transform(cleaned_reviews)
    predictions = model.predict(vectors)
    results = []
    for item, sentiment in zip(normalized_items, predictions):
        rating = item["rating"]
        if rating is not None:
            sentiment = convert_sentiment(rating)
        else:
            sentiment = apply_sentiment_heuristic(item["review"], sentiment)

        results.append(
            {
                "review": item["review"],
                "rating": rating,
                "sentiment": sentiment,
            }
        )

    return results


def build_counts(results):
    counts = {label: 0 for label in SENTIMENT_ORDER}
    for item in results:
        sentiment = item["sentiment"]
        if sentiment in counts:
            counts[sentiment] += 1
    return counts


def build_rating_counts(results):
    counts = {rating: 0 for rating in RATING_ORDER}
    for item in results:
        rating = normalize_rating(item.get("rating"))
        if rating is not None:
            counts[rating] += 1
    return counts


def build_sentiment_rating_breakdown(results):
    labels = []
    counts = []
    colors = []

    for rating in reversed(RATING_ORDER):
        rating_results = [
            item
            for item in results
            if normalize_rating(item.get("rating")) == rating
        ]
        for sentiment in SENTIMENT_ORDER:
            total = sum(1 for item in rating_results if item["sentiment"] == sentiment)
            if total:
                labels.append(f"{rating} Star - {sentiment}")
                counts.append(total)
                colors.append(SENTIMENT_COLORS[sentiment])

    return labels, counts, colors


def derive_overall_feedback(counts, total, average_rating, rated_total):
    if total == 0:
        return "No reviews analyzed yet."

    positive = counts["Positive"]
    neutral = counts["Neutral"]
    negative = counts["Negative"]

    if rated_total and average_rating is not None:
        if average_rating >= 4 and positive >= negative:
            return "Customers are highly satisfied overall, with strong ratings and positive sentiment."
        if average_rating < 3 and negative >= positive:
            return "Customers are dissatisfied overall, with weak ratings and negative sentiment."
        if neutral >= max(positive, negative):
            return "Customer feedback is mostly balanced, with ratings clustering around the middle."
        return "Customer feedback is mixed, with sentiment and ratings spread across multiple levels."

    if positive >= max(neutral, negative) and positive / total >= 0.5:
        return "Overall customer feedback is positive."
    if negative >= max(positive, neutral) and negative / total >= 0.5:
        return "Overall customer feedback is negative."
    return "Overall customer feedback is mixed."


def build_summary(results, source, title):
    counts = build_counts(results)
    total = len(results)
    percentages = {
        label: round((counts[label] / total) * 100, 1) if total else 0
        for label in SENTIMENT_ORDER
    }
    rating_counts = build_rating_counts(results)
    rated_total = sum(rating_counts.values())
    average_rating = (
        round(
            sum(rating * count for rating, count in rating_counts.items()) / rated_total,
            2,
        )
        if rated_total
        else None
    )
    sr_labels, sr_counts, sr_colors = build_sentiment_rating_breakdown(results)

    return {
        "title": title,
        "source": source,
        "total": total,
        "counts": counts,
        "percentages": percentages,
        "labels": SENTIMENT_ORDER,
        "chart_counts": [counts[label] for label in SENTIMENT_ORDER],
        "chart_colors": [SENTIMENT_COLORS[label] for label in SENTIMENT_ORDER],
        "rating_labels": [f"{rating} Star" for rating in RATING_ORDER],
        "rating_chart_counts": [rating_counts[rating] for rating in RATING_ORDER],
        "rating_chart_colors": RATING_COLORS,
        "rated_total": rated_total,
        "average_rating": average_rating,
        "has_ratings": rated_total > 0,
        "sentiment_rating_labels": sr_labels,
        "sentiment_rating_counts": sr_counts,
        "sentiment_rating_colors": sr_colors,
        "overall_feedback": derive_overall_feedback(
            counts,
            total,
            average_rating,
            rated_total,
        ),
        "results": results,
    }


def save_reviews(results):
    if not results:
        return

    conn = get_connection()
    cursor = conn.cursor()
    cursor.executemany(
        """
        INSERT INTO reviews (review, sentiment, rating, created_at)
        VALUES (?, ?, ?, CURRENT_TIMESTAMP)
        """,
        [
            (item["review"], item["sentiment"], normalize_rating(item.get("rating")))
            for item in results
        ],
    )
    conn.commit()
    conn.close()


def set_dashboard_session(summary):
    session["dashboard_summary"] = {
        "title": summary["title"],
        "source": summary["source"],
        "total": summary["total"],
        "counts": summary["counts"],
        "percentages": summary["percentages"],
        "labels": summary["labels"],
        "chart_counts": summary["chart_counts"],
        "chart_colors": summary["chart_colors"],
        "rating_labels": summary["rating_labels"],
        "rating_chart_counts": summary["rating_chart_counts"],
        "rating_chart_colors": summary["rating_chart_colors"],
        "rated_total": summary["rated_total"],
        "average_rating": summary["average_rating"],
        "has_ratings": summary["has_ratings"],
        "sentiment_rating_labels": summary["sentiment_rating_labels"],
        "sentiment_rating_counts": summary["sentiment_rating_counts"],
        "sentiment_rating_colors": summary["sentiment_rating_colors"],
        "overall_feedback": summary["overall_feedback"],
    }


def fetch_global_summary():
    conn = get_connection()
    rows = conn.execute("SELECT review, sentiment, rating FROM reviews").fetchall()
    conn.close()

    results = [
        {
            "review": row["review"],
            "sentiment": row["sentiment"],
            "rating": normalize_rating(row["rating"]),
        }
        for row in rows
    ]
    return build_summary(
        results,
        source="database",
        title="Lifetime Review Analytics",
    )


def fetch_history():
    conn = get_connection()
    rows = conn.execute(
        """
        SELECT review, sentiment, rating, created_at
        FROM reviews
        ORDER BY datetime(created_at) DESC, id DESC
        """
    ).fetchall()
    conn.close()

    return [
        {
            "review": row["review"],
            "sentiment": row["sentiment"],
            "rating": normalize_rating(row["rating"]),
            "created_at": row["created_at"],
        }
        for row in rows
    ]


def find_matching_column(fieldnames, aliases):
    normalized = {name.lower().strip(): name for name in fieldnames}
    for alias in aliases:
        if alias in normalized:
            return normalized[alias]

    for name in fieldnames:
        lowered = name.lower().strip()
        for alias in aliases:
            if alias in lowered:
                return name
    return None


def parse_uploaded_reviews(uploaded_file):
    filename = (uploaded_file.filename or "").lower()
    if not filename:
        raise ValueError("Please choose a TXT or CSV file.")

    if filename.endswith(".txt"):
        content = uploaded_file.read().decode("utf-8", errors="ignore")
        reviews = [
            {"review": line.strip(), "rating": None}
            for line in content.splitlines()
            if line.strip()
        ]
        if not reviews:
            raise ValueError("The uploaded TXT file does not contain any reviews.")
        return reviews

    if filename.endswith(".csv"):
        content = uploaded_file.read().decode("utf-8-sig", errors="ignore")
        sample = io.StringIO(content)
        dict_reader = csv.DictReader(sample)

        if dict_reader.fieldnames:
            review_column = find_matching_column(
                dict_reader.fieldnames,
                [
                    "reviews.text",
                    "review_text",
                    "review",
                    "reviews",
                    "text",
                    "content",
                    "comment",
                ],
            )
            rating_column = find_matching_column(
                dict_reader.fieldnames,
                [
                    "reviews.rating",
                    "rating",
                    "review_rating",
                    "stars",
                    "score",
                ],
            )

            if review_column is None:
                review_column = dict_reader.fieldnames[0]

            reviews = []
            for row in dict_reader:
                review = row.get(review_column, "").strip()
                if not review:
                    continue
                reviews.append(
                    {
                        "review": review,
                        "rating": normalize_rating(row.get(rating_column))
                        if rating_column
                        else None,
                    }
                )
        else:
            sample.seek(0)
            reader = csv.reader(sample)
            reviews = [
                {"review": row[0].strip(), "rating": None}
                for row in reader
                if row and row[0].strip()
            ]

        if not reviews:
            raise ValueError("The uploaded CSV file does not contain readable reviews.")
        return reviews

    raise ValueError("Unsupported file type. Upload a TXT or CSV file.")


def render_home(**context):
    default_context = {
        "analysis": None,
        "error": None,
        "single_review": "",
        "batch_reviews": "",
    }
    default_context.update(context)
    return render_template("index.html", **default_context)


@app.route("/")
def home():
    return render_home()


@app.route("/analyze", methods=["POST"])
def analyze_single():
    review = request.form.get("review", "").strip()
    if not review:
        return render_home(error="Enter a review before analyzing.", single_review=review)

    results = analyze_reviews([{"review": review, "rating": None}])
    save_reviews(results)
    summary = build_summary(results, source="single", title="Single Review Analysis")
    set_dashboard_session(summary)
    return render_home(
        analysis=summary,
        single_review=review,
    )


@app.route("/analyze/batch", methods=["POST"])
def analyze_batch():
    batch_reviews = request.form.get("reviews", "")
    reviews = [
        {"review": line.strip(), "rating": None}
        for line in batch_reviews.splitlines()
        if line.strip()
    ]

    if not reviews:
        return render_home(
            error="Enter one or more reviews separated by new lines.",
            batch_reviews=batch_reviews,
        )

    results = analyze_reviews(reviews)
    save_reviews(results)
    summary = build_summary(
        results,
        source="batch",
        title="Batch Review Analysis",
    )
    set_dashboard_session(summary)
    return render_home(
        analysis=summary,
        batch_reviews=batch_reviews,
    )


@app.route("/analyze/upload", methods=["POST"])
def analyze_upload():
    uploaded_file = request.files.get("review_file")
    if uploaded_file is None or not uploaded_file.filename:
        return render_home(error="Choose a TXT or CSV file to upload.")

    try:
        reviews = parse_uploaded_reviews(uploaded_file)
    except ValueError as exc:
        return render_home(error=str(exc))

    results = analyze_reviews(reviews)
    summary = build_summary(
        results,
        source="upload",
        title=f"Uploaded File Analysis ({uploaded_file.filename})",
    )
    save_reviews(results)
    set_dashboard_session(summary)
    return render_home(analysis=summary)


@app.route("/dashboard")
def dashboard():
    summary = session.get("dashboard_summary") or fetch_global_summary()
    return render_template("dashboard.html", summary=summary)


@app.route("/history")
def history():
    return render_template("history.html", rows=fetch_history())


if __name__ == "__main__":
    app.run(debug=True)

