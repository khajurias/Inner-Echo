"""InnerEcho API for emotion analysis and personal reflection tools."""

import csv
import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlsplit

import joblib
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field


BASE_DIR = Path(__file__).resolve().parent
DATABASE_PATH = Path(os.getenv("MOODMIRROR_DB", str(BASE_DIR / "emotion_history.db")))
MODEL_PATH = Path(
    os.getenv("MOODMIRROR_MODEL_PATH", str(BASE_DIR / "moodmirror_model_v6.joblib"))
)
DATA_DIR = Path(os.getenv("MOODMIRROR_DATA_DIR", str(BASE_DIR)))
GOEMOTIONS_BASE_URL = os.getenv(
    "GOEMOTIONS_BASE_URL",
    "https://raw.githubusercontent.com/google-research/google-research/master/goemotions/data",
).rstrip("/")
TOKEN_LIFETIME_SECONDS = 12 * 60 * 60
GUEST_ACCOUNT_LIFETIME_SECONDS = 30 * 24 * 60 * 60
GUEST_UPGRADE_GRACE_SECONDS = TOKEN_LIFETIME_SECONDS
AUTH_FAILURE_LIMIT = 5
AUTH_FAILURE_WINDOW_SECONDS = 15 * 60
AUTH_LOCKOUT_SECONDS = 15 * 60
UNCERTAIN_THRESHOLD = float(os.getenv("UNCERTAIN_THRESHOLD", "0.35"))
if not 0 <= UNCERTAIN_THRESHOLD <= 1:
    raise ValueError("UNCERTAIN_THRESHOLD must be between 0 and 1.")
EMOTIONS = ["joy", "sadness", "anger", "fear", "love", "surprise", "neutral", "uncertain"]
GAME_EXAMPLES = {
    "joy": ["I got the job I hoped for, and I cannot stop smiling.", "Spending the afternoon with my friends made me so happy."],
    "sadness": ["I miss my old home and wish I could go back.", "It hurts that my best friend is moving far away."],
    "anger": ["I am furious that they blamed me for something I did not do.", "It is unfair that nobody listened to my side."],
    "fear": ["I heard a strange noise downstairs and am afraid to check.", "I am worried about the storm tonight."],
    "love": ["I feel lucky to have such a caring family.", "I remember how much you mean to me."],
    "surprise": ["I never expected everyone to show up for my birthday.", "The class gasped when the hidden door opened."],
    "neutral": ["I put the keys on the table before leaving.", "The meeting starts at ten o'clock tomorrow."],
    "uncertain": ["I am not sure what to make of this yet.", "Maybe I am feeling something, but I cannot name it."],
}
EMOJI_GOALS = ["joy", "sadness", "anger", "fear", "love", "surprise", "neutral", "uncertain"]

app = FastAPI(title="InnerEcho API", version="1.0.0")
cors_origins = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "").split(",")
    if origin.strip()
]
if cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

GOEMOTIONS_LABELS = [
    "admiration", "amusement", "anger", "annoyance", "approval", "caring",
    "confusion", "curiosity", "desire", "disappointment", "disapproval",
    "disgust", "embarrassment", "excitement", "fear", "gratitude", "grief",
    "joy", "love", "nervousness", "optimism", "pride", "realization", "relief",
    "remorse", "sadness", "surprise", "neutral",
]
GOEMOTIONS_TO_EMOTION = {
    "admiration": "joy", "amusement": "joy", "approval": "joy",
    "excitement": "joy", "gratitude": "joy", "optimism": "joy",
    "pride": "joy", "relief": "joy", "joy": "joy",
    "sadness": "sadness", "disappointment": "sadness", "embarrassment": "sadness",
    "grief": "sadness", "remorse": "sadness",
    "anger": "anger", "annoyance": "anger", "disapproval": "anger", "disgust": "anger",
    "fear": "fear", "nervousness": "fear",
    "love": "love", "caring": "love", "desire": "love",
    "surprise": "surprise", "realization": "surprise",
    "neutral": "neutral", "confusion": "uncertain", "curiosity": "uncertain",
}


@contextmanager
def database():
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DATABASE_PATH, timeout=15)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def delete_expired_guest_profiles(connection, cutoff: int) -> int:
    expired_users = (
        "SELECT id FROM users WHERE is_guest = 1 "
        "AND guest_expires_at IS NOT NULL AND guest_expires_at <= ?"
    )
    for table in (
        "sessions",
        "predictions",
        "mood_checkins",
        "game_questions",
        "game_scores",
        "daily_emoji_tasks",
        "feedback",
        "saved_links",
    ):
        connection.execute(
            f"DELETE FROM {table} WHERE user_id IN ({expired_users})",
            (cutoff,),
        )
    cursor = connection.execute(
        f"DELETE FROM users WHERE id IN ({expired_users})",
        (cutoff,),
    )
    return cursor.rowcount


def initialize_database():
    with database() as connection:
        connection.execute(
            """CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                salt TEXT NOT NULL,
                created_at TEXT NOT NULL,
                display_name TEXT,
                is_guest INTEGER NOT NULL DEFAULT 0,
                guest_expires_at INTEGER
            )"""
        )
        user_columns = {row["name"] for row in connection.execute("PRAGMA table_info(users)")}
        if "profile_pin_hash" not in user_columns:
            connection.execute("ALTER TABLE users ADD COLUMN profile_pin_hash TEXT")
        if "guest_expires_at" not in user_columns:
            connection.execute("ALTER TABLE users ADD COLUMN guest_expires_at INTEGER")
        connection.execute(
            """UPDATE users
            SET guest_expires_at = CAST(strftime('%s', created_at) AS INTEGER) + ?
            WHERE is_guest = 1 AND guest_expires_at IS NULL
            AND strftime('%s', created_at) IS NOT NULL""",
            (GUEST_ACCOUNT_LIFETIME_SECONDS,),
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_users_guest_expiry "
            "ON users(is_guest, guest_expires_at)"
        )
        connection.execute(
            """CREATE TABLE IF NOT EXISTS sessions (
                token_hash TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                expires_at INTEGER NOT NULL
            )"""
        )
        connection.execute(
            """CREATE TABLE IF NOT EXISTS auth_rate_limits (
                key_hash TEXT PRIMARY KEY,
                attempts INTEGER NOT NULL,
                window_started_at INTEGER NOT NULL,
                blocked_until INTEGER NOT NULL DEFAULT 0
            )"""
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_auth_rate_limits_window "
            "ON auth_rate_limits(window_started_at)"
        )
        connection.execute(
            "DELETE FROM auth_rate_limits WHERE window_started_at <= ?",
            (int(time.time()) - AUTH_FAILURE_WINDOW_SECONDS,),
        )
        connection.execute(
            """CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                text TEXT NOT NULL,
                emotion TEXT NOT NULL,
                scores_json TEXT NOT NULL,
                user_id INTEGER REFERENCES users(id) ON DELETE CASCADE,
                note TEXT NOT NULL DEFAULT '',
                source_url TEXT NOT NULL DEFAULT ''
            )"""
        )
        prediction_columns = {
            row["name"] for row in connection.execute("PRAGMA table_info(predictions)")
        }
        if "user_id" not in prediction_columns:
            connection.execute("ALTER TABLE predictions ADD COLUMN user_id INTEGER REFERENCES users(id)")
        if "source_url" not in prediction_columns:
            connection.execute(
                "ALTER TABLE predictions ADD COLUMN source_url TEXT NOT NULL DEFAULT ''"
            )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_predictions_user_date "
            "ON predictions(user_id, created_at)"
        )
        connection.execute(
            """CREATE TABLE IF NOT EXISTS mood_checkins (
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                checkin_date TEXT NOT NULL,
                mood TEXT NOT NULL,
                anxiety TEXT NOT NULL DEFAULT 'mild',
                sleep_quality TEXT NOT NULL DEFAULT 'good',
                note TEXT NOT NULL DEFAULT '',
                updated_at TEXT NOT NULL,
                PRIMARY KEY (user_id, checkin_date)
            )"""
        )
        checkin_columns = {
            row["name"] for row in connection.execute("PRAGMA table_info(mood_checkins)")
        }
        if "anxiety" not in checkin_columns:
            connection.execute(
                "ALTER TABLE mood_checkins ADD COLUMN anxiety TEXT NOT NULL DEFAULT 'mild'"
            )
        if "sleep_quality" not in checkin_columns:
            connection.execute(
                "ALTER TABLE mood_checkins ADD COLUMN sleep_quality TEXT NOT NULL DEFAULT 'good'"
            )
        connection.execute(
            """CREATE TABLE IF NOT EXISTS game_questions (
                game_id TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                text TEXT NOT NULL,
                answer TEXT NOT NULL,
                is_answered INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            )"""
        )
        connection.execute(
            """CREATE TABLE IF NOT EXISTS game_scores (
                user_id INTEGER PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
                score INTEGER NOT NULL DEFAULT 0,
                streak INTEGER NOT NULL DEFAULT 0,
                best_streak INTEGER NOT NULL DEFAULT 0,
                rounds INTEGER NOT NULL DEFAULT 0,
                correct_answers INTEGER NOT NULL DEFAULT 0
            )"""
        )
        connection.execute(
            """CREATE TABLE IF NOT EXISTS daily_emoji_tasks (
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                task_date TEXT NOT NULL,
                mood TEXT NOT NULL,
                eyes TEXT NOT NULL,
                mouth TEXT NOT NULL,
                accessory TEXT NOT NULL,
                face_color TEXT NOT NULL DEFAULT '#f3cf9b',
                reward INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (user_id, task_date)
            )"""
        )
        emoji_columns = {
            row["name"] for row in connection.execute("PRAGMA table_info(daily_emoji_tasks)")
        }
        if "face_color" not in emoji_columns:
            connection.execute(
                "ALTER TABLE daily_emoji_tasks ADD COLUMN face_color TEXT NOT NULL DEFAULT '#f3cf9b'"
            )
        connection.execute(
            """CREATE TABLE IF NOT EXISTS feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                rating INTEGER NOT NULL CHECK (rating BETWEEN 1 AND 5),
                message TEXT NOT NULL,
                created_at TEXT NOT NULL
            )"""
        )
        connection.execute(
            """CREATE TABLE IF NOT EXISTS saved_links (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                title TEXT NOT NULL,
                url TEXT NOT NULL,
                created_at TEXT NOT NULL
            )"""
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_saved_links_user_date "
            "ON saved_links(user_id, created_at)"
        )
        delete_expired_guest_profiles(
            connection,
            int(time.time()) - GUEST_UPGRADE_GRACE_SECONDS,
        )


def utc_now():
    return datetime.now(timezone.utc)


def now_text():
    return utc_now().strftime("%Y-%m-%d %H:%M:%S")


def cleanup_expired_guest_profiles() -> int:
    cutoff = int(time.time()) - GUEST_UPGRADE_GRACE_SECONDS
    with database() as connection:
        return delete_expired_guest_profiles(connection, cutoff)


def today_utc() -> date:
    return utc_now().date()


def hash_password(password: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), bytes.fromhex(salt), 240_000
    ).hex()


def hash_pin(pin: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac(
        "sha256", pin.encode("utf-8"), bytes.fromhex(salt), 240_000
    ).hex()


def authentication_attempt_key(request: Request, scope: str, username: str) -> str:
    source_ip = request.client.host if request.client else "unknown"
    subject = f"{scope}\0{source_ip}\0{username.strip().casefold()}"
    return hashlib.sha256(subject.encode("utf-8")).hexdigest()


def check_auth_rate_limit(key_hash: str) -> None:
    now = int(time.time())
    with database() as connection:
        connection.execute(
            "DELETE FROM auth_rate_limits WHERE window_started_at <= ?",
            (now - AUTH_FAILURE_WINDOW_SECONDS,),
        )
        row = connection.execute(
            "SELECT attempts, window_started_at, blocked_until "
            "FROM auth_rate_limits WHERE key_hash = ?",
            (key_hash,),
        ).fetchone()
        if row and row["window_started_at"] + AUTH_FAILURE_WINDOW_SECONDS <= now:
            connection.execute("DELETE FROM auth_rate_limits WHERE key_hash = ?", (key_hash,))
            return
        retry_after = row["blocked_until"] - now if row else 0
    if retry_after > 0:
        raise HTTPException(
            status_code=429,
            detail="Too many sign-in attempts. Try again later.",
            headers={"Retry-After": str(retry_after)},
        )


def record_auth_failure(key_hash: str) -> None:
    now = int(time.time())
    with database() as connection:
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute(
            "SELECT attempts, window_started_at FROM auth_rate_limits WHERE key_hash = ?",
            (key_hash,),
        ).fetchone()
        if row is None or row["window_started_at"] + AUTH_FAILURE_WINDOW_SECONDS <= now:
            attempts = 1
            window_started_at = now
            blocked_until = 0
        else:
            attempts = row["attempts"] + 1
            window_started_at = row["window_started_at"]
            blocked_until = now + AUTH_LOCKOUT_SECONDS if attempts >= AUTH_FAILURE_LIMIT else 0
        connection.execute(
            """INSERT INTO auth_rate_limits(key_hash, attempts, window_started_at, blocked_until)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(key_hash) DO UPDATE SET attempts = excluded.attempts,
            window_started_at = excluded.window_started_at, blocked_until = excluded.blocked_until""",
            (key_hash, attempts, window_started_at, blocked_until),
        )


def clear_auth_failures(key_hash: str) -> None:
    with database() as connection:
        connection.execute("DELETE FROM auth_rate_limits WHERE key_hash = ?", (key_hash,))


def issue_token(user_id: int, lifetime_seconds: int = TOKEN_LIFETIME_SECONDS) -> str:
    token = secrets.token_urlsafe(32)
    digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
    with database() as connection:
        connection.execute(
            "INSERT INTO sessions(token_hash, user_id, expires_at) VALUES (?, ?, ?)",
            (digest, user_id, int(time.time()) + lifetime_seconds),
        )
    return token


def public_user(row):
    guest_expires_at = row["guest_expires_at"]
    return {
        "id": row["id"],
        "username": row["username"],
        "display_name": row["display_name"] or row["username"],
        "is_guest": bool(row["is_guest"]),
        "guest_expires_at": (
            datetime.fromtimestamp(guest_expires_at, timezone.utc).isoformat()
            if guest_expires_at is not None and row["is_guest"]
            else None
        ),
    }


def extract_token(authorization):
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Sign in to continue.")
    token = authorization[7:].strip()
    if not token:
        raise HTTPException(status_code=401, detail="Your session is invalid.")
    return token


def authenticated_user_row(authorization, allow_expired_guest=False):
    token_hash = hashlib.sha256(extract_token(authorization).encode("utf-8")).hexdigest()
    now = int(time.time())
    with database() as connection:
        delete_expired_guest_profiles(
            connection,
            now - GUEST_UPGRADE_GRACE_SECONDS,
        )
        row = connection.execute(
            """SELECT u.* FROM sessions s JOIN users u ON u.id = s.user_id
            WHERE s.token_hash = ? AND s.expires_at > ?""",
            (token_hash, now),
        ).fetchone()
    if row is None:
        raise HTTPException(status_code=401, detail="Your session has expired. Sign in again.")
    if (
        row["is_guest"]
        and row["guest_expires_at"] is not None
        and row["guest_expires_at"] <= now
        and not allow_expired_guest
    ):
        raise HTTPException(
            status_code=403,
            detail="Guest access expired. Set a password to keep your profile and saved data.",
        )
    return row


def current_user(authorization: Annotated[str | None, Header()] = None):
    row = authenticated_user_row(authorization)
    return public_user(row)


User = Annotated[dict, Depends(current_user)]


def issue_auth_for_row(row):
    lifetime_seconds = TOKEN_LIFETIME_SECONDS
    if row["is_guest"] and row["guest_expires_at"] is not None:
        lifetime_seconds = max(
            lifetime_seconds,
            row["guest_expires_at"] + GUEST_UPGRADE_GRACE_SECONDS - int(time.time()),
        )
    return {
        "access_token": issue_token(row["id"], lifetime_seconds),
        **public_user(row),
    }


class Credentials(BaseModel):
    username: str = Field(min_length=3, max_length=32)
    password: str = Field(min_length=8, max_length=256)


class ProfileCreate(BaseModel):
    username: str = Field(min_length=1, max_length=32)
    pin: str = Field(pattern=r"^\d{4,12}$")
    display_name: str | None = Field(default=None, min_length=1, max_length=80)


class GuestUpgradeRequest(BaseModel):
    username: str = Field(min_length=3, max_length=32)
    password: str = Field(min_length=8, max_length=256)


class ProfileOpen(BaseModel):
    username: str = Field(min_length=1, max_length=32)
    pin: str = Field(pattern=r"^\d{4,12}$")


class PredictionRequest(BaseModel):
    text: str = Field(min_length=1, max_length=5000)
    source_url: str = Field(default="", max_length=2000)


class SavedLinkRequest(BaseModel):
    title: str = Field(min_length=1, max_length=120)
    url: str = Field(min_length=1, max_length=2000)


class MoodCheckin(BaseModel):
    mood: str = Field(min_length=1, max_length=32)
    anxiety: Literal["low", "mild", "moderate", "severe"] = "mild"
    sleep_quality: Literal["poor", "fair", "good", "excellent"] = "good"
    note: str = Field(default="", max_length=500)


class GuessRequest(BaseModel):
    game_id: str
    guess: str


class DailyEmojiSubmission(BaseModel):
    mood: str
    eyes: Literal["• •", "◡ ◡", "✧ ✧", "– –"]
    mouth: Literal["ᴗ", "﹏", "o", "‿"]
    accessory: Literal["none", "tiny star", "leaf", "cap"]
    face_color: Literal[
        "#f3cf9b", "#eab5a7", "#c5d6bd", "#c3d4e2", "#d5c6dc", "#e5d9b9"
    ]


class FeedbackRequest(BaseModel):
    rating: int = Field(ge=1, le=5)
    message: str = Field(min_length=1, max_length=2000)


@lru_cache(maxsize=1)
def load_emotion_model():
    if MODEL_PATH.exists():
        try:
            model = _validate_model(joblib.load(MODEL_PATH))
            trained_emotions = set(EMOTIONS) - {"uncertain"}
            if trained_emotions.issubset(set(getattr(model, "classes_", []))):
                return model
        except Exception as error:
            print(f"Ignoring invalid cached emotion model {MODEL_PATH}: {error}")

    model = train_emotion_model()
    _persist_model(model)
    return _validate_model(model)


def _persist_model(model):
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = MODEL_PATH.with_name(MODEL_PATH.name + ".tmp")
    try:
        joblib.dump(model, temporary_path)
        temporary_path.replace(MODEL_PATH)
    finally:
        temporary_path.unlink(missing_ok=True)


def load_training_splits():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    splits = {}
    for split in ("train", "dev", "test"):
        texts = []
        targets = []
        path = DATA_DIR / f"goemotions_{split}.tsv"
        if not path.exists():
            url = f"{GOEMOTIONS_BASE_URL}/{split}.tsv"
            download_path = path.with_name(path.name + ".download")
            try:
                with urllib.request.urlopen(url, timeout=30) as response:
                    download_path.write_bytes(response.read())
                download_path.replace(path)
            except (OSError, urllib.error.URLError) as error:
                download_path.unlink(missing_ok=True)
                raise RuntimeError(
                    f"Could not download {split} dataset from {url}: {error}"
                ) from error
        with path.open("r", encoding="utf-8", newline="") as source:
            reader = csv.reader(source, delimiter="\t")
            for row in reader:
                if len(row) < 2 or not row[0].strip():
                    continue
                try:
                    labels = {
                        GOEMOTIONS_TO_EMOTION[GOEMOTIONS_LABELS[int(label_id)]]
                        for label_id in row[1].split(",")
                        if 0 <= int(label_id) < len(GOEMOTIONS_LABELS)
                        and GOEMOTIONS_LABELS[int(label_id)] in GOEMOTIONS_TO_EMOTION
                    }
                except ValueError:
                    continue
                # Keep only examples with one unambiguous app-level target.
                if len(labels) == 1:
                    text = normalize_prediction_text(row[0])
                    if text:
                        texts.append(text)
                        targets.append(labels.pop())
        if not texts:
            raise ValueError(f"The GoEmotions {split} split contains no usable examples.")
        splits[split] = (texts, targets)

    trained_emotions = set(EMOTIONS) - {"uncertain"}
    if (
        not trained_emotions.issubset(set(splits["train"][1]))
        or not trained_emotions.issubset(set(splits["dev"][1]))
    ):
        raise ValueError(
            "The GoEmotions train/dev data did not provide usable examples for all "
            "seven concrete InnerEcho emotion categories."
        )
    return splits


def load_training_data():
    """Return train+dev data for final fitting and the held-out test split."""
    splits = load_training_splits()
    training_texts = splits["train"][0] + splits["dev"][0]
    training_targets = splits["train"][1] + splits["dev"][1]
    return training_texts, training_targets, splits["test"]


def normalize_prediction_text(text):
    """Normalize text consistently for training and inference."""
    text = re.sub(r"\[[A-Z][A-Z_]*\]", " ", text, flags=re.IGNORECASE)
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\b\d{3,}(?:\s*[-.]?\s*)?\b", " ", text)
    text = re.sub(r"[^\w'!?.,;:()$%\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def train_emotion_model():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.dummy import DummyClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import GridSearchCV, StratifiedKFold
    from sklearn.metrics import (
        accuracy_score,
        classification_report,
        ConfusionMatrixDisplay,
        confusion_matrix,
        f1_score,
        precision_recall_fscore_support,
    )
    from sklearn.pipeline import FeatureUnion, Pipeline, make_pipeline

    splits = load_training_splits()
    train_texts, train_targets = splits["train"]
    dev_texts, dev_targets = splits["dev"]
    test_texts, test_targets = splits["test"]
    final_training_texts = train_texts + dev_texts
    final_training_targets = train_targets + dev_targets
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    def build_features():
        features = FeatureUnion(
            [
                (
                    "word_tfidf",
                    TfidfVectorizer(
                        max_features=30_000,
                        min_df=2,
                        ngram_range=(1, 2),
                        strip_accents="unicode",
                        sublinear_tf=True,
                    ),
                ),
                (
                    "char_tfidf",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        max_features=15_000,
                        min_df=2,
                        ngram_range=(3, 5),
                        sublinear_tf=True,
                    ),
                ),
            ]
        )
        return features

    def build_model(c_value, class_weight):
        return make_pipeline(
            build_features(),
            LogisticRegression(
                C=c_value,
                max_iter=500,
                solver="lbfgs",
                class_weight=class_weight,
                random_state=42,
            ),
        )

    def make_thresholded_predictions(model, texts, threshold):
        predictions = []
        for probabilities in model.predict_proba(texts):
            score_map = dict(zip(model.classes_, probabilities))
            best_label = max(score_map, key=score_map.get)
            if score_map[best_label] < threshold:
                predictions.append("uncertain")
            else:
                predictions.append(best_label)
        return predictions

    def choose_threshold(model, validation_texts, validation_targets):
        """Choose the uncertainty threshold on the dev split using a train-only model."""
        thresholds = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
        best_threshold = UNCERTAIN_THRESHOLD
        best_f1 = -1.0
        for threshold in thresholds:
            predictions = make_thresholded_predictions(model, validation_texts, threshold)
            score = f1_score(
                validation_targets,
                predictions,
                labels=EMOTIONS,
                average="macro",
                zero_division=0,
            )
            if score > best_f1:
                best_threshold = threshold
                best_f1 = score
        return best_threshold

    print("\nRunning 5-fold stratified cross-validation and GridSearchCV...")

    baseline = DummyClassifier(strategy="most_frequent")
    baseline_scores = []
    for fold_train_indices, fold_valid_indices in cv.split(train_texts, train_targets):
        fold_train_texts = [train_texts[index] for index in fold_train_indices]
        fold_train_targets = [train_targets[index] for index in fold_train_indices]
        fold_valid_texts = [train_texts[index] for index in fold_valid_indices]
        fold_valid_targets = [train_targets[index] for index in fold_valid_indices]
        baseline.fit(fold_train_texts, fold_train_targets)
        baseline_predictions = baseline.predict(fold_valid_texts)
        baseline_scores.append(
            f1_score(
                fold_valid_targets,
                baseline_predictions,
                labels=sorted(set(train_targets)),
                average="macro",
                zero_division=0,
            )
        )
    baseline_macro_f1 = sum(baseline_scores) / len(baseline_scores)
    print(
        f"\nBaseline (most-frequent class): mean 5-fold macro-F1={baseline_macro_f1:.3f}"
    )

    searches = [
        (
            "Logistic Regression",
            Pipeline([
                ("features", build_features()),
                ("classifier", LogisticRegression(max_iter=500, solver="lbfgs", random_state=42)),
            ]),
            {
                "classifier__C": [0.5, 1.0, 2.0],
                "classifier__class_weight": [None, "balanced"],
            },
        ),
        (
            "Decision Tree",
            Pipeline([
                ("features", build_features()),
                ("classifier", DecisionTreeClassifier(random_state=42)),
            ]),
            {
                "classifier__max_depth": [20, 40],
                "classifier__min_samples_leaf": [2],
                "classifier__class_weight": ["balanced"],
            },
        ),
        (
            "Random Forest",
            Pipeline([
                ("features", build_features()),
                ("classifier", RandomForestClassifier(
                    n_estimators=30,
                    random_state=42,
                    n_jobs=-1,
                )),
            ]),
            {
                "classifier__max_depth": [30],
                "classifier__min_samples_leaf": [2],
                "classifier__class_weight": ["balanced"],
            },
        ),
    ]

    best_search = None
    best_score = -1.0
    best_name = None
    for name, pipeline, parameter_grid in searches:
        search = GridSearchCV(
            pipeline,
            parameter_grid,
            cv=cv,
            scoring="f1_macro",
            n_jobs=-1,
            refit=True,
            return_train_score=False,
        )
        search.fit(train_texts, train_targets)
        print(
            f"{name}: best 5-fold macro-F1={search.best_score_:.3f}, "
            f"parameters={search.best_params_}"
        )
        if search.best_score_ > best_score:
            best_score = search.best_score_
            best_search = search
            best_name = name

    print(
        f"\nSelected model: {best_name} "
        f"(CV macro-F1={best_score:.3f}, baseline={baseline_macro_f1:.3f})"
    )
    if best_score <= baseline_macro_f1:
        print("Warning: the selected model does not outperform the most-frequent baseline.")

    final_model = best_search.best_estimator_
    best_threshold = choose_threshold(final_model, dev_texts, dev_targets)
    final_model.uncertain_threshold_ = best_threshold

    train_counts = {label: train_targets.count(label) for label in EMOTIONS}
    dev_counts = {label: dev_targets.count(label) for label in EMOTIONS}
    print("\nClass distribution in training data:")
    for label in EMOTIONS:
        print(f"  {label:10} train={train_counts[label]}  dev={dev_counts[label]}")

    final_model.fit(final_training_texts, final_training_targets)
    final_model.uncertain_threshold_ = best_threshold
    print(f"\nBest uncertainty threshold selected on dev split: {final_model.uncertain_threshold_:.2f}")

    if test_texts:
        test_predictions = make_thresholded_predictions(
            final_model, test_texts, final_model.uncertain_threshold_
        )
        print(f"\nGoEmotions test accuracy: {accuracy_score(test_targets, test_predictions):.3f}")
        test_macro_f1 = f1_score(
            test_targets, test_predictions, labels=EMOTIONS, average="macro", zero_division=0
        )
        print(f"GoEmotions test macro-F1: {test_macro_f1:.3f}")
        print(classification_report(test_targets, test_predictions, labels=EMOTIONS, zero_division=0))
        precision, recall, f1, support = precision_recall_fscore_support(
            test_targets,
            test_predictions,
            labels=EMOTIONS,
            zero_division=0,
        )
        print("\nPer-emotion F1:")
        for label, score, prec, rec, count in zip(EMOTIONS, f1, precision, recall, support):
            print(
                f"  {label:10} F1={score:.3f}  precision={prec:.3f}  recall={rec:.3f}  support={count}"
            )

        matrix = confusion_matrix(
            test_targets,
            test_predictions,
            labels=EMOTIONS,
        )
        print("\nConfusion matrix:")
        print("  Rows = actual emotion; columns = predicted emotion")
        print("  " + "  ".join(f"{label:>9}" for label in EMOTIONS))
        for label, counts in zip(EMOTIONS, matrix):
            print("  " + "  ".join(f"{count:>9}" for count in counts))

        try:
            import matplotlib.pyplot as plt

            figure, axis = plt.subplots(figsize=(10, 8))
            display = ConfusionMatrixDisplay(
                confusion_matrix=matrix,
                display_labels=EMOTIONS,
            )
            display.plot(
                ax=axis,
                cmap="Blues",
                xticks_rotation=45,
                values_format="d",
            )
            axis.set_title("InnerEcho Test-Set Confusion Matrix")
            axis.set_xlabel("Predicted emotion")
            axis.set_ylabel("Actual emotion")
            figure.tight_layout()
            matrix_path = DATA_DIR / "confusion_matrix.png"
            matrix_path.parent.mkdir(parents=True, exist_ok=True)
            figure.savefig(matrix_path, dpi=150, bbox_inches="tight")
            plt.close(figure)
            print(f"\nConfusion matrix image saved to: {matrix_path}")
        except ImportError:
            print("\nMatplotlib is not installed; only the text confusion matrix was printed.")
    return final_model


def _validate_model(model):
    if not hasattr(model, "predict_proba") or not hasattr(model, "classes_"):
        raise ValueError("The configured model must support predict_proba.")
    return model


def predict_emotion(text):
    normalized_text = normalize_prediction_text(text)
    if not normalized_text:
        raise HTTPException(
            status_code=422,
            detail="Enter text that contains words or characters after removing URLs and long numbers.",
        )
    try:
        model = load_emotion_model()
    except (OSError, ValueError, ImportError, RuntimeError) as error:
        raise HTTPException(status_code=503, detail=f"Emotion model unavailable: {error}") from error
    probabilities = model.predict_proba([normalized_text])[0]
    scores = {
        str(label): float(probability) * 100
        for label, probability in zip(model.classes_, probabilities)
    }
    best_emotion = max(scores, key=scores.get)
    threshold = float(getattr(model, "uncertain_threshold_", UNCERTAIN_THRESHOLD))
    emotion = best_emotion
    if scores[best_emotion] / 100 < threshold:
        emotion = "uncertain"
    scores.setdefault("uncertain", 0.0)
    return emotion, {label: round(score, 2) for label, score in scores.items()}


initialize_database()


@app.get("/health")
def health():
    model_loaded = load_emotion_model.cache_info().currsize > 0
    model_cache_exists = MODEL_PATH.is_file()
    return {
        "status": "ok",
        "model_loaded": model_loaded,
        "model_loaded_in_memory": model_loaded,
        "model_cache_exists": model_cache_exists,
        "model_state": (
            "loaded_in_memory"
            if model_loaded
            else "cache_present_not_loaded"
            if model_cache_exists
            else "no_cache"
        ),
    }


@app.post("/profiles/guest")
def create_guest_profile():
    cleanup_expired_guest_profiles()
    username = f"guest_{secrets.token_hex(6)}"
    salt = secrets.token_bytes(16).hex()
    guest_expires_at = int(time.time()) + GUEST_ACCOUNT_LIFETIME_SECONDS
    with database() as connection:
        cursor = connection.execute(
            """INSERT INTO users(
                username, password_hash, salt, created_at, display_name, is_guest, guest_expires_at
            ) VALUES (?, ?, ?, ?, ?, 1, ?)""",
            (
                username,
                hash_password(secrets.token_urlsafe(32), salt),
                salt,
                now_text(),
                f"Guest {secrets.token_hex(3)}",
                guest_expires_at,
            ),
        )
        user_id = cursor.lastrowid
        row = connection.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    return issue_auth_for_row(row)


@app.post("/profiles/create")
def create_profile(payload: ProfileCreate):
    display_name = re.sub(r"\s+", " ", (payload.display_name or payload.username)).strip()
    if not re.fullmatch(r"[\w .'-]{1,32}", display_name, flags=re.UNICODE):
        raise HTTPException(
            status_code=422,
            detail="Use a name up to 32 characters with letters, spaces, apostrophes, dots, or dashes.",
        )
    username = display_name.casefold()
    salt = secrets.token_bytes(16).hex()
    password = secrets.token_urlsafe(32)
    pin_digest = hash_pin(payload.pin, salt)
    try:
        with database() as connection:
            cursor = connection.execute(
                """INSERT INTO users(username, password_hash, salt, created_at, display_name,
                   profile_pin_hash) VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    username,
                    hash_password(password, salt),
                    salt,
                    now_text(),
                    display_name,
                    pin_digest,
                ),
            )
            row = connection.execute(
                "SELECT * FROM users WHERE id = ?", (cursor.lastrowid,)
            ).fetchone()
    except sqlite3.IntegrityError as error:
        raise HTTPException(status_code=409, detail="That profile name is already in use.") from error
    return issue_auth_for_row(row)


@app.post("/profiles/guest/upgrade")
def upgrade_guest_profile(
    payload: GuestUpgradeRequest,
    authorization: Annotated[str | None, Header()] = None,
):
    row = authenticated_user_row(authorization, allow_expired_guest=True)
    if not row["is_guest"]:
        raise HTTPException(status_code=409, detail="This profile is already password-protected.")
    username = payload.username.strip().lower()
    if not re.fullmatch(r"[a-z0-9_.-]{3,32}", username):
        raise HTTPException(
            status_code=422,
            detail="Use 3-32 letters, numbers, dots, dashes, or underscores.",
        )
    display_name = payload.username.strip()
    salt = secrets.token_bytes(16).hex()
    try:
        with database() as connection:
            cursor = connection.execute(
                """UPDATE users SET username = ?, display_name = ?, password_hash = ?,
                salt = ?, is_guest = 0, guest_expires_at = NULL WHERE id = ? AND is_guest = 1""",
                (
                    username,
                    display_name,
                    hash_password(payload.password, salt),
                    salt,
                    row["id"],
                ),
            )
            if cursor.rowcount != 1:
                raise HTTPException(
                    status_code=409,
                    detail="This guest profile has already been upgraded or is no longer available.",
                )
            connection.execute("DELETE FROM sessions WHERE user_id = ?", (row["id"],))
            upgraded_row = connection.execute(
                "SELECT * FROM users WHERE id = ?", (row["id"],)
            ).fetchone()
    except sqlite3.IntegrityError as error:
        raise HTTPException(status_code=409, detail="That username is already in use.") from error
    return issue_auth_for_row(upgraded_row)


@app.post("/profiles/open")
def open_profile(payload: ProfileOpen, request: Request):
    username = re.sub(r"\s+", " ", payload.username).strip().casefold()
    rate_limit_key = authentication_attempt_key(request, "pin", username)
    check_auth_rate_limit(rate_limit_key)
    with database() as connection:
        row = connection.execute(
            "SELECT * FROM users WHERE username = ?",
            (username,),
        ).fetchone()
    if (
        row is None
        or not row["profile_pin_hash"]
        or not hmac.compare_digest(hash_pin(payload.pin, row["salt"]), row["profile_pin_hash"])
    ):
        record_auth_failure(rate_limit_key)
        raise HTTPException(status_code=401, detail="Profile name or PIN is incorrect.")
    clear_auth_failures(rate_limit_key)
    return issue_auth_for_row(row)


@app.post("/auth/register")
def register(payload: Credentials):
    username = payload.username.strip().lower()
    if not re.fullmatch(r"[a-z0-9_.-]{3,32}", username):
        raise HTTPException(
            status_code=422,
            detail="Use 3-32 letters, numbers, dots, dashes, or underscores.",
        )
    salt = secrets.token_bytes(16).hex()
    try:
        with database() as connection:
            cursor = connection.execute(
                """INSERT INTO users(username, password_hash, salt, created_at, display_name)
                VALUES (?, ?, ?, ?, ?)""",
                (username, hash_password(payload.password, salt), salt, now_text(), username),
            )
            row = connection.execute(
                "SELECT * FROM users WHERE id = ?", (cursor.lastrowid,)
            ).fetchone()
    except sqlite3.IntegrityError as error:
        raise HTTPException(status_code=409, detail="That username is already in use.") from error
    return issue_auth_for_row(row)


@app.post("/auth/login")
def login(payload: Credentials, request: Request):
    username = payload.username.strip().lower()
    rate_limit_key = authentication_attempt_key(request, "password", username)
    check_auth_rate_limit(rate_limit_key)
    with database() as connection:
        row = connection.execute(
            "SELECT * FROM users WHERE username = ?", (username,)
        ).fetchone()
    if row is None or not hmac.compare_digest(
        hash_password(payload.password, row["salt"]), row["password_hash"]
    ):
        record_auth_failure(rate_limit_key)
        raise HTTPException(status_code=401, detail="Username or password is incorrect.")
    clear_auth_failures(rate_limit_key)
    return issue_auth_for_row(row)


@app.get("/auth/me")
def me(user: User):
    return user


@app.post("/auth/logout")
def logout(authorization: Annotated[str | None, Header()], user: User):
    token_hash = hashlib.sha256(extract_token(authorization).encode("utf-8")).hexdigest()
    with database() as connection:
        connection.execute("DELETE FROM sessions WHERE token_hash = ?", (token_hash,))
    return {"ok": True}


@app.get("/links")
def saved_links(user: User):
    with database() as connection:
        rows = connection.execute(
            """SELECT id, title, url, created_at FROM saved_links
            WHERE user_id = ? ORDER BY id DESC""",
            (user["id"],),
        ).fetchall()
    return [dict(row) for row in rows]


@app.post("/links")
def save_link(payload: SavedLinkRequest, user: User):
    title = re.sub(r"\s+", " ", payload.title).strip()
    url = payload.url.strip()
    if not title:
        raise HTTPException(status_code=422, detail="Add a title for this link.")
    try:
        parsed_url = urlsplit(url)
        hostname = parsed_url.hostname
    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail="Enter a complete link beginning with http:// or https://.",
        ) from error
    if (
        parsed_url.scheme.lower() not in {"http", "https"}
        or not hostname
        or any(character.isspace() for character in url)
    ):
        raise HTTPException(
            status_code=422,
            detail="Enter a complete link beginning with http:// or https://.",
        )
    created_at = now_text()
    with database() as connection:
        cursor = connection.execute(
            """INSERT INTO saved_links(user_id, title, url, created_at)
            VALUES (?, ?, ?, ?)""",
            (user["id"], title, url, created_at),
        )
        link_id = cursor.lastrowid
    return {"id": link_id, "title": title, "url": url, "created_at": created_at}


@app.delete("/links/{link_id}")
def delete_saved_link(link_id: int, user: User):
    with database() as connection:
        cursor = connection.execute(
            "DELETE FROM saved_links WHERE id = ? AND user_id = ?",
            (link_id, user["id"]),
        )
        if cursor.rowcount == 0:
            raise HTTPException(status_code=404, detail="Saved link not found.")
    return {"ok": True}


@app.post("/predict")
def analyze(payload: PredictionRequest, user: User):
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="Enter text to analyze.")
    source_url = payload.source_url.strip()
    duplicate_cutoff = (utc_now() - timedelta(seconds=10)).strftime(
        "%Y-%m-%d %H:%M:%S"
    )
    with database() as connection:
        existing = connection.execute(
            """SELECT text, emotion, scores_json, source_url
            FROM predictions
            WHERE user_id = ? AND text = ? AND source_url = ? AND created_at >= ?
            ORDER BY id DESC LIMIT 1""",
            (user["id"], text, source_url, duplicate_cutoff),
        ).fetchone()
    if existing is not None:
        return {
            "text": existing["text"],
            "emotion": existing["emotion"],
            "scores": json.loads(existing["scores_json"]),
            "source_url": existing["source_url"],
        }

    emotion, scores = predict_emotion(text)
    with database() as connection:
        connection.execute("BEGIN IMMEDIATE")
        duplicate_cutoff = (utc_now() - timedelta(seconds=10)).strftime(
            "%Y-%m-%d %H:%M:%S"
        )
        existing = connection.execute(
            """SELECT text, emotion, scores_json, source_url
            FROM predictions
            WHERE user_id = ? AND text = ? AND source_url = ? AND created_at >= ?
            ORDER BY id DESC LIMIT 1""",
            (user["id"], text, source_url, duplicate_cutoff),
        ).fetchone()
        if existing is not None:
            return {
                "text": existing["text"],
                "emotion": existing["emotion"],
                "scores": json.loads(existing["scores_json"]),
                "source_url": existing["source_url"],
            }
        connection.execute(
            """INSERT INTO predictions(created_at, text, emotion, scores_json, user_id, source_url)
            VALUES (?, ?, ?, ?, ?, ?)""",
            (now_text(), text, emotion, json.dumps(scores), user["id"], source_url),
        )
    return {"text": text, "emotion": emotion, "scores": scores, "source_url": source_url}


@app.get("/history")
def history(user: User):
    with database() as connection:
        rows = connection.execute(
            """SELECT MIN(id) AS id, created_at, text, emotion, scores_json, source_url
            FROM predictions WHERE user_id = ?
            GROUP BY user_id, created_at, text, emotion, scores_json, source_url
            ORDER BY id DESC""",
            (user["id"],),
        ).fetchall()
    return [
        {
            "id": row["id"],
            "created_at": row["created_at"],
            "text": row["text"],
            "emotion": row["emotion"],
            "scores": json.loads(row["scores_json"]),
            "source_url": row["source_url"],
        }
        for row in rows
    ]


@app.delete("/history")
def delete_history(user: User):
    with database() as connection:
        connection.execute("DELETE FROM predictions WHERE user_id = ?", (user["id"],))
    return {"ok": True}


@app.get("/insights/trends")
def trends(user: User, days: int = 30):
    if not 1 <= days <= 365:
        raise HTTPException(status_code=422, detail="Days must be between 1 and 365.")
    start_date = (today_utc() - timedelta(days=days - 1)).isoformat()
    with database() as connection:
        rows = connection.execute(
            """SELECT day, emotion, COUNT(*) AS count
            FROM (
                SELECT DISTINCT substr(created_at, 1, 10) AS day, emotion,
                    created_at, text, scores_json, source_url
                FROM predictions
                WHERE user_id = ? AND substr(created_at, 1, 10) >= ?
            )
            GROUP BY day, emotion ORDER BY day""",
            (user["id"], start_date),
        ).fetchall()
    by_day = {}
    for row in rows:
        by_day.setdefault(row["day"], {})[row["emotion"]] = row["count"]
    return {
        "days": days,
        "start_date": start_date,
        "end_date": today_utc().isoformat(),
        "labels": EMOTIONS,
        "records": [{"date": day, "counts": counts} for day, counts in sorted(by_day.items())],
    }


@app.get("/mood-checkin")
def get_mood_checkin(user: User):
    today = today_utc().isoformat()
    with database() as connection:
        row = connection.execute(
            """SELECT mood, anxiety, sleep_quality, note, updated_at FROM mood_checkins
            WHERE user_id = ? AND checkin_date = ?""",
            (user["id"], today),
        ).fetchone()
    return {"date": today, "checkin": dict(row) if row else None}


@app.get("/mood-checkin/history")
def mood_checkin_history(user: User, days: int = 30):
    if not 1 <= days <= 365:
        raise HTTPException(status_code=422, detail="Days must be between 1 and 365.")
    start_date = (today_utc() - timedelta(days=days - 1)).isoformat()
    with database() as connection:
        rows = connection.execute(
            """SELECT checkin_date, mood, anxiety, sleep_quality, note, updated_at
            FROM mood_checkins
            WHERE user_id = ? AND checkin_date >= ? ORDER BY checkin_date DESC""",
            (user["id"], start_date),
        ).fetchall()
    return [dict(row) for row in rows]


@app.post("/mood-checkin")
def save_mood_checkin(payload: MoodCheckin, user: User):
    mood = payload.mood.strip().lower()
    if mood not in EMOTIONS:
        raise HTTPException(status_code=422, detail="Choose one of the listed emotions.")
    today = today_utc().isoformat()
    with database() as connection:
        connection.execute(
            """INSERT INTO mood_checkins(
                user_id, checkin_date, mood, anxiety, sleep_quality, note, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(user_id, checkin_date) DO UPDATE SET
            mood = excluded.mood, anxiety = excluded.anxiety,
            sleep_quality = excluded.sleep_quality, note = excluded.note,
            updated_at = excluded.updated_at""",
            (
                user["id"],
                today,
                mood,
                payload.anxiety,
                payload.sleep_quality,
                payload.note.strip(),
                now_text(),
            ),
        )
    return {
        "date": today,
        "mood": mood,
        "anxiety": payload.anxiety,
        "sleep_quality": payload.sleep_quality,
        "note": payload.note.strip(),
    }


@app.post("/game/next")
def next_game_question(user: User):
    answer = secrets.choice(EMOTIONS)
    text = secrets.choice(GAME_EXAMPLES[answer])
    game_id = secrets.token_urlsafe(18)
    with database() as connection:
        connection.execute(
            "DELETE FROM game_questions WHERE user_id = ? AND is_answered = 0", (user["id"],)
        )
        connection.execute(
            """INSERT INTO game_questions(game_id, user_id, text, answer, created_at)
            VALUES (?, ?, ?, ?, ?)""",
            (game_id, user["id"], text, answer, now_text()),
        )
        connection.execute(
            "INSERT OR IGNORE INTO game_scores(user_id) VALUES (?)", (user["id"],)
        )
    return {"game_id": game_id, "text": text, "labels": EMOTIONS}


@app.post("/game/guess")
def submit_game_guess(payload: GuessRequest, user: User):
    if payload.guess not in EMOTIONS:
        raise HTTPException(status_code=422, detail="Choose a listed emotion.")
    with database() as connection:
        row = connection.execute(
            """SELECT answer, is_answered FROM game_questions
            WHERE game_id = ? AND user_id = ?""",
            (payload.game_id, user["id"]),
        ).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Question not found. Start another round.")
        if row["is_answered"]:
            raise HTTPException(status_code=409, detail="This question was already answered.")
        correct = payload.guess == row["answer"]
        connection.execute(
            "UPDATE game_questions SET is_answered = 1 WHERE game_id = ?", (payload.game_id,)
        )
        connection.execute("INSERT OR IGNORE INTO game_scores(user_id) VALUES (?)", (user["id"],))
        old_score = connection.execute(
            "SELECT * FROM game_scores WHERE user_id = ?", (user["id"],)
        ).fetchone()
        streak = old_score["streak"] + 1 if correct else 0
        connection.execute(
            """UPDATE game_scores SET score = score + ?, rounds = rounds + 1,
            correct_answers = correct_answers + ?, streak = ?,
            best_streak = MAX(best_streak, ?) WHERE user_id = ?""",
            (10 if correct else 0, int(correct), streak, streak, user["id"]),
        )
    return {"correct": correct, "answer": row["answer"]}


@app.get("/game/score")
def game_score(user: User):
    with database() as connection:
        row = connection.execute(
            "SELECT score, streak, best_streak, rounds, correct_answers "
            "FROM game_scores WHERE user_id = ?",
            (user["id"],),
        ).fetchone()
    return dict(row) if row else {
        "score": 0, "streak": 0, "best_streak": 0, "rounds": 0, "correct_answers": 0
    }


def daily_goal(user_id):
    day = today_utc().isoformat()
    digest = hashlib.sha256(f"{user_id}:{day}".encode("utf-8")).digest()
    return EMOJI_GOALS[digest[0] % len(EMOJI_GOALS)]


@app.get("/game/daily-emoji")
def get_daily_emoji(user: User):
    today = today_utc().isoformat()
    with database() as connection:
        row = connection.execute(
            """SELECT mood, eyes, mouth, accessory, face_color, reward FROM daily_emoji_tasks
            WHERE user_id = ? AND task_date = ?""",
            (user["id"], today),
        ).fetchone()
    return {
        "date": today,
        "goal": daily_goal(user["id"]),
        "completed": row is not None,
        "submission": dict(row) if row else None,
    }


@app.post("/game/daily-emoji")
def submit_daily_emoji(payload: DailyEmojiSubmission, user: User):
    if payload.mood not in EMOTIONS:
        raise HTTPException(status_code=422, detail="Choose a listed emotion.")
    today = today_utc().isoformat()
    goal = daily_goal(user["id"])
    reward = 10 if payload.mood == goal else 0
    try:
        with database() as connection:
            connection.execute(
                """INSERT INTO daily_emoji_tasks
                (user_id, task_date, mood, eyes, mouth, accessory, face_color, reward, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    user["id"], today, payload.mood, payload.eyes, payload.mouth,
                    payload.accessory, payload.face_color, reward, now_text(),
                ),
            )
            if reward:
                connection.execute(
                    "INSERT OR IGNORE INTO game_scores(user_id) VALUES (?)",
                    (user["id"],),
                )
                connection.execute(
                    "UPDATE game_scores SET score = score + ? WHERE user_id = ?",
                    (reward, user["id"]),
                )
    except sqlite3.IntegrityError as error:
        raise HTTPException(status_code=409, detail="Today's emoji mission is already complete.") from error
    return {"date": today, "goal": goal, "reward": reward, "completed": True}


@app.post("/feedback")
def submit_feedback(payload: FeedbackRequest, user: User):
    with database() as connection:
        connection.execute(
            "INSERT INTO feedback(user_id, rating, message, created_at) VALUES (?, ?, ?, ?)",
            (user["id"], payload.rating, payload.message.strip(), now_text()),
        )
    return {"ok": True}
