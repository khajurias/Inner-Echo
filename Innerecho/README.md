# InnerEcho — Emotion Insights & Mood Journal

InnerEcho is an emotion-reflection web app that estimates the emotional category of user-submitted text. It combines a hand-styled Streamlit interface, a FastAPI REST API, a scikit-learn text-classification model, and a SQLite database. The `MOODMIRROR_` environment-variable prefix is retained for compatibility with earlier project versions.

The model is a learning and reflection aid. It cannot determine a person's actual feelings with certainty, and its scores are estimates rather than clinically validated probabilities.

## Features

- Voice-note emotion transcription and per-class score display
- Score-ranked graphical emotion chart for each analysis
- Emotion-matched screen background and accent colors after each prediction
- Public review-page collection and emotion analysis
- Sign-in, account creation, guest access, and PIN-protected profiles
- Daily mood check-ins
- 30-day emotion analysis trends and recent check-in history
- Separate titled link shelf for saving useful web pages
- User-specific prediction history, including history deletion
- Emotion game with score and streak tracking
- Daily emoji mission and feedback submission
- Custom Emoji Maker with selectable expressions, accessories, and face colors
- FastAPI interactive API documentation at `/docs`

## Technology

| Layer | Technology |
|---|---|
| User interface | Streamlit |
| REST API | FastAPI and Uvicorn |
| Machine learning | scikit-learn TF-IDF and Logistic Regression |
| Dataset | GoEmotions TSV train/test splits |
| Persistence | SQLite |

## Model and dataset

The backend reads GoEmotions TSV files named `goemotions_train.tsv`, `goemotions_dev.tsv`, and `goemotions_test.tsv`. Missing splits are downloaded from the configured GoEmotions data URL and cached in the data directory. The model trains on the filtered train and development splits and reports metrics on the filtered test split.

During loading, the code:

1. Skips malformed rows and invalid label IDs.
2. Removes anonymization placeholders such as `[NAME]` and `[RELIGION]`.
3. Converts text to lowercase and normalizes whitespace.
4. Removes URLs and very long digit sequences.
5. Removes unsupported punctuation while retaining useful apostrophes and punctuation such as `!?.,;:()$%`.
6. Maps GoEmotions labels to the app's categories (including `disgust` to `anger`).
7. Keeps examples only when all usable labels map to one app category.
8. Exposes class counts during training so underrepresented emotions can be identified early.

The app model categories are `joy`, `sadness`, `anger`, `fear`, `love`, `surprise`, `neutral`, and `uncertain`. GoEmotions `confusion` and `curiosity` examples map to `uncertain`, so it is a trained class. The same label is also used as a fallback when the leading model score is below the selected threshold.

The model pipeline combines word- and character-level TF-IDF features with a machine-learning classifier. Word TF-IDF uses unigrams and bigrams; character TF-IDF uses 3–5-character sequences. This helps the model learn both meaningful words and patterns in misspelled or informal text.

Run `python train.py` to explicitly retrain and overwrite the configured cache. The API otherwise loads a compatible cache or trains on the first prediction. The default cache filename is `moodmirror_model_v6.joblib`; this version uses the independent development split for threshold selection.

### Accuracy-focused workflow

The implemented machine-learning workflow follows these steps:

1. Clean and normalize text consistently for training and inference.
2. Remove ambiguous or malformed labels where one example cannot be assigned to exactly one app category.
3. Check the class distribution because some emotions have fewer examples than others.
4. Create word and character TF-IDF features.
5. Compare a baseline model with several candidate classifiers using only the training split.
6. Use five-fold stratified cross-validation and GridSearchCV on the training split.
7. Select the model and settings with the highest macro-F1 score.
8. Use the separate development split to select the uncertainty threshold.
9. Refit the selected model on train plus development data.
10. Evaluate the final model once on the untouched test split.

### Baseline and hyperparameter tuning

The baseline is `DummyClassifier(strategy="most_frequent")`. It always predicts the most common emotion. It establishes a simple reference score; a trained model is useful only if it performs better than this baseline.

The five-fold `StratifiedKFold` procedure splits the training data into five folds, trains on four folds, validates on the remaining fold, and repeats five times. Stratification helps preserve the distribution of emotion classes in each fold. The development split is not used in cross-validation or hyperparameter search.

GridSearchCV tests these hyperparameters:

| Model | Tuned hyperparameters |
|---|---|
| Logistic Regression | `C`: 0.5, 1.0, 2.0; class weight: none or balanced |
| Decision Tree | Maximum depth: 20 or 40; minimum leaf size: 2; class weight: balanced |
| Random Forest | Maximum depth: 30; minimum leaf size: 2; class weight: balanced; 30 trees |

The search refits the winning estimator and compares candidates using macro-F1 rather than accuracy alone. Macro-F1 gives every emotion category equal influence in the final summary, making weak or minority emotion classes visible.

### Train, development, and test roles

- **Train split:** used for cross-validation and hyperparameter search; the selected model is fit on this split before threshold selection.
- **Development split:** used only to choose the uncertainty threshold, then combined with train for the final model fit.
- **Test split:** reserved for final, independent evaluation.

The development examples are held out from model selection, so the model used to choose the uncertainty threshold has not trained on them. After threshold selection, the winning configuration is refit on train plus development. The test split remains untouched until final evaluation.

### Reported evaluation metrics

During training, the code prints:

- Most-frequent baseline five-fold macro-F1.
- Cross-validation macro-F1 for each algorithm.
- Winning algorithm and hyperparameters.
- Whether the winner beat the baseline.
- Class counts for each app emotion.
- Selected uncertainty threshold.
- Test accuracy.
- Test macro-F1.
- Precision, recall, F1, and support for every emotion.
- A text and graphical test-set confusion matrix.

The test accuracy and test macro-F1 are final benchmark outputs. Because the classes are unevenly distributed, macro-F1 and per-emotion metrics are more informative than accuracy alone.

### Confusion matrix

The test-set confusion matrix is printed after test evaluation and saved as `confusion_matrix.png` in the configured data directory. Each row represents the actual emotion and each column represents the emotion predicted by the model. Entries on the diagonal are correct predictions; entries outside the diagonal show which emotions are confused with one another.

### Benchmark note

This repository keeps a reproducible training pipeline, but benchmark numbers depend on the exact dataset version, the local scikit-learn environment, and the chosen uncertainty threshold. Accuracy alone is not enough for this task because the classes are unevenly distributed. Macro-F1 is the most important summary metric here, and the project prints per-emotion precision/recall/F1 to make weaker classes visible.

These results are not a guarantee of accuracy on all real-world text, and the output scores are not calibrated probabilities.

**Reproducibility:** the default dataset URL currently uses the mutable `master` branch. For repeatable training, set `GOEMOTIONS_BASE_URL` to a URL pinned to a specific Google Research commit.

## Database

The default SQLite database file is `emotion_history.db` in the project folder. It is initialized automatically when the API starts. Set `MOODMIRROR_DB` to use another path.

| Table | Purpose |
|---|---|
| `users` | Account, guest, and PIN-profile information |
| `sessions` | Hashed authentication tokens and expiry |
| `auth_rate_limits` | Hashed account/IP keys for temporary sign-in throttling |
| `predictions` | User-associated text, emotion, score JSON, source link, and timestamp |
| `mood_checkins` | One editable mood, anxiety level, sleep quality, and note per user per UTC day |
| `game_questions` | Per-user game questions and answer state |
| `game_scores` | Game scores, streaks, rounds, and correct answers |
| `daily_emoji_tasks` | Daily emoji submissions, face color, and reward |
| `feedback` | User ratings and messages |
| `saved_links` | User-owned links with titles and timestamps |

## Requirements

- Windows 10/11
- Python 3.10 or later
- Internet access for installing packages and downloading missing dataset splits

## Setup on Windows (PowerShell)

Open PowerShell or the VS Code integrated terminal and navigate to the project folder:

```powershell
cd "C:\Users\hp\Desktop\EMOTION DETECTOR"
```

Create and activate a virtual environment:

```powershell
py -m venv venv
.\venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, you can skip activation and call the environment's Python executable directly as shown below.

Install the project dependencies:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If using the environment without activating it:

```powershell
.\venv\Scripts\python.exe -m pip install --upgrade pip
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run the application

### 1. Start the backend

In the first terminal:

```powershell
cd "C:\Users\hp\Desktop\EMOTION DETECTOR"
.\venv\Scripts\python.exe -m uvicorn backend:app --reload
```

The first prediction can take longer if a compatible cached model is not available: the backend downloads any missing dataset splits and trains the model. Keep the backend terminal open while it works.

Check the API:

- Health endpoint: <http://127.0.0.1:8000/health>
- Interactive API docs: <http://127.0.0.1:8000/docs>

The health endpoint reports whether a model is loaded in memory, whether a cache file exists, and a descriptive model state. A cache file that has not been loaded is not validated by the health check; the check does not train a model or test inference. If no compatible cache exists, training begins on the first prediction.

### 2. Start the Streamlit interface

Open a second terminal and run:

```powershell
cd "C:\Users\hp\Desktop\EMOTION DETECTOR"
.\venv\Scripts\python.exe -m streamlit run app.py
```

Streamlit prints the local URL in the terminal and usually opens it in a browser. The frontend defaults to the backend at `http://127.0.0.1:8000`.

`FRONTENED.PY` is a compatibility launcher for this same Streamlit interface; it is not a separate Tkinter app or local-model path. You can run it instead of the command above:

```powershell
.\venv\Scripts\python.exe FRONTENED.PY
```

Both launch methods use `app.py`, which sends predictions, login, history, and game requests to the FastAPI backend. Keep the backend running while using the interface.

To use a different backend URL, set `MOODMIRROR_API_URL` before starting Streamlit:

```powershell
$env:MOODMIRROR_API_URL = "http://127.0.0.1:8000"
.\venv\Scripts\python.exe -m streamlit run app.py
```

Stop either server with `Ctrl+C` in its terminal.

## Presentation

The project folder includes `EmoTech_Project_Presentation.pptx`, an editable presentation. The script used to generate it is not included in this project snapshot, so the deck can be edited in PowerPoint but not regenerated from source here.

## API overview

The API is served by `backend.py` with Uvicorn. Common routes include:

| Method | Route | Purpose |
|---|---|---|
| `GET` | `/health` | Backend/model status |
| `POST` | `/profiles/guest` | Create a guest profile |
| `POST` | `/profiles/guest/upgrade` | Add a username and password to preserve a guest profile |
| `POST` | `/profiles/create` | Create a profile |
| `POST` | `/profiles/open` | Open a profile |
| `POST` | `/auth/register` | Register username and password |
| `POST` | `/auth/login` | Authenticate |
| `GET` | `/auth/me` | Get current profile |
| `POST` | `/auth/logout` | Revoke the current session |
| `POST` | `/predict` | Predict emotion for text |
| `GET` / `DELETE` | `/history` | Read or delete the signed-in user's history |
| `GET` / `POST` | `/links` | List or save the signed-in user's titled links |
| `DELETE` | `/links/{link_id}` | Delete one of the signed-in user's saved links |
| `GET` | `/insights/trends` | Read per-emotion analysis counts for a date range |
| `GET` / `POST` | `/mood-checkin` | Read or save today's mood check-in |
| `GET` | `/mood-checkin/history` | Read mood check-ins for a date range |
| `POST` | `/game/next` | Get a game question |
| `POST` | `/game/guess` | Submit a game answer |
| `GET` | `/game/score` | Read game statistics |
| `GET` / `POST` | `/game/daily-emoji` | Read/complete the daily emoji task |
| `POST` | `/feedback` | Submit feedback |

Protected routes require the bearer token returned by authentication/profile routes. See `/docs` for request and response schemas.

The `/mood-checkin` request accepts `mood`, `anxiety` (`low`, `mild`, `moderate`, or `severe`), `sleep_quality` (`poor`, `fair`, `good`, or `excellent`), and an optional `note`. The anxiety and sleep fields default to `mild` and `good` for older clients that omit them.

Password and PIN sign-in attempts are limited per source IP and account name: five failed attempts within 15 minutes trigger a 15-minute lockout. Guest profiles last 30 days. The account page allows guests to add a username and password; expired guests can upgrade during the 12-hour grace period to retain their profile and saved data. Unupgraded profiles and their associated data are deleted after that grace period.

## Configuration

All settings are optional:

| Variable | Default | Purpose |
|---|---|---|
| `MOODMIRROR_DB` | `emotion_history.db` in project folder | SQLite database path |
| `MOODMIRROR_MODEL_PATH` | `moodmirror_model_v6.joblib` in project folder | Cached model path |
| `MOODMIRROR_DATA_DIR` | Project folder | GoEmotions TSV cache directory |
| `GOEMOTIONS_BASE_URL` | Google Research GoEmotions `master` data URL | Base URL for TSV split files |
| `UNCERTAIN_THRESHOLD` | `0.35` | Minimum leading probability before low-confidence fallback |
| `CORS_ORIGINS` | Empty | Comma-separated allowed frontend origins |

The model cache uses the v3 label set, which includes `uncertain`. Older model caches with a different label set will not be reused.

## Troubleshooting

- **Browser says the API cannot be reached:** Confirm the backend terminal is still running and visit `/health`.
- **Prediction returns a model-unavailable error:** Check the backend terminal for dataset download/training errors; try again after fixing the reported issue.
- **Streamlit cannot contact the API:** Start the backend first and check `MOODMIRROR_API_URL`.
- **PowerShell blocks virtual-environment activation:** Skip activation and use `.\venv\Scripts\python.exe` for commands.
- **The initial model setup is slow:** A dataset download or model training may be happening. Check the backend terminal before stopping it.

## Privacy and responsible use

Prediction text is saved to the local database for the signed-in user's history. Do not enter sensitive personal information into a demo deployment. The emotion output is a machine-learning estimate, not a mental-health diagnosis or a definitive statement about a person. Its scores are not calibrated probabilities. Dashboard check-ins and trends reflect users' self-reported moods; they are not wellness scores or clinical assessments.

Saved links are checked only for a basic HTTP or HTTPS URL format. InnerEcho does not fetch, scan, verify, or endorse destinations; open only links you trust. Date of birth is no longer collected because it is not used by the app. Existing databases may retain the legacy column, but the application no longer reads or writes it.
