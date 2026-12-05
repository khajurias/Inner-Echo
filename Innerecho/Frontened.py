"""InnerEcho: a small, personal space for emotion reflection."""

import io
import os
import hashlib
from datetime import date
from html import escape

import altair as alt
import pandas as pd
import requests
import streamlit as st


st.set_page_config(
    page_title="InnerEcho · a little room to understand",
    page_icon="🎭",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_URL = os.getenv("MOODMIRROR_API_URL", "http://127.0.0.1:8000").rstrip("/")
EMOTIONS = ["joy", "sadness", "anger", "fear", "love", "surprise", "neutral", "uncertain"]
EMOTION_COLORS = {
    "joy": "#efb8c8",
    "sadness": "#8eb5c9",
    "anger": "#f29a8b",
    "fear": "#9fb0d7",
    "love": "#78bea7",
    "surprise": "#b8a1d6",
    "neutral": "#a9bdc8",
    "uncertain": "#d2c194",
}
EMOJIS = {
    "joy": "☀️",
    "sadness": "🌧️",
    "anger": "🔥",
    "fear": "🌙",
    "love": "💙",
    "surprise": "✨",
    "neutral": "☁️",
    "uncertain": "🫧",
    }
EMOTION_THEMES = {
    "joy": {
        "background": "#fffaf0",
        "glow": "rgba(232, 180, 76, .20)",
        "sidebar": "#fff3dc",
        "accent": "#9a702e",
        "hover": "#7f5c25",
    },
    "sadness": {
        "background": "#f2f7fc",
        "glow": "rgba(111, 159, 197, .20)",
        "sidebar": "#e8f1fa",
        "accent": "#4f789a",
        "hover": "#3d617f",
    },
    "anger": {
        "background": "#fff5f1",
        "glow": "rgba(211, 117, 91, .17)",
        "sidebar": "#f9eae5",
        "accent": "#a75e49",
        "hover": "#884a39",
    },
    "fear": {
        "background": "#f6f4fb",
        "glow": "rgba(142, 128, 183, .18)",
        "sidebar": "#eeebf6",
        "accent": "#71658f",
        "hover": "#5a5074",
    },
    "love": {
        "background": "#f2f9f6",
        "glow": "rgba(104, 169, 145, .18)",
        "sidebar": "#e7f2ed",
        "accent": "#4e806d",
        "hover": "#3d6757",
    },
    "surprise": {
        "background": "#fff5fb",
        "glow": "rgba(205, 128, 177, .18)",
        "sidebar": "#f7eaf3",
        "accent": "#9a6487",
        "hover": "#7c4f6d",
    },
    "neutral": {
        "background": "#f4f7f8",
        "glow": "rgba(135, 164, 176, .16)",
        "sidebar": "#eaf0f2",
        "accent": "#5c7d8a",
        "hover": "#496570",
    },
    "uncertain": {
        "background": "#f8f6f1",
        "glow": "rgba(173, 148, 106, .16)",
        "sidebar": "#f1ede4",
        "accent": "#88744f",
        "hover": "#6d5d40",
    },
}
FACE_COLORS = ["#f3cf9b", "#eab5a7", "#c5d6bd", "#c3d4e2", "#d5c6dc", "#e5d9b9"]
FACE_EYES = ["• •", "◡ ◡", "✧ ✧", "– –"]
FACE_MOUTHS = ["ᴗ", "﹏", "o", "‿"]
FACE_ACCESSORIES = ["none", "tiny star", "leaf", "cap"]
PAGES = [
    "Dashboard",
    "Emotion Detector",
    "History",
    "Saved Links",
    "Feedback",
    "Games",
]
class APIError(Exception):
    def __init__(self, message, status_code=None):
        super().__init__(message)
        self.status_code = status_code


def api_request(method, path, token=None, payload=None, params=None):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    try:
        response = requests.request(
            method,
            f"{API_URL}{path}",
            headers=headers,
            json=payload,
            params=params,
            timeout=300 if path == "/predict" else 15,
        )
    except requests.Timeout as error:
        message = (
            "The analysis took too long. If this is the first analysis, the model may "
            "still be training; wait a moment and try again."
            if path == "/predict"
            else "InnerEcho did not respond in time. Please try again."
        )
        raise APIError(
            message
        ) from error
    except requests.RequestException as error:
        raise APIError(
            "I can't reach the InnerEcho service right now. Check that the backend is running."
        ) from error
    try:
        data = response.json()
    except ValueError:
        data = {}
    if not response.ok:
        raise APIError(str(data.get("detail", "That didn't work. Please try again.")), response.status_code)
    return data


@st.cache_resource(show_spinner=False)
def load_speech_model():
    from faster_whisper import WhisperModel

    return WhisperModel("tiny", device="cpu", compute_type="int8")


def transcribe_audio(audio_bytes):
    model = load_speech_model()
    segments, _ = model.transcribe(
        io.BytesIO(audio_bytes),
        beam_size=3,
        vad_filter=True,
    )
    return " ".join(segment.text.strip() for segment in segments).strip()


def reset_session():
    for key, value in (
        ("access_token", None),
        ("username", None),
        ("is_guest", False),
        ("page", "Dashboard"),
        ("last_prediction", None),
        ("prediction_text", ""),
        ("recording_hash", ""),
        ("game_question", None),
        ("game_feedback", None),
        ("game_feedback_effect_shown", False),
        ("emoji_reward_pending", False),
        ("show_add_link_form", False),
    ):
        st.session_state[key] = value


def sign_in(data):
    st.session_state.access_token = data["access_token"]
    st.session_state.username = data["username"]
    st.session_state.is_guest = bool(data.get("is_guest", False))
    st.session_state.page = "Dashboard"
    st.session_state.last_prediction = None
    st.session_state.prediction_text = ""
    st.session_state.recording_hash = ""
    st.session_state.game_question = None
    st.session_state.game_feedback = None
    st.session_state.game_feedback_effect_shown = False
    st.session_state.emoji_reward_pending = False
    st.session_state.show_add_link_form = False


def render_guest_upgrade_form():
    with st.form("guest_upgrade_form"):
        username = st.text_input("Choose a username", max_chars=32)
        password = st.text_input("Create a password", type="password", max_chars=256)
        confirm_password = st.text_input(
            "Confirm password", type="password", max_chars=256
        )
        submitted = st.form_submit_button("Keep my profile", type="primary")
    if not submitted:
        return
    if password != confirm_password:
        st.warning("Those passwords do not match.")
        return
    try:
        data = api_request(
            "POST",
            "/profiles/guest/upgrade",
            token=st.session_state.access_token,
            payload={"username": username.strip(), "password": password},
        )
    except APIError as error:
        api_error_message(error)
    else:
        sign_in(data)
        st.success("Your profile is now password-protected.")
        st.rerun()


def brand():
    st.markdown(
        """
        <div class="masthead">
          <div class="brand-stamp">i<span>e</span></div>
          <div>
            <div class="brand-title">InnerEcho</div>
            <div class="brand-subtitle">a little room to notice how you feel</div>
          </div>
          <div class="masthead-note">made for the in-between moments</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_title(eyebrow, title, description):
    st.markdown(
        f'<div class="eyebrow">{eyebrow}</div><div class="section-title">{title}</div>',
        unsafe_allow_html=True,
    )
    st.write(description)


def api_error_message(error):
    st.error(str(error))


def emotion_label(emotion):
    return f"{EMOJIS.get(emotion, '🫧')} {emotion.title()}"




def emotion_face_html(emotion, size=150, include_label=True):
    emotion = (emotion or "neutral").lower()
    theme = EMOTION_THEMES.get(emotion, EMOTION_THEMES["neutral"])
    face_color = {
        "joy": "#f4d087",
        "sadness": "#b9d7ee",
        "anger": "#f3b39c",
        "fear": "#d7d0ef",
        "love": "#bfe3d7",
        "surprise": "#efc4db",
        "neutral": "#dfe7eb",
        "uncertain": "#e5d9b6",
    }.get(emotion, "#dfe7eb")
    eyes = {
        "joy": "◕ ◕",
        "sadness": "◡ ◡",
        "anger": "× ×",
        "fear": "• •",
        "love": "♥ ♥",
        "surprise": "◉ ◉",
        "neutral": "– –",
        "uncertain": "◌ ◌",
    }.get(emotion, "– –")
    mouth = {
        "joy": "◠",
        "sadness": "﹏",
        "anger": "╱╲",
        "fear": "o",
        "love": "♥",
        "surprise": "o",
        "neutral": "ᴗ",
        "uncertain": "~",
    }.get(emotion, "ᴗ")
    sparkle = "✦" if emotion in {"joy", "surprise", "love"} else ""
    label = f'<div class="emotion-face-label">{emotion_label(emotion)}</div>' if include_label else ""
    return f'''
    <div class="emotion-face-wrap">
      <div class="emotion-face" style="width:{size}px; height:{size}px; background:linear-gradient(180deg,{face_color}, #f7f7f7); border-color:{theme['accent']}; box-shadow:0 18px 40px {theme['glow']};">
        <div class="emotion-face-shine"></div>
        <div class="emotion-face-sparkle">{sparkle}</div>
        <div class="emotion-face-eyes">{eyes}</div>
        <div class="emotion-face-mouth">{mouth}</div>
      </div>
      {label}
    </div>
    '''


EMOTION_REVIEWS = {
    "joy": "The language sounds bright and positive. There appears to be happiness, satisfaction, or excitement in the expression.",
    "sadness": "The language carries a low or heavy tone. It may reflect disappointment, grief, loneliness, or sadness.",
    "anger": "The tone sounds intense and frustrated. The expression may communicate annoyance, unfairness, or anger.",
    "fear": "The language sounds worried or uneasy. It may show concern, tension, anxiety, or a fear of what could happen.",
    "love": "The tone feels warm and caring. It suggests appreciation, affection, attachment, or gratitude.",
    "surprise": "The language reflects an unexpected feeling or event. The expression sounds surprised, curious, or amazed.",
    "neutral": "The language appears mostly factual or emotionally balanced, without a strongly positive or negative tone.",
    "uncertain": "The language is unclear or emotionally mixed. The result should be treated as uncertain rather than a definite feeling.",
}


def emotion_review(emotion):
    return EMOTION_REVIEWS.get(emotion, EMOTION_REVIEWS["uncertain"])


COMFORT_SUGGESTIONS = {
    "sadness": [
        "You seem to be feeling sad. Take a moment to check in with yourself.",
        "Consider reaching out to someone you trust for a little support.",
    ],
    "anger": [
        "You seem to be feeling angry. Try taking a slow, deep breath.",
        "If you can, step away for a moment and give yourself time to settle.",
    ],
    "fear": [
        "You seem to be feeling worried. Take a slow breath and notice what is around you.",
        "Focus on one small thing you can do right now.",
    ],
    "uncertain": [
        "Your feelings may be mixed. Pause and notice what you need right now.",
        "Try putting what you are feeling into a few words.",
    ],
}


def comfort_suggestions(emotion):
    return COMFORT_SUGGESTIONS.get(emotion, [])


for key, value in (
    ("access_token", None),
    ("username", None),
    ("is_guest", False),
    ("page", "Dashboard"),
    ("last_prediction", None),
    ("prediction_text", ""),
    ("recording_hash", ""),
    ("game_question", None),
    ("game_feedback", None),
    ("game_feedback_effect_shown", False),
    ("emoji_reward_pending", False),
    ("show_add_link_form", False),
    ("auth_mode", "welcome"),
):
    if key not in st.session_state:
        st.session_state[key] = value
if st.session_state.page not in PAGES:
    st.session_state.page = "Dashboard"

last_prediction = st.session_state.last_prediction
active_emotion = (
    last_prediction.get("emotion")
    if isinstance(last_prediction, dict)
    else None
)
emotion_theme = EMOTION_THEMES.get(
    active_emotion,
    {
        "background": "#f4f6f7",
        "glow": "rgba(186,207,222,.24)",
        "sidebar": "#e8f0f7",
        "accent": "#587d9e",
        "hover": "#426782",
    },
)

st.markdown(
    """
    <style>
    :root {
      --navy: #35305f;
      --navy-deep: #25233f;
      --navy-soft: #514b82;
      --gold: #9b8ec4;
      --gold-light: #d8d0ef;
      --paper: #f7f6fb;
      --surface: #ffffff;
      --ink: #2f3150;
      --muted: #77778d;
      --line: #e4e1ef;
    }
    html, body, [class*="css"] { font-family: 'Segoe UI', Arial, sans-serif; }
    :root { color-scheme: light; }
    [data-testid="stAppViewContainer"], [data-testid="stMain"] {
      background: radial-gradient(circle at 85% 5%, rgba(155,142,196,.14), transparent 23rem),
                  linear-gradient(135deg, #f8f7fc 0%, #f1eff8 100%) !important;
      color: var(--ink);
    }
    [data-testid="stAppViewContainer"] { overflow-x: hidden; }
    /* Compact, centred content: no browser zoom needed on a typical laptop. */
    .block-container {
      width: 100%; max-width: 1180px !important;
      padding: 4rem 2rem 2rem !important;
      margin-left: auto; margin-right: auto;
      animation: fade-in .28s ease-out;
    }
    @keyframes fade-in { from {opacity:0; transform:translateY(4px)} to {opacity:1; transform:translateY(0)} }
    [data-testid="stVerticalBlock"] { gap: .75rem; }
    [data-testid="stSidebar"] {
      background: linear-gradient(180deg, var(--navy-deep), var(--navy)) !important;
      border-right: 1px solid rgba(155,142,196,.35);
      box-shadow: 8px 0 28px rgba(13,29,48,.12);
    }
    [data-testid="stSidebar"] [data-testid="stSidebarContent"] { padding: 1rem .75rem 1.4rem; }
    [data-testid="stSidebar"] [data-testid="stMarkdown"] h1 {
      color: #fff !important; font: 800 21px 'Segoe UI',sans-serif;
      letter-spacing: 1.5px; text-transform: uppercase;
    }
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"],
    [data-testid="stSidebar"] .stCaption { color: #c2cbd4 !important; }
    [data-testid="stSidebar"] [data-testid="stRadio"] > div { gap: 6px; }
    [data-testid="stSidebar"] [data-testid="stRadio"] label {
      min-height: 40px; display:flex; align-items:center; padding: 7px 10px;
      border: 1px solid transparent; border-left: 3px solid transparent;
      border-radius: 8px; color: #d5dce4 !important; font-weight: 650;
      background: transparent; transition: .15s ease;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label > div:first-child { display:none; }
    [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
      color:#fff !important; background:rgba(255,255,255,.08) !important;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
      color:#fff !important; border-color:rgba(155,142,196,.38);
      border-left-color:var(--gold); background:rgba(155,142,196,.16) !important;
    }
    h1,h2,h3,h4 { color:var(--navy) !important; }
    p, li { color:#405367; }
    [data-testid="stCaptionContainer"], .stCaption { color:var(--muted) !important; }
    .masthead {
      display:flex; align-items:center; gap:12px; padding:4px 0 13px;
      border-bottom:1px solid var(--line); margin-bottom:18px;
    }
    .brand-stamp {
      width:42px; height:42px; display:grid; place-items:center;
      border:1.5px solid var(--gold); border-radius:50%; color:var(--navy);
      background:#fff; font:600 21px Georgia,serif; box-shadow:0 4px 12px rgba(20,40,63,.08);
    }
    .brand-stamp span { color:var(--gold); font-style:italic; }
    .brand-title { color:var(--navy) !important; font:700 25px Georgia,serif; letter-spacing:-.4px; }
    .brand-subtitle { color:var(--muted) !important; font-size:12px; margin-top:-2px; }
    .masthead-note { margin-left:auto; color:#8793a0 !important; font:10px Consolas,monospace; letter-spacing:.3px; }
    .landing-hero {
      padding:clamp(2rem, 6vw, 5rem) 1rem 3.5rem;
      margin:0 calc((100% - min(100%, 1180px))/2);
      text-align:center;
      background:#faf8f4;
      border-bottom:1px solid #e8e2d9;
    }
    .landing-hero-inner { max-width:790px; margin:0 auto; }
    .landing-kicker { color:#8a7760; font:700 10px Consolas,monospace; letter-spacing:1.6px; }
    .landing-title {
      max-width:760px; margin:16px auto;
      color:#191817 !important; font:800 clamp(2.4rem, 6vw, 4.3rem)/1.06 'Segoe UI',Arial,sans-serif;
      letter-spacing:-2.5px;
    }
    .landing-copy { max-width:590px; margin:0 auto; color:#756f68 !important; font-size:1.08rem; line-height:1.7; }
    .landing-note { margin-top:14px; color:#9a9187 !important; font:10px Consolas,monospace; letter-spacing:1px; }
    .landing-features { display:grid; grid-template-columns:repeat(3, minmax(0, 1fr)); gap:14px; padding:2.5rem 0 1.5rem; }
    .landing-feature {
      height:100%; min-height:138px; padding:20px; border:1px solid var(--line);
      border-radius:12px; background:#fff; box-shadow:0 6px 18px rgba(20,40,63,.04);
    }
    .landing-feature-number { color:#c65c4c; font:700 10px Consolas,monospace; letter-spacing:1px; }
    .landing-feature-title { margin:10px 0 5px; color:var(--navy); font-size:17px; font-weight:750; }
    .landing-feature-copy { color:var(--muted); font-size:13px; line-height:1.55; }
    .eyebrow { color:#98763f !important; font:700 10px Consolas,monospace; letter-spacing:1.5px; margin:3px 0 5px; }
    .section-title { color:var(--navy) !important; font:700 29px Georgia,serif; letter-spacing:-.6px; line-height:1.15; }
    [data-testid="stMetric"] {
      background:#fff !important; border:1px solid var(--line) !important;
      border-top:3px solid var(--gold) !important; border-radius:10px !important;
      box-shadow:0 5px 16px rgba(20,40,63,.05); padding:.7rem .85rem !important;
    }
    [data-testid="stMetricLabel"] { color:var(--muted) !important; }
    [data-testid="stMetricValue"], [data-testid="stMetricDelta"] { color:var(--navy) !important; }
    [data-testid="stForm"], .tracker-card {
      background:#fff !important; border:1px solid var(--line) !important;
      border-radius:12px !important; padding:1rem !important;
      box-shadow:0 7px 20px rgba(20,40,63,.045);
    }
    .stButton > button, [data-testid="stFormSubmitButton"] > button {
      min-height:38px; border:1px solid var(--navy) !important;
      border-radius:8px !important; background:var(--navy) !important;
      color:#fff !important; font-weight:650; padding:.42rem .85rem;
      transition:background .15s ease, transform .15s ease;
    }
    .stButton > button p, [data-testid="stFormSubmitButton"] > button p {
      color:#fff !important;
    }
    .stButton > button:hover, [data-testid="stFormSubmitButton"] > button:hover {
      background:var(--navy-soft) !important; border-color:var(--gold) !important;
      color:#fff !important; transform:translateY(-1px);
    }
    .stButton > button:focus, [data-testid="stFormSubmitButton"] > button:focus {
      box-shadow:0 0 0 .2rem rgba(155,142,196,.28) !important;
    }
    [data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] p, label { color:#405367 !important; }
    div[data-baseweb="input"] > div, div[data-baseweb="textarea"] > div,
    div[data-baseweb="select"] > div {
      background:#fff !important; border:1px solid #cbd4dd !important;
      border-radius:7px !important; color:var(--ink) !important;
    }
    input, textarea { color:var(--ink) !important; }
    [data-testid="stRadio"] label, [data-testid="stCheckbox"] label {
      color:#405367 !important;
    }
    [data-testid="stTabs"] [role="tablist"] {
      gap:5px; padding:4px; background:#e9edf1; border:1px solid var(--line); border-radius:9px;
    }
    [data-testid="stTabs"] button[role="tab"] { color:#53677a; border-radius:6px; }
    [data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
      color:var(--navy) !important; background:#fff !important;
      border:1px solid #d8dee5; box-shadow:0 1px 3px rgba(20,40,63,.08);
    }
    .hand-note { background:#fff !important; border:1px solid var(--line); border-left:4px solid var(--gold); border-radius:8px; padding:14px 17px; color:#405367; }
    .result-slip { background:#fff !important; border-left:4px solid var(--gold); border-radius:8px; padding:15px 18px; color:#405367; line-height:1.6; box-shadow:0 5px 16px rgba(20,40,63,.05); }
    .tracker-card { height:100%; min-height:125px; padding:14px 16px !important; }
    .tracker-card-title { font-size:13px; font-weight:800; color:var(--navy); margin-bottom:8px; }
    .tracker-card-subtitle { font-size:11px; color:var(--muted); margin-bottom:12px; }
    .tracker-card a, .reflection-row a {
      text-decoration:none; color:#514b82 !important; border-bottom:1px solid rgba(81,75,130,.25);
    }
    .tracker-card a:hover, .reflection-row a:hover { border-bottom-color:#514b82; }
    .mood-legend { display:flex; gap:12px; flex-wrap:wrap; margin-top:10px; }
    .mood-chip { min-width:48px; text-align:center; color:#607184; font-size:11px; }
    .mood-chip-dot { width:44px; height:44px; border-radius:50%; display:grid; place-items:center; margin:0 auto 5px; background:#f0f3f6; border:1px solid #e1e6eb; font-size:21px; }
    .reflection-row { border-bottom:1px solid #edf0f3; padding:12px 0; }
    .reflection-row:last-child { border-bottom:0; }
    .custom-face { position:relative; width:124px; height:124px; border:3px solid #fff; border-radius:48% 52% 45% 55%; display:grid; place-items:center; font-size:58px; margin:8px auto 14px; box-shadow:0 8px 22px rgba(20,40,63,.12); transition:transform .18s ease, box-shadow .18s ease; }
    .custom-face:hover { transform:rotate(5deg) scale(1.06); box-shadow:0 14px 28px rgba(20,40,63,.18); }
    .emotion-face-wrap { display:flex; flex-direction:column; align-items:center; gap:8px; margin:.5rem auto 1rem; }
    .emotion-face { position:relative; display:grid; place-items:center; border:3px solid var(--gold); border-radius:48% 52% 45% 55%; transform:rotate(-3deg); overflow:hidden; transition:transform .2s ease; }
    .emotion-face:hover { transform:rotate(0) scale(1.02); }
    .emotion-face-shine { position:absolute; inset:10% 18% auto auto; width:24%; height:24%; border-radius:50%; background:rgba(255,255,255,.44); filter:blur(4px); }
    .emotion-face-sparkle { position:absolute; top:12%; right:16%; font-size:18px; color:#fff8d8; }
    .emotion-face-eyes { font-size:1.6rem; letter-spacing:.15rem; color:#20364c; margin-top:12px; }
    .emotion-face-mouth { font-size:2.2rem; line-height:1; color:#20364c; margin-top:4px; }
    .emotion-face-label { font-weight:700; color:var(--navy); }
    [data-testid="stProgress"] > div > div { background:linear-gradient(90deg,var(--navy),var(--gold)) !important; }
    div[data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:9px; overflow:hidden; background:#fff; }
    hr { border-color:var(--line) !important; }
    .footer-note { border-top:1px solid var(--line); margin-top:2rem; padding-top:12px; color:#8995a1; font:10px Consolas,monospace; letter-spacing:.35px; }
    .auth-topbar { max-width:1180px; margin:0 auto 1rem; padding:10px 0 14px; border-bottom:1px solid #e8e2d9; }
    .auth-brand { color:#191817 !important; font:800 13px Consolas,monospace; letter-spacing:1.5px; }
    .auth-hero { padding:clamp(2rem,7vw,5.5rem) 1rem 3.8rem; margin:0 calc((100% - min(100%, 1180px))/2); text-align:center; background:#faf8f4; border-bottom:1px solid #e8e2d9; }
    .auth-hero-inner { max-width:800px; margin:0 auto; }
    .auth-hero h1 { max-width:750px; margin:16px auto; color:#191817 !important; font:800 clamp(2.2rem,6vw,4rem)/1.07 'Segoe UI',Arial,sans-serif; letter-spacing:-2px; }
    .auth-hero p { max-width:590px; margin:0 auto 20px; color:#756f68 !important; font-size:1.05rem; line-height:1.7; }
    .auth-small-note { color:#9a9187 !important; font:10px Consolas,monospace; letter-spacing:1px; }
    .quick-action { min-height:120px; padding:18px; border:1px solid var(--line); border-radius:12px; background:#fff; }
    .personal-wellness {
      background:#f7f9fc; border:1px solid #dfe6ef; border-radius:14px;
      padding:16px 18px 18px; margin:14px 0;
    }
    .personal-wellness-title { color:#344968; font-size:18px; font-weight:800; margin-bottom:2px; }
    .personal-wellness-subtitle { color:#8794a3; font-size:12px; margin-bottom:12px; }
    .wellness-tabs { display:flex; gap:18px; border-bottom:1px solid #dfe6ef; margin-bottom:14px; }
    .wellness-tab { color:#7d8998; font-size:12px; font-weight:700; padding:9px 2px 10px; }
    .wellness-tab.active { color:#526d91; border-bottom:3px solid #90acd0; }
    .wellness-checkin, .wellness-reflection { background:#fff; border:1px solid #dee6ef; border-radius:12px; box-shadow:0 6px 18px rgba(70,92,118,.06); }
    .wellness-checkin { padding:14px 16px 10px; }
    .wellness-reflection { text-align:center; padding:14px; min-height:250px; }
    .wellness-card-title { color:#344968; font-size:15px; font-weight:800; }
    .wellness-card-subtitle { color:#8995a3; font-size:11px; margin:3px 0 12px; }
    .reflection-mood-emoji { font-size:42px; margin:26px 0 8px; }
    .reflection-mood-label { color:#526d91; font-size:17px; font-weight:800; }
    .reflection-disclaimer { color:#8995a3; font-size:10px; line-height:1.5; margin:10px 0 0; }
    @media (max-width: 720px) {
      .block-container { max-width:100% !important; padding:4rem 1rem 2rem !important; }
      .masthead-note { display:none; }
      .landing-title { letter-spacing:-1.5px; }
      .landing-features { grid-template-columns:1fr; }
      .section-title { font-size:26px; }
      .auth-hero h1 { letter-spacing:-1.5px; }
    }
    @media (max-width: 640px) {
      .block-container { padding:4rem .75rem 1.5rem !important; }
      .brand-title { font-size:22px; }
      .section-title { font-size:24px; }
      .auth-hero { padding:2rem .75rem; }
      [data-testid="stMetric"] { padding:.6rem !important; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    f"""
    <style>
    :root {{
      --active-emotion: {emotion_theme["accent"]};
      --active-emotion-hover: {emotion_theme["hover"]};
    }}
    [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
      background:
        radial-gradient(circle at 85% 8%, {emotion_theme["glow"]}, transparent 26rem),
        linear-gradient(135deg, {emotion_theme["background"]} 0%, #f8f7fc 100%) !important;
    }}
    .brand-stamp, .emotion-face, .result-slip {{
      border-color: var(--active-emotion) !important;
    }}
    .eyebrow, .tracker-card-title, .emotion-face-label {{
      color: var(--active-emotion) !important;
    }}
    [data-testid="stProgress"] > div > div {{
      background: linear-gradient(90deg, var(--active-emotion), var(--active-emotion-hover)) !important;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)



if not st.session_state.access_token:
    st.markdown(
        """
        <style>
        [data-testid="stSidebar"] { display:none; }
        :root {
          --navy:#466e5b;
          --navy-deep:#304b3d;
          --navy-soft:#5e8066;
          --gold:#88ad7f;
          --gold-light:#dbe8cf;
          --paper:#f4f8f2;
          --ink:#36473c;
          --muted:#758477;
          --line:#dce7dc;
        }
        [data-testid="stAppViewContainer"], [data-testid="stMain"] {
          background:linear-gradient(135deg,#f7faf4 0%,#edf4ec 100%) !important;
        }
        .auth-topbar { border-color:#dce7dc; }
        .auth-brand, .auth-hero h1 { color:#466e5b !important; }
        .auth-hero { background:#f4f7ed; border-color:#dce7dc; }
        .auth-hero p { color:#6e7c6f !important; }
        .landing-kicker { color:#7b916d !important; }
        .auth-small-note { color:#82927f !important; }
        div[data-baseweb="input"] > div, div[data-baseweb="textarea"] > div {
          border-color:#bfd2bd !important;
        }
        .stButton > button:focus, [data-testid="stFormSubmitButton"] > button:focus {
          box-shadow:0 0 0 .2rem rgba(136,173,127,.28) !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    top_brand, top_signin, top_start = st.columns([6, 1, 1])
    with top_brand:
        st.markdown(
            '<div class="auth-topbar"><span class="auth-brand">IE &nbsp; INNERECHO</span></div>',
            unsafe_allow_html=True,
        )
    with top_signin:
        if st.button("SIGN IN", key="auth_nav_signin", width="stretch"):
            st.session_state.auth_mode = "signin"
            st.rerun()
    with top_start:
        if st.button("GET STARTED", key="auth_nav_signup", type="primary", width="stretch"):
            st.session_state.auth_mode = "signup"
            st.rerun()

    auth_mode = st.session_state.auth_mode
    auth_notice = st.session_state.pop("auth_notice", None)
    if auth_notice:
        st.info(auth_notice)

    if auth_mode == "welcome":
        st.markdown(
            """
            <section class="auth-hero">
              <div class="auth-hero-inner">
                <div class="landing-kicker">A QUIET SPACE TO CHECK IN</div>
                <h1>A little room to understand what you're feeling.</h1>
                <p>Notice the messy middle, keep your reflections private, and take things at your own pace.</p>
                <div class="auth-small-note">PRIVATE REFLECTIONS · GENTLE INSIGHTS · YOUR OWN PACE</div>
              </div>
            </section>
            """,
            unsafe_allow_html=True,
        )
        _, start_col, guest_col, _ = st.columns([1, 1, 1, 1])
        with start_col:
            if st.button("CREATE AN ACCOUNT", type="primary", width="stretch"):
                st.session_state.auth_mode = "signup"
                st.rerun()
        with guest_col:
            if st.button("TRY AS GUEST", width="stretch"):
                try:
                    sign_in(api_request("POST", "/profiles/guest"))
                    st.rerun()
                except APIError as error:
                    api_error_message(error)
        st.markdown(
            """
            <div class="landing-features">
              <div class="landing-feature"><div class="landing-feature-number">01 / NOTICE</div>
                <div class="landing-feature-title">Name the feeling</div>
                <div class="landing-feature-copy">Explore the emotional tone of a thought or voice note.</div></div>
              <div class="landing-feature"><div class="landing-feature-number">02 / KEEP</div>
                <div class="landing-feature-title">Save what matters</div>
                <div class="landing-feature-copy">Keep reflections and useful links together in your space.</div></div>
              <div class="landing-feature"><div class="landing-feature-number">03 / PLAY</div>
                <div class="landing-feature-title">Learn through play</div>
                <div class="landing-feature-copy">Try quick emotion games and make a little mood character.</div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        form_title = "Welcome back" if auth_mode == "signin" else "Make this space yours"
        form_caption = (
            "Sign in to return to your private reflections."
            if auth_mode == "signin"
            else "Create an account to save your reflections and links."
        )
        st.markdown(
            f'<section class="auth-hero"><div class="auth-hero-inner">'
            f'<div class="landing-kicker">INNERECHO</div><h1>{form_title}</h1>'
            f'<p>{form_caption}</p></div></section>',
            unsafe_allow_html=True,
        )
        _, form_col, _ = st.columns([1, 1.4, 1])
        with form_col:
            with st.container(border=True):
                with st.form(f"{auth_mode}_form"):
                    username = st.text_input("Username", max_chars=32)
                    password = st.text_input("Password", type="password", max_chars=256)
                    confirm_password = ""
                    if auth_mode == "signup":
                        confirm_password = st.text_input(
                            "Confirm password", type="password", max_chars=256
                        )
                    submitted = st.form_submit_button(
                        "Sign in" if auth_mode == "signin" else "Create account",
                        type="primary",
                        width="stretch",
                    )
            if submitted:
                if auth_mode == "signup" and password != confirm_password:
                    st.warning("Those passwords do not match.")
                else:
                    try:
                        auth_data = api_request(
                            "POST",
                            "/auth/login" if auth_mode == "signin" else "/auth/register",
                            payload={"username": username.strip(), "password": password},
                        )
                        sign_in(auth_data)
                        st.rerun()
                    except APIError as error:
                        api_error_message(error)
        if st.button("← Back to welcome"):
            st.session_state.auth_mode = "welcome"
            st.rerun()
    st.stop()


user = None
try:
    user = api_request("GET", "/auth/me", token=st.session_state.access_token)
except APIError as error:
    if error.status_code == 403 and st.session_state.is_guest:
        st.error(error.message)
        st.markdown(
            "Choose a username and password to keep this profile and its saved data."
        )
        render_guest_upgrade_form()
        st.stop()
    reset_session()
    if error.status_code == 401:
        st.session_state.auth_mode = "signin"
        st.session_state.auth_notice = "Your session expired. Sign in again to continue."
        st.rerun()
    else:
        api_error_message(error)
        st.stop()
if user is None:
    st.stop()

brand()
notice = st.session_state.pop("notice", None)
if notice:
    st.info(notice)

st.sidebar.markdown("# InnerEcho")
st.sidebar.caption("YOUR SPACE")
st.sidebar.caption(f"Signed in as {user['display_name']}")
nav_pages = PAGES + (["Account"] if user["is_guest"] else [])
if user["is_guest"]:
    expires_on = (user.get("guest_expires_at") or "")[:10]
    st.sidebar.warning(
        f"Guest access ends {expires_on}. Set a password to keep this profile."
    )
selected_page = st.sidebar.radio(
    "Navigation",
    nav_pages,
    index=nav_pages.index(st.session_state.page),
    label_visibility="collapsed",
)
st.session_state.page = selected_page
st.sidebar.divider()
st.sidebar.caption("A quiet place to reflect.")
if st.sidebar.button("Sign out", width="stretch"):
    try:
        api_request("POST", "/auth/logout", token=st.session_state.access_token)
    except APIError as error:
        api_error_message(error)
    else:
        reset_session()
        st.rerun()

active_page = st.session_state.page
if active_page == "Games":
    active_page = st.radio(
        "Choose a game",
        ["Emotion game", "Emoji maker"],
        horizontal=True,
        key="games_section",
    )

if active_page == "Dashboard":
    try:
        history = api_request("GET", "/history", token=st.session_state.access_token)
        mood_today = api_request(
            "GET", "/mood-checkin", token=st.session_state.access_token
        )
        mood_history = api_request(
            "GET",
            "/mood-checkin/history",
            token=st.session_state.access_token,
            params={"days": 7},
        )
    except APIError as error:
        api_error_message(error)
    else:
        today_checkin = mood_today["checkin"]
        current_mood = today_checkin["mood"] if today_checkin else "neutral"

        st.markdown(
            '<div class="personal-wellness">'
            '<div class="personal-wellness-title">Personal Reflection</div>'
            '<div class="personal-wellness-subtitle">Record your check-in and notice patterns over time</div>'
            '<div class="wellness-tabs">'
            '<span class="wellness-tab active">⊙ Check-in</span>'
            '<span class="wellness-tab">≋ Mood journal</span>'
            '<span class="wellness-tab">◉ Meditation</span>'
            '<span class="wellness-tab">♡ Insights</span>'
            '</div>',
            unsafe_allow_html=True,
        )

        checkin_col, reflection_col = st.columns([1.7, .58], gap="medium")
        with checkin_col:
            st.markdown(
                '<div class="wellness-checkin"><div class="wellness-card-title">Daily Mood Check-in</div>'
                '<div class="wellness-card-subtitle">How are you feeling today? These prompts are for reflection, not assessment.</div></div>',
                unsafe_allow_html=True,
            )
            with st.form("dashboard_mood_checkin_form"):
                mood_labels = ["Very low", "Low", "Neutral", "Good", "Excellent"]
                if current_mood in ("joy", "love"):
                    mood_value = "Excellent"
                elif current_mood in ("surprise", "uncertain"):
                    mood_value = "Good"
                elif current_mood in ("sadness", "anger", "fear"):
                    mood_value = "Low"
                else:
                    mood_value = "Neutral"
                mood_choice = st.select_slider(
                    "Mood",
                    mood_labels,
                    value=mood_value,
                )
                mood_by_choice = {
                    "Very low": "sadness",
                    "Low": "fear",
                    "Neutral": "neutral",
                    "Good": "surprise",
                    "Excellent": "joy",
                }
                checkin_mood = mood_by_choice[mood_choice]
                anxiety_options = ["Low", "Mild", "Moderate", "Severe"]
                anxiety_choice = st.select_slider(
                    "Anxiety Level",
                    anxiety_options,
                    value=(today_checkin.get("anxiety", "mild").title() if today_checkin else "Mild"),
                )
                sleep_options = ["Poor", "Fair", "Good", "Excellent"]
                sleep_choice = st.select_slider(
                    "Sleep Quality",
                    sleep_options,
                    value=(
                        today_checkin.get("sleep_quality", "good").title()
                        if today_checkin
                        else "Good"
                    ),
                )
                checkin_note = st.text_input(
                    "A short note (optional)",
                    value=today_checkin["note"] if today_checkin else "",
                    max_chars=500,
                )
                save_checkin = st.form_submit_button("Save check-in")

            if save_checkin:
                try:
                    api_request(
                        "POST",
                        "/mood-checkin",
                        token=st.session_state.access_token,
                        payload={
                            "mood": checkin_mood,
                            "anxiety": anxiety_choice.lower(),
                            "sleep_quality": sleep_choice.lower(),
                            "note": checkin_note,
                        },
                    )
                    st.success("Check-in saved.")
                    st.rerun()
                except APIError as error:
                    api_error_message(error)

        with reflection_col:
            reflection_label = (
                current_mood.replace("_", " ").title()
                if today_checkin
                else "No check-in yet"
            )
            reflection_emoji = EMOJIS.get(current_mood, "🫧") if today_checkin else "🫧"
            st.markdown(
                '<div class="wellness-reflection">'
                '<div class="wellness-card-title">Mood reflection</div>'
                '<div class="reflection-disclaimer">Your check-in, not a wellness rating</div>'
                f'<div class="reflection-mood-emoji">{escape(reflection_emoji)}</div>'
                f'<div class="reflection-mood-label">{escape(reflection_label)}</div>'
                '<div class="reflection-disclaimer">A self-reported mood can be one small part of how you feel.</div>'
                '</div>',
                unsafe_allow_html=True,
            )

        st.markdown("</div>", unsafe_allow_html=True)

        trend_col, insights_col = st.columns([1.5, 1], gap="medium")
        with trend_col:
            st.markdown('<div class="tracker-card"><div class="tracker-card-title">7-day mood check-ins</div><div class="tracker-card-subtitle">Your self-reported mood, one entry per day</div>', unsafe_allow_html=True)
            date_index = pd.date_range(end=pd.Timestamp.today().normalize(), periods=7)
            checkins_by_date = {str(item["checkin_date"]): item["mood"] for item in mood_history}
            trend_rows = []
            for d in date_index:
                mood = checkins_by_date.get(d.strftime("%Y-%m-%d"))
                trend_rows.append({"Date": d.to_pydatetime(), "Mood": mood})
            trend_frame = pd.DataFrame(trend_rows)
            trend_chart = alt.Chart(trend_frame).mark_circle(size=110).encode(
                x=alt.X("Date:T", title=None, axis=alt.Axis(format="%a", labelAngle=0)),
                y=alt.Y("Mood:N", title=None, sort=EMOTIONS),
                color=alt.Color(
                    "Mood:N",
                    scale=alt.Scale(
                        domain=EMOTIONS,
                        range=[EMOTION_COLORS[emotion] for emotion in EMOTIONS],
                    ),
                    legend=None,
                ),
                tooltip=[
                    alt.Tooltip("Date:T", title="Date", format="%b %d"),
                    alt.Tooltip("Mood:N", title="Self-reported mood"),
                ],
            ).properties(height=155)
            st.altair_chart(trend_chart, width="stretch")
            st.markdown("</div>", unsafe_allow_html=True)
        with insights_col:
            st.markdown(
                '<div class="tracker-card">'
                '<div class="tracker-card-title">Check-in insights</div>'
                '<div class="tracker-card-subtitle">Your latest dashboard snapshot</div>'
                f'<div class="reflection-row"><strong>Last check-in</strong><br>{escape(today_checkin["mood"].title() if today_checkin else "Not yet")}</div>'
                f'<div class="reflection-row"><strong>Check-ins this week</strong><br>{len(mood_history)}</div>'
                f'<div class="reflection-row"><strong>Saved reflections</strong><br>{len(history)}</div>'
                '</div>',
                unsafe_allow_html=True,
            )

elif active_page == "Account":
    section_title(
        "YOUR ACCOUNT",
        "Keep this profile",
        "Create a password to keep your profile and saved data after guest access ends.",
    )
    render_guest_upgrade_form()

elif active_page == "Emotion Detector":
    section_title(
        "NOTICE THE TONE",
        "What might your voice be carrying?",
        "Record a voice note and let InnerEcho transcribe it locally for analysis.",
    )

    written_text = st.text_area(
        "Write a message or paste text",
        key="emotion_text_input",
        max_chars=5000,
        height=150,
        placeholder="For example: I finally finished the project, but I am nervous about presenting it...",
        help="A few complete sentences usually give the model more useful context.",
    )

    col_analyze, col_clear = st.columns([3, 1])
    with col_analyze:
        analyze_text = st.button(
            "Analyze text",
            type="primary",
            width="stretch",
            disabled=not written_text.strip(),
        )
    with col_clear:
        clear_text = st.button("Clear", width="stretch")
    if clear_text:
        st.session_state.emotion_text_input = ""
        st.session_state.last_prediction = None
        st.rerun()
    if analyze_text:
        try:
            with st.spinner("Reading the emotional tone..."):
                st.session_state.last_prediction = api_request(
                    "POST",
                    "/predict",
                    token=st.session_state.access_token,
                    payload={"text": written_text.strip()},
                )
        except APIError as error:
            api_error_message(error)
        else:
            st.rerun()

    st.divider()
    st.caption("Or use a voice note instead")
    recording = st.audio_input("Record a voice note")
    st.caption(
        "Audio is transcribed on this computer. Only the transcript is sent to InnerEcho "
        "for emotion analysis."
    )
    if recording:
        current_recording_hash = hashlib.sha256(recording.getvalue()).hexdigest()
        if (
            st.session_state.recording_hash
            and current_recording_hash != st.session_state.recording_hash
        ):
            st.session_state.prediction_text = ""
            st.session_state.last_prediction = None
    if recording and st.button("Transcribe recording", key="transcribe_recording"):
        try:
            with st.spinner("Transcribing locally... the speech model downloads the first time."):
                transcript = transcribe_audio(recording.getvalue())
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            st.error(f"Local transcription failed: {error}")
        else:
            if transcript:
                st.session_state.prediction_text = transcript[:5000]
                st.session_state.recording_hash = current_recording_hash
                st.success("Voice note transcribed.")
            else:
                st.warning("No speech was detected. Try recording again.")

    if st.session_state.prediction_text:
        st.text_area(
            "Voice transcript",
            value=st.session_state.prediction_text,
            height=170,
            disabled=True,
        )
        if st.button("Read the emotional tone", key="analyze_voice"):
            text = st.session_state.prediction_text.strip()
            if not text:
                st.warning("Record and transcribe a voice note first.")
            else:
                try:
                    st.session_state.last_prediction = api_request(
                        "POST",
                        "/predict",
                        token=st.session_state.access_token,
                        payload={"text": text},
                    )
                except APIError as error:
                    api_error_message(error)
                else:
                    st.rerun()
    else:
        st.info("Your transcript will appear here after recording and transcribing.")
    result = st.session_state.last_prediction
    if result:
        st.markdown(
            f'<div class="eyebrow">A MODEL-BASED GUESS</div><div class="section-title">'
            f'{emotion_label(result["emotion"])}</div>',
            unsafe_allow_html=True,
        )
        st.markdown(emotion_face_html(result["emotion"], size=180), unsafe_allow_html=True)
        st.markdown(
            f'<div class="result-slip">{escape(result["text"][:500])}</div>',
            unsafe_allow_html=True,
        )
        st.markdown("#### InnerEcho's emotion review")
        st.info(
            f"{emotion_review(result['emotion'])} "
            "This is an estimate from the language model, not a judgment about the person's real feelings."
        )
        suggestions = comfort_suggestions(result["emotion"])
        if suggestions:
            st.markdown("#### A few gentle suggestions")
            for suggestion in suggestions:
                st.markdown(f"- {suggestion}")
        st.markdown("#### Score estimates")
        score_rows = [
            {
                "Emotion": label,
                "Label": emotion_label(label),
                "Score": float(value),
            }
            for label, value in result["scores"].items()
        ]
        score_rows.sort(key=lambda row: row["Score"], reverse=True)
        if score_rows:
            score_frame = pd.DataFrame(score_rows)
            score_chart = alt.Chart(score_frame).mark_bar(
                cornerRadiusEnd=6
            ).encode(
                x=alt.X(
                    "Score:Q",
                    title="Model score (%)",
                    scale=alt.Scale(domain=[0, 100]),
                    axis=alt.Axis(format=".0f"),
                ),
                y=alt.Y(
                    "Label:N",
                    title=None,
                    sort=alt.SortField(field="Score", order="descending"),
                ),
                color=alt.Color(
                    "Emotion:N",
                    scale=alt.Scale(
                        domain=EMOTIONS,
                        range=[EMOTION_COLORS[emotion] for emotion in EMOTIONS],
                    ),
                    legend=None,
                ),
                tooltip=[
                    alt.Tooltip("Label:N", title="Emotion"),
                    alt.Tooltip("Score:Q", title="Score", format=".1f"),
                ],
            ).properties(height=max(180, len(score_rows) * 34))
            st.altair_chart(score_chart, width="stretch")
        else:
            st.caption("No emotion scores are available for this analysis.")
        st.caption(
            "These are model scores, not calibrated probabilities or a certain reading "
            "of anyone's feelings."
        )

elif active_page == "History":
    section_title(
        "YOUR SAVED REFLECTIONS",
        "Mood tracker",
        "A calmer view of what has been showing up lately.",
    )
    try:
        records = api_request("GET", "/history", token=st.session_state.access_token)
        mood_history = api_request(
            "GET",
            "/mood-checkin/history",
            token=st.session_state.access_token,
            params={"days": 30},
        )
    except APIError as error:
        api_error_message(error)
    else:
        today_value = date.today().isoformat()
        today_checkin = next((item for item in mood_history if item["checkin_date"] == today_value), None)
        newest_emotion = today_checkin["mood"] if today_checkin else (records[0]["emotion"] if records else "neutral")

        today_col, week_col = st.columns(2, gap="large")
        with today_col:
            today_note = today_checkin["note"] if today_checkin else "No check-in saved yet today."
            st.markdown(
                '<div class="tracker-card"><div class="tracker-card-title">Today\'s mood</div>'
                '<div class="tracker-card-subtitle">' + escape(today_value) + '</div>'
                '<div style="font-size:30px">' + escape(EMOJIS.get(newest_emotion, "🫧")) +
                '</div><strong>' + escape(emotion_label(newest_emotion).split(" ", 1)[-1]) +
                '</strong><div class="tracker-card-subtitle" style="margin-top:8px;margin-bottom:0">' +
                escape(today_note) + '</div></div>',
                unsafe_allow_html=True,
            )
        with week_col:
            week_counts = pd.Series([item["mood"] for item in mood_history]).value_counts() if mood_history else pd.Series(dtype="int64")
            chips = "".join(
                '<div class="mood-chip"><div class="mood-chip-dot">' +
                escape(EMOJIS.get(emotion, "🫧")) + '</div>' +
                escape(str(count)) + '</div>'
                for emotion, count in week_counts.head(5).items()
            )
            if not chips:
                chips = '<div class="mood-chip"><div class="mood-chip-dot">🫧</div>0</div>'
            st.markdown(
                '<div class="tracker-card"><div class="tracker-card-title">Weekly mood trend</div>'
                '<div class="tracker-card-subtitle">Your last 30 days at a glance</div>'
                '<div class="mood-legend">' + chips + '</div></div>',
                unsafe_allow_html=True,
            )

        chart_col, list_col = st.columns([1.45, 1], gap="large")
        with chart_col:
            st.markdown('<div class="tracker-card">', unsafe_allow_html=True)
            st.markdown('<div class="tracker-card-title">Daily mood trend</div><div class="tracker-card-subtitle">Mood check-ins from the last 14 days</div>', unsafe_allow_html=True)
            end_date = pd.Timestamp.today().normalize()
            date_index = pd.date_range(end=end_date, periods=14)
            checkin_dates = {}
            for item in mood_history:
                key = str(item["checkin_date"])
                checkin_dates[key] = item["mood"]
            chart_rows = []
            for d in date_index:
                key = d.strftime("%Y-%m-%d")
                mood = checkin_dates.get(key)
                chart_rows.append({"Day": d.strftime("%d"), "DayOrder": d, "Mood": mood or "No check-in", "Count": 1 if mood else 0})
            if chart_rows:
                chart_frame = pd.DataFrame(chart_rows)
                mood_chart = alt.Chart(chart_frame).mark_bar(size=16, cornerRadiusTopLeft=8, cornerRadiusTopRight=8).encode(
                    x=alt.X("Day:N", title=None, sort=list(chart_frame["Day"])),
                    y=alt.Y("Count:Q", title=None, axis=alt.Axis(ticks=False, labels=False, grid=False)),
                    color=alt.Color(
                        "Mood:N",
                        scale=alt.Scale(domain=list(EMOTION_COLORS) + ["No check-in"], range=list(EMOTION_COLORS.values()) + ["#edf1ec"]),
                        legend=None,
                    ),
                    tooltip=["Day:N", "Mood:N"],
                ).properties(height=230)
                st.altair_chart(mood_chart, width="stretch")
            st.markdown("</div>", unsafe_allow_html=True)

        with list_col:
            st.markdown('<div class="tracker-card">', unsafe_allow_html=True)
            st.markdown('<div class="tracker-card-title">Your reflections</div><div class="tracker-card-subtitle">Saved text analysis</div>', unsafe_allow_html=True)
            if records:
                for record in records[:5]:
                    emotion = record.get("emotion", "neutral")
                    text = record["text"].replace("\n", " ")
                    short_text = text[:100] + ("..." if len(text) > 100 else "")
                    st.markdown(
                        '<div class="reflection-row"><strong>' + escape(EMOJIS.get(emotion, "🫧") + " " + emotion.title()) +
                        '</strong><div class="tracker-card-subtitle" style="margin:4px 0">' + escape(str(record["created_at"])) +
                        '</div><div style="font-size:12px;color:#607a68">' + escape(short_text) + "</div></div>",
                        unsafe_allow_html=True,
                    )
            else:
                st.caption("Your saved reflections will appear here.")
            st.markdown("</div>", unsafe_allow_html=True)

        controls = st.columns([1, 1])
        with controls[0]:
            if records:
                history_frame = pd.DataFrame([
                    {
                        "Date": item["created_at"],
                        "Text": item["text"],
                        "Emotion": item["emotion"],
                        "Intensity": round(max((score for score in (item.get("scores") or {}).values()), default=0), 1),
                    }
                    for item in records
                ])
                st.download_button(
                    "Download history as CSV",
                    history_frame.assign(Emotion=history_frame["Emotion"].map(emotion_label)).to_csv(index=False).encode("utf-8"),
                    "innerecho_history.csv",
                    "text/csv",
                    width="stretch",
                )
        with controls[1]:
            if records and st.button("Clear my history", width="stretch"):
                try:
                    api_request("DELETE", "/history", token=st.session_state.access_token)
                    st.success("History cleared.")
                    st.rerun()
                except APIError as error:
                    api_error_message(error)

elif active_page == "Saved Links":
    section_title(
        "YOUR LINK SHELF",
        "Keep useful things close.",
        "Save links for later. Destinations are not checked or verified.",
    )
    st.info("Only open links you trust. InnerEcho stores links without fetching or verifying them.")
    if st.toggle("Add a link", key="show_add_link_form"):
        with st.form("saved_link_form"):
            link_title = st.text_input("Title", max_chars=120)
            link_url = st.text_input(
                "Link",
                placeholder="https://example.com",
                max_chars=2000,
            )
            save_link = st.form_submit_button("Save link", type="primary")
        if save_link:
            if not link_title.strip():
                st.warning("Add a title for this link.")
            elif not link_url.strip().lower().startswith(("http://", "https://")):
                st.warning("Enter a link beginning with http:// or https://.")
            else:
                try:
                    api_request(
                        "POST",
                        "/links",
                        token=st.session_state.access_token,
                        payload={"title": link_title.strip(), "url": link_url.strip()},
                    )
                except APIError as error:
                    api_error_message(error)
                else:
                    st.toast("Link saved to your shelf.", icon="🔖")
                    st.rerun()

    try:
        links = api_request("GET", "/links", token=st.session_state.access_token)
    except APIError as error:
        api_error_message(error)
    else:
        if not links:
            st.info("Your link shelf is empty. Turn on “Add a link” to save your first one.")
        for link in links:
            with st.container(border=True):
                title_col, open_col, remove_col = st.columns([3, 1, 1])
                with title_col:
                    st.text(link["title"])
                    st.caption(link["url"])
                with open_col:
                    st.link_button("Open ↗", link["url"], width="stretch")
                with remove_col:
                    if st.button("Remove", key=f"remove_saved_link_{link['id']}"):
                        try:
                            api_request(
                                "DELETE",
                                f"/links/{link['id']}",
                                token=st.session_state.access_token,
                            )
                        except APIError as error:
                            api_error_message(error)
                        else:
                            st.rerun()

elif active_page == "Emotion game":
    section_title(
        "THE FEELING DECK",
        "Read the mood. Build your streak.",
        "Pick the emotion that fits the sentence and collect points for every correct call.",
    )
    try:
        score = api_request("GET", "/game/score", token=st.session_state.access_token)
    except APIError as error:
        api_error_message(error)
        score = None
    if score:
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("✨ Points", score["score"])
        s2.metric("🔥 Streak", score["streak"])
        s3.metric("🏆 Best streak", score["best_streak"])
        accuracy = (
            round(100 * score["correct_answers"] / score["rounds"])
            if score["rounds"]
            else 0
        )
        s4.metric("🎯 Accuracy", f"{accuracy}%")
        st.progress(
            min(score["streak"], 5) / 5,
            text=f"{5 - min(score['streak'], 5)} more correct to reach a 5-round streak",
        )
    if st.session_state.game_question is None:
        st.markdown(
            '<div class="hand-note">Ready for a quick challenge? Each correct answer earns 10 points.</div>',
            unsafe_allow_html=True,
        )
        if st.button("🎴 Deal the first card", type="primary"):
            try:
                st.session_state.game_question = api_request(
                    "POST", "/game/next", token=st.session_state.access_token
                )
                st.session_state.game_feedback = None
                st.session_state.game_feedback_effect_shown = False
                st.rerun()
            except APIError as error:
                api_error_message(error)
    question = st.session_state.game_question
    if question:
        feedback = st.session_state.game_feedback
        round_number = score["rounds"] if score and feedback else (
            score["rounds"] + 1 if score else 1
        )
        with st.container(border=True):
            st.caption(f"ROUND {round_number:02d} · TRUST YOUR READ")
            st.markdown(
                f'<div class="hand-note">“{escape(question["text"])}”</div>',
                unsafe_allow_html=True,
            )
            if feedback:
                answer = emotion_label(feedback["answer"])
                if feedback["correct"]:
                    if not st.session_state.game_feedback_effect_shown:
                        st.balloons()
                        st.session_state.game_feedback_effect_shown = True
                    st.success(f"Perfect read — {answer}. +10 points!")
                else:
                    st.info(f"The card was closest to {answer}. Every feeling is worth noticing.")
                if st.button("Next card →", type="primary"):
                    try:
                        st.session_state.game_question = api_request(
                            "POST", "/game/next", token=st.session_state.access_token
                        )
                        st.session_state.game_feedback = None
                        st.session_state.game_feedback_effect_shown = False
                        st.rerun()
                    except APIError as error:
                        api_error_message(error)
            else:
                guess = st.selectbox(
                    "Which feeling fits best?",
                    question["labels"],
                    format_func=emotion_label,
                )
                left, right = st.columns(2)
                with left:
                    if st.button("Lock in my guess", type="primary", width="stretch"):
                        try:
                            st.session_state.game_feedback = api_request(
                                "POST",
                                "/game/guess",
                                token=st.session_state.access_token,
                                payload={"game_id": question["game_id"], "guess": guess},
                            )
                            st.rerun()
                        except APIError as error:
                            api_error_message(error)
                with right:
                    if st.button("Skip this card", width="stretch"):
                        try:
                            st.session_state.game_question = api_request(
                                "POST", "/game/next", token=st.session_state.access_token
                            )
                            st.session_state.game_feedback = None
                            st.session_state.game_feedback_effect_shown = False
                            st.rerun()
                        except APIError as error:
                            api_error_message(error)

elif active_page == "Emoji maker":
    section_title(
        "DAILY MOOD QUEST",
        "Build a mood buddy.",
        "Choose its feeling, look, and little extras. Match today's mood to earn bonus points.",
    )
    try:
        daily = api_request(
            "GET", "/game/daily-emoji", token=st.session_state.access_token
        )
    except APIError as error:
        api_error_message(error)
        daily = None
    if daily and not daily["completed"]:
        st.info(
            f"Today's quest: create a buddy for {emotion_label(daily['goal'])}. "
            "A match earns 10 points."
        )
    col_preview, col_choices = st.columns([.9, 1.2], gap="large")
    with col_choices:
        saved_face = daily["submission"] if daily and daily["completed"] else {}
        face_mood = st.selectbox(
            "Mood",
            EMOTIONS,
            format_func=emotion_label,
            index=EMOTIONS.index(saved_face["mood"]) if saved_face else 0,
        )
        face_color = st.selectbox(
            "Face color",
            FACE_COLORS,
            format_func=lambda color: {
                "#f3cf9b": "warm apricot", "#eab5a7": "soft rose",
                "#c5d6bd": "sage", "#c3d4e2": "mist blue",
                "#d5c6dc": "lilac", "#e5d9b9": "oat",
            }[color],
            index=FACE_COLORS.index(saved_face["face_color"])
            if saved_face and saved_face["face_color"] in FACE_COLORS
            else 0,
        )
        eyes = st.selectbox(
            "Eyes",
            FACE_EYES,
            index=FACE_EYES.index(saved_face["eyes"]) if saved_face else 0,
        )
        mouth = st.selectbox(
            "Mouth",
            FACE_MOUTHS,
            index=FACE_MOUTHS.index(saved_face["mouth"]) if saved_face else 0,
        )
        accessory = st.selectbox(
            "Little extra",
            FACE_ACCESSORIES,
            index=FACE_ACCESSORIES.index(saved_face["accessory"])
            if saved_face
            else 0,
        )
    with col_preview:
        accessory_mark = {"none": "", "tiny star": "✦", "leaf": "❧", "cap": "⌒"}[accessory]
        st.markdown(
            f'<div class="custom-face" style="background:{face_color}">'
            f'<span style="font-size:19px;position:absolute;margin-top:-74px;margin-left:53px;color:#587d9e">{accessory_mark}</span>'
            f'<div style="text-align:center;color:#20364c;line-height:1.3">'
            f'<div style="font-size:25px;letter-spacing:8px">{eyes}</div>'
            f'<div style="font-size:34px;margin-top:-1px">{mouth}</div></div></div>',
            unsafe_allow_html=True,
        )
        st.markdown(f"<center><b>{emotion_label(face_mood)}</b></center>", unsafe_allow_html=True)
    if daily:
        if daily["completed"]:
            if st.session_state.emoji_reward_pending:
                st.balloons()
                st.session_state.emoji_reward_pending = False
            st.success(f"You've finished today's mission and earned {daily['submission']['reward']} points.")
        else:
            if st.button("🎉 Submit my mood buddy", type="primary"):
                try:
                    result = api_request(
                        "POST",
                        "/game/daily-emoji",
                        token=st.session_state.access_token,
                        payload={
                            "mood": face_mood,
                            "eyes": eyes,
                            "mouth": mouth,
                            "accessory": accessory,
                            "face_color": face_color,
                        },
                    )
                    if result["reward"]:
                        st.session_state.emoji_reward_pending = True
                    else:
                        st.session_state.emoji_reward_pending = False
                    st.rerun()
                except APIError as error:
                    api_error_message(error)

elif active_page == "Feedback":
    section_title(
        "A NOTE FOR THE MAKER",
        "What would make this space better?",
        "A short note or rating helps shape the next version.",
    )
    with st.form("feedback_form"):
        rating = st.slider("How did this visit feel?", 1, 5, 4, format="%d / 5")
        message = st.text_area("Your note", max_chars=2000, height=130)
        submitted = st.form_submit_button("Send it along")
    if submitted:
        if not message.strip():
            st.warning("Leave a few words so I know what the rating means.")
        else:
            try:
                api_request(
                    "POST",
                    "/feedback",
                    token=st.session_state.access_token,
                    payload={"rating": rating, "message": message.strip()},
                )
                st.success("Thank you. Your note has been saved.")
            except APIError as error:
                api_error_message(error)

st.markdown(
    '<div class="footer-note">INNER ECHO · A LEARNING PROJECT · '
    'NOT A CLINICAL TOOL · TAKE WHAT HELPS, LEAVE THE REST</div>',
    unsafe_allow_html=True,
)
