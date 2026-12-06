import html
import sqlite3
import hashlib
from datetime import datetime

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image, ImageDraw, ImageFont
from inference_sdk import InferenceHTTPClient
from ultralytics import YOLO

# =====================================================
#  SETTINGS: paste your NEW private API key below
# =====================================================
API_KEY = "8dEE8p9BARLfuWphmhz6"
CLASSIFY_MODEL = "anjalis-workspace-79e7f/bone-fracture-61ee4-4-resnet18-t1"
# =====================================================

st.set_page_config(page_title="AI Vision Studio", page_icon="🤖")

# =====================================================
#  STYLING (CSS)
# =====================================================
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');

html, body, .stApp { font-family: 'Poppins', sans-serif; }

.stApp {
    background:
        radial-gradient(circle at 12% 8%, rgba(37, 99, 235, .55) 0%, transparent 42%),
        radial-gradient(circle at 88% 92%, rgba(13, 148, 136, .50) 0%, transparent 42%),
        linear-gradient(135deg, #0b1220 0%, #111c3a 100%);
    background-attachment: fixed;
}

#MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; height: 0; }

.block-container { max-width: 860px; padding-top: 2rem; padding-bottom: 3rem; }

h1, h2, h3, h4, p, label, li,
[data-testid="stWidgetLabel"] p,
[data-testid="stCaptionContainer"] { color: #e8eefc !important; }

/* ---------- Hero header ---------- */
.hero { text-align: center; margin: .4rem 0 1.6rem 0; }
.hero .badge {
    display: inline-block; padding: .3rem .9rem; border-radius: 999px;
    background: rgba(56, 189, 248, .15); border: 1px solid rgba(56, 189, 248, .45);
    color: #7dd3fc; font-size: .75rem; letter-spacing: .12em; font-weight: 600;
}
.hero h1 {
    font-size: 2.3rem; font-weight: 700; margin: .7rem 0 .3rem 0; line-height: 1.2;
    background: linear-gradient(90deg, #67e8f9, #a5b4fc);
    -webkit-background-clip: text; background-clip: text;
    -webkit-text-fill-color: transparent;
}
.hero p { opacity: .85; margin: 0; }

/* ---------- Cards ---------- */
[class*="st-key-card"] {
    background: rgba(255, 255, 255, .07);
    border: 1px solid rgba(255, 255, 255, .16);
    border-radius: 20px;
    padding: 1.3rem 1.5rem;
    backdrop-filter: blur(10px);
    box-shadow: 0 10px 40px rgba(0, 0, 0, .28);
    margin-bottom: 1rem;
}
[data-testid="stForm"] {
    border: none !important; background: transparent !important; padding: 0 !important;
}

/* ---------- Inputs ---------- */
.stTextInput input {
    background: rgba(255, 255, 255, .08) !important; color: #fff !important;
    border: 1px solid rgba(255, 255, 255, .25) !important; border-radius: 12px !important;
}
.stTextInput input:focus {
    border-color: #38bdf8 !important; box-shadow: 0 0 0 2px rgba(56, 189, 248, .35) !important;
}
[data-baseweb="input"], [data-baseweb="base-input"] {
    background: transparent !important; border-radius: 12px !important;
}

/* ---------- Buttons ---------- */
.stButton > button, .stFormSubmitButton > button, .stDownloadButton > button {
    width: 100%;
    background: linear-gradient(90deg, #06b6d4, #3b82f6) !important;
    color: #fff !important; border: none !important; border-radius: 12px !important;
    padding: .55rem 1.2rem !important; font-weight: 600 !important;
    box-shadow: 0 6px 18px rgba(59, 130, 246, .35);
    transition: transform .15s ease, box-shadow .15s ease;
}
.stButton > button:hover, .stFormSubmitButton > button:hover, .stDownloadButton > button:hover {
    transform: translateY(-2px); box-shadow: 0 10px 24px rgba(59, 130, 246, .55);
}

/* ---------- Tabs ---------- */
[data-baseweb="tab-list"] { gap: .5rem; }
[data-baseweb="tab"] {
    background: rgba(255, 255, 255, .06); border-radius: 10px 10px 0 0; padding: .5rem 1.1rem;
}

/* ---------- File uploader ---------- */
[data-testid="stFileUploaderDropzone"] {
    background: rgba(255, 255, 255, .06);
    border: 2px dashed rgba(255, 255, 255, .30); border-radius: 16px;
}

/* ---------- Metrics ---------- */
[data-testid="stMetric"] {
    background: rgba(255, 255, 255, .08); border: 1px solid rgba(255, 255, 255, .16);
    padding: .8rem 1rem; border-radius: 14px;
}
[data-testid="stMetricValue"] { color: #67e8f9 !important; }

/* ---------- Images / tables ---------- */
[data-testid="stImage"] img { border-radius: 14px; }
[data-testid="stDataFrame"] { border-radius: 12px; overflow: hidden; }

/* ---------- Small components ---------- */
.chip {
    display: inline-block; padding: .4rem 1rem; border-radius: 999px;
    background: rgba(255, 255, 255, .12); border: 1px solid rgba(255, 255, 255, .2);
    font-size: .9rem; color: #e8eefc;
}
.stat {
    background: rgba(255, 255, 255, .07); border: 1px solid rgba(255, 255, 255, .16);
    border-radius: 16px; padding: 14px 18px; height: 100px; box-sizing: border-box;
}
.stat-label { font-size: .8rem; opacity: .75; letter-spacing: .06em; }
.stat-value { font-size: 1.25rem; font-weight: 700; margin-top: 6px; color: #e8eefc; }

.feature { text-align: center; padding: .4rem 0 .8rem 0; }
.feature .icon { font-size: 2.8rem; }
.feature h3 { margin: .4rem 0 .2rem 0; }
.feature p { opacity: .8; font-size: .92rem; margin: 0; }

.result {
    display: flex; gap: 1rem; align-items: center;
    border-radius: 18px; padding: 1.1rem 1.4rem; margin: 1rem 0 .6rem 0;
}
.result .icon { font-size: 2.4rem; }
.result h2 { margin: 0; font-size: 1.4rem; }
.result p { margin: .2rem 0 0 0; opacity: .9; }
.result.bad { background: rgba(239, 68, 68, .16); border: 1px solid rgba(248, 113, 113, .6); }
.result.good { background: rgba(34, 197, 94, .16); border: 1px solid rgba(74, 222, 128, .6); }

.disclaimer {
    background: rgba(250, 204, 21, .10); border: 1px solid rgba(250, 204, 21, .35);
    border-radius: 12px; padding: .6rem .9rem; font-size: .85rem; margin-top: .6rem;
    color: #fde68a;
}
.footer { text-align: center; opacity: .55; font-size: .8rem; margin-top: 2rem; color: #e8eefc; }
"""
st.markdown("<style>" + CSS + "</style>", unsafe_allow_html=True)

# =====================================================
#  ROBOFLOW CLIENT
# =====================================================
client = InferenceHTTPClient(
    api_url="https://serverless.roboflow.com",
    api_key=API_KEY,
)
# COCO pretrained YOLO model

@st.cache_resource
def load_detection_model():
    return YOLO("yolo26n.pt")

detection_model = load_detection_model()

# =====================================================
#  DATABASE
# =====================================================
conn = sqlite3.connect("app.db", check_same_thread=False)
cur = conn.cursor()
cur.execute("""CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT,
    email TEXT UNIQUE,
    password TEXT)""")
cur.execute("""CREATE TABLE IF NOT EXISTS activity (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER,
    task TEXT,
    result TEXT,
    time TEXT)""")
conn.commit()


def hash_pw(p):
    return hashlib.sha256(p.encode()).hexdigest()


def save(task, result):
    cur.execute(
        "INSERT INTO activity (user_id, task, result, time) VALUES (?,?,?,?)",
        (st.session_state.user["id"], task, result,
         datetime.now().strftime("%d-%m-%Y %H:%M:%S")),
    )
    conn.commit()


# =====================================================
#  NAVIGATION + UI HELPERS
# =====================================================
if "page" not in st.session_state:
    st.session_state.page = "auth"
    st.session_state.user = None


def go(p):
    st.session_state.page = p


def logout():
    st.session_state.user = None
    st.session_state.page = "auth"


def hero(title, subtitle=""):
    st.markdown(
        f'<div class="hero"><div class="badge">🤖 AI VISION STUDIO</div>'
        f'<h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


def topbar(show_home=True):
    c1, c2, c3 = st.columns([3, 1.3, 1.3])
    name = html.escape(st.session_state.user["name"])
    c1.markdown(f'<span class="chip">👤 {name}</span>', unsafe_allow_html=True)
    if show_home:
        c2.button("🏠 Home", on_click=go, args=("choose",), key="top_home")
    c3.button("Logout", on_click=logout, key="top_logout")


def live_clock():
    components.html(
        """
        <div style="font-family:Poppins,Arial,sans-serif;color:#e8eefc;
                    background:rgba(255,255,255,.07);border:1px solid rgba(255,255,255,.16);
                    border-radius:16px;padding:14px 18px;height:72px;box-sizing:border-box;">
          <div style="font-size:.8rem;opacity:.75;letter-spacing:.06em">⏰ LIVE TIME</div>
          <div id="t" style="font-size:1.25rem;font-weight:700;margin-top:6px"></div>
        </div>
        <script>
          function tick(){document.getElementById('t').innerText =
              new Date().toLocaleTimeString();}
          tick(); setInterval(tick, 1000);
        </script>
        """,
        height=100,
    )


def is_fractured(label):
    norm = label.lower().replace("_", " ").replace("-", " ").strip()
    return "fractur" in norm and not norm.startswith(("not", "no ", "non"))


PALETTE = ["#22d3ee", "#f472b6", "#facc15", "#4ade80",
           "#a78bfa", "#fb923c", "#60a5fa", "#f87171"]


def draw_boxes(img, preds):
    draw = ImageDraw.Draw(img)
    size = max(14, img.width // 45)
    try:
        font = ImageFont.truetype("arial.ttf", size)
    except Exception:
        font = ImageFont.load_default()
    line = max(2, img.width // 250)
    colors = {}
    for p in preds:
        name = p["class"]
        if name not in colors:
            colors[name] = PALETTE[len(colors) % len(PALETTE)]
        c = colors[name]
        x, y, w, h = p["x"], p["y"], p["width"], p["height"]
        x0, y0, x1, y1 = x - w / 2, y - h / 2, x + w / 2, y + h / 2
        draw.rectangle([x0, y0, x1, y1], outline=c, width=line)
        text = f'{name} {p["confidence"]:.2f}'
        l, t, r, b = draw.textbbox((0, 0), text, font=font)
        tw, th = r - l, b - t
        ty = max(y0 - th - 8, 0)
        draw.rectangle([x0, ty, x0 + tw + 10, ty + th + 8], fill=c)
        draw.text((x0 + 5, ty + 3), text, fill="#0b1220", font=font)
    return img


page = st.session_state.page

# If the user is not logged in, send them to the auth page
if page != "auth" and st.session_state.user is None:
    st.session_state.page = "auth"
    page = "auth"

# =====================================================
# 1. Sign In / Sign Up
# =====================================================
if page == "auth":
    hero("Welcome", "Bone fracture classification and street object detection")

    with st.container(key="card_auth"):
        tab1, tab2 = st.tabs(["🔑 Sign In", "📝 Sign Up"])

        with tab1:
            with st.form("signin_form"):
                email = st.text_input("Email", key="login_email")
                pw = st.text_input("Password", type="password", key="login_pw")
                signin = st.form_submit_button("Sign In")
            if signin:
                row = cur.execute(
                    "SELECT id, name FROM users WHERE LOWER(email)=? AND password=?",
                    (email.strip().lower(), hash_pw(pw)),
                ).fetchone()
                if row:
                    st.session_state.user = {"id": row[0], "name": row[1]}
                    st.session_state.page = "welcome"
                    st.rerun()
                else:
                    st.error("Incorrect email or password")

        with tab2:
            with st.form("signup_form"):
                name = st.text_input("Your name", key="su_name")
                email2 = st.text_input("Email", key="su_email")
                pw2 = st.text_input("Password (at least 6 characters)",
                                    type="password", key="su_pw")
                signup = st.form_submit_button("Create Account")
            if signup:
                email_clean = email2.strip().lower()
                if not (name.strip() and email_clean and pw2):
                    st.warning("Please fill in all the fields")
                elif "@" not in email_clean:
                    st.warning("Please enter a valid email")
                elif len(pw2) < 6:
                    st.warning("Password must be at least 6 characters")
                elif cur.execute("SELECT 1 FROM users WHERE LOWER(email)=?",
                                 (email_clean,)).fetchone():
                    st.error("This email is already registered")
                else:
                    cur.execute(
                        "INSERT INTO users (name, email, password) VALUES (?,?,?)",
                        (name.strip(), email_clean, hash_pw(pw2)),
                    )
                    conn.commit()
                    st.success("Account created! Now log in from the Sign In tab.")

# =====================================================
# 2. Welcome
# =====================================================
elif page == "welcome":
    now = datetime.now()
    user_name = html.escape(st.session_state.user["name"])
    hero(f"Hello, {user_name}! 👋", "Great to see you. Here is your session at a glance.")

    with st.container(key="card_welcome"):
        c1, c2 = st.columns(2)
        c1.markdown(
            '<div class="stat"><div class="stat-label">📅 TODAY</div>'
            f'<div class="stat-value">{now.strftime("%A, %d %B %Y")}</div></div>',
            unsafe_allow_html=True,
        )
        with c2:
            try:
                live_clock()
            except Exception:
                st.markdown(
                    '<div class="stat"><div class="stat-label">⏰ TIME</div>'
                    f'<div class="stat-value">{now.strftime("%I:%M:%S %p")}</div></div>',
                    unsafe_allow_html=True,
                )
    st.button("Continue ➡️", on_click=go, args=("choose",), key="welcome_continue")

# =====================================================
# 3. Choose
# =====================================================
elif page == "choose":
    topbar(show_home=False)
    hero("What would you like to do?", "Pick a tool to get started")

    c1, c2 = st.columns(2)
    with c1:
        with st.container(key="card_choose_cls"):
            st.markdown(
                '<div class="feature"><div class="icon">🦴</div>'
                '<h3>Image Classification</h3>'
                '<p>Upload an X-ray and check whether the bone is fractured.</p></div>',
                unsafe_allow_html=True,
            )
            st.button("Open Classification", on_click=go, args=("classify",), key="open_cls")
    with c2:
        with st.container(key="card_choose_det"):
            st.markdown(
                '<div class="feature"><div class="icon">🚗</div>'
                '<h3>Object Detection</h3>'
                '<p>Find cars, people and bicycles in a photo or from your webcam.</p></div>',
                unsafe_allow_html=True,
            )
            st.button("Open Detection", on_click=go, args=("detect",), key="open_det")

    st.button("📜 View My History", on_click=go, args=("history",), key="open_hist")

# =====================================================
# 4. Image Classification (bone fracture)
# =====================================================
elif page == "classify":
    topbar()
    hero("🦴 Bone Fracture Classification",
         "Upload an X-ray image and let the model take a look")

    with st.container(key="card_classify"):
        file = st.file_uploader("Upload an X-ray image", type=["jpg", "jpeg", "png"])
        if file:
            img = Image.open(file).convert("RGB")
            st.image(img, width=360, caption=file.name)

            if st.button("🔍 Analyze X-ray", key="btn_check"):
                with st.spinner("Analyzing the X-ray..."):
                    try:
                        res = client.infer(img, model_id=CLASSIFY_MODEL)

                        # single-label result
                        if "top" in res:
                            label = res["top"]
                            conf = res["confidence"] * 100
                        else:
                            preds = res.get("predictions", [])
                            best = max(preds, key=lambda p: p["confidence"])
                            label = best["class"]
                            conf = best["confidence"] * 100

                        fractured = is_fractured(label)
                        css = "bad" if fractured else "good"
                        icon = "⚠️" if fractured else "✅"
                        title = "Fracture detected" if fractured else "No fracture detected"

                        st.markdown(
                            f'<div class="result {css}"><div class="icon">{icon}</div>'
                            f'<div><h2>{title}</h2>'
                            f'<p>Model label: <b>{html.escape(label)}</b> '
                            f'&nbsp;·&nbsp; Confidence: <b>{conf:.1f}%</b></p></div></div>',
                            unsafe_allow_html=True,
                        )
                        st.progress(min(max(conf / 100, 0.0), 1.0))

                        result = f"{label} ({conf:.1f}%)"
                        save("classification", f"{file.name}: {result}")
                    except Exception as e:
                        st.error("Something went wrong while running the model. "
                                 "Please check your API key and Model ID.")
                        st.code(str(e))

        st.markdown(
            '<div class="disclaimer">⚠️ This is for educational purposes only, '
            'not a medical diagnosis.</div>',
            unsafe_allow_html=True,
        )

# =====================================================
# 5. Object Detection
# =====================================================
# =====================================================
# 5. Object Detection using COCO pretrained YOLO26
# =====================================================
elif page == "detect":

    topbar()

    hero(
        "🚗 Street Object Detection",
        "Detect cars, bicycles, persons, cats, dogs and other objects"
    )

    with st.container(key="card_detect"):

        # Select input source
        mode = st.radio(
            "Choose Detection Source",
            ["Image Upload", "Webcam"],
            horizontal=True
        )

        # Confidence threshold
        min_conf = st.slider(
            "Minimum Confidence",
            min_value=0.10,
            max_value=0.90,
            value=0.35,
            step=0.05
        )

        # Upload image or capture webcam photo
        if mode == "Image Upload":

            file = st.file_uploader(
                "Upload Street Image",
                type=["jpg", "jpeg", "png"]
            )

        else:

            file = st.camera_input(
                "Capture Street Image"
            )

        # Process image
        if file:

            img = Image.open(file).convert("RGB")

            st.subheader("Original Image")

            st.image(
                img,
                width=450
            )

            if st.button(
                "🔎 Detect Objects",
                key="btn_detect"
            ):

                with st.spinner("Detecting objects..."):

                    try:

                        # YOLO prediction
                        results = detection_model.predict(
                            source=img,
                            conf=min_conf,
                            imgsz=640,
                            verbose=False
                        )

                        result = results[0]

                        # Draw bounding boxes
                        annotated_image = result.plot()

                        st.subheader("Detection Results")

                        st.image(
                            annotated_image,
                            channels="BGR",
                            use_container_width=True
                        )

                        # Store detection details
                        detections = []
                        counts = {}

                        for box in result.boxes:

                            class_id = int(box.cls[0])

                            object_name = detection_model.names[
                                class_id
                            ]

                            confidence = float(
                                box.conf[0]
                            ) * 100

                            counts[object_name] = (
                                counts.get(object_name, 0) + 1
                            )

                            detections.append({
                                "Object": object_name.title(),
                                "Confidence (%)": round(
                                    confidence, 2
                                )
                            })

                        # Display results
                        if detections:

                            st.subheader("📊 Object Statistics")

                            cols = st.columns(
                                min(len(counts), 4)
                            )

                            for i, (name, count) in enumerate(
                                counts.items()
                            ):

                                cols[i % len(cols)].metric(
                                    name.title(),
                                    count
                                )

                            st.subheader("Detection Details")

                            df = pd.DataFrame(detections)

                            st.dataframe(
                                df,
                                use_container_width=True
                            )

                            st.success(
                                f"Total Objects Detected: {len(detections)}"
                            )

                            summary = ", ".join(
                                f"{v} {k}"
                                for k, v in counts.items()
                            )

                            # Save activity in database
                            save(
                                "detection",
                                f"{mode}: {summary}"
                            )

                            # Download detected image
                            import io

                            output = io.BytesIO()

                            Image.fromarray(
                                annotated_image[:, :, ::-1]
                            ).save(output, format="JPEG")

                            st.download_button(
                                "⬇️ Download Detection Image",
                                data=output.getvalue(),
                                file_name="street_detection.jpg",
                                mime="image/jpeg"
                            )

                        else:

                            st.warning(
                                "No objects detected. "
                                "Try lowering the confidence threshold."
                            )

                    except Exception as e:

                        st.error("Detection failed.")

                        st.code(str(e))
       

                      
             
               

# =====================================================
# 6. History
# =====================================================
elif page == "history":
    topbar()
    hero("📜 My History", "Everything you did, saved with date and time")

    df = pd.read_sql_query(
        "SELECT time AS 'Date-Time', task AS 'Task', result AS 'Result' "
        "FROM activity WHERE user_id=? ORDER BY id DESC",
        conn,
        params=(st.session_state.user["id"],),
    )

    m1, m2, m3 = st.columns(3)
    m1.metric("Total activities", len(df))
    m2.metric("Classifications", int((df["Task"] == "classification").sum()))
    m3.metric("Detections", int((df["Task"] == "detection").sum()))

    with st.container(key="card_history"):
        if df.empty:
            st.info("Nothing here yet. Try classification or detection first.")
        else:
            choice = st.selectbox("Filter by task", ["All", "classification", "detection"])
            shown = df if choice == "All" else df[df["Task"] == choice]
            st.dataframe(shown, hide_index=True)
            st.download_button("⬇️ Download as CSV",
                               shown.to_csv(index=False).encode("utf-8"),
                               "history.csv", "text/csv")

st.markdown('<div class="footer">Built with Streamlit &amp; Roboflow</div>',
            unsafe_allow_html=True)