from flask import Flask, render_template, request, redirect, send_from_directory, session, url_for
from flask_sqlalchemy import SQLAlchemy
import os
import secrets
import json
import base64
import urllib.request
import urllib.error
from functools import lru_cache
from pathlib import Path
from datetime import datetime
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "agripredicts")

class VercelPathMiddleware:
    """Restore the requested URL path after Vercel's function rewrite."""
    def __init__(self, application):
        self.application = application

    def __call__(self, environ, start_response):
        from urllib.parse import parse_qs

        original_path = parse_qs(environ.get("QUERY_STRING", "")).get("__vercel_path", [None])[0]
        if original_path and original_path.startswith("/"):
            environ["PATH_INFO"] = original_path
        return self.application(environ, start_response)

app.wsgi_app = VercelPathMiddleware(app.wsgi_app)

# Vercel's filesystem is read-only except for /tmp. SQLite data stored there is
# temporary; use a managed database for persistent production accounts.
database_uri = os.environ.get("DATABASE_URL")
if not database_uri:
    database_uri = "sqlite:////tmp/crop-ai-users.db" if os.environ.get("VERCEL") else "sqlite:///users.db"
app.config['SQLALCHEMY_DATABASE_URI'] = database_uri
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['UPLOAD_FOLDER'] = os.environ.get(
    "UPLOAD_FOLDER",
    "/tmp/crop-ai-uploads" if os.environ.get("VERCEL") else os.path.abspath("uploads"),
)
app.config['MAX_CONTENT_LENGTH'] = 8 * 1024 * 1024
db = SQLAlchemy(app)

# ---------------- MODELS ----------------
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100))
    email = db.Column(db.String(100), unique=True)
    password = db.Column(db.String(200))

class Prediction(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_email = db.Column(db.String(100))
    disease = db.Column(db.String(100))
    confidence = db.Column(db.Float)
    image = db.Column(db.String(200))
    date = db.Column(db.String(100))

class Feedback(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_email = db.Column(db.String(100))
    comment = db.Column(db.Text)
    rating = db.Column(db.Integer)
    date = db.Column(db.String(100))

with app.app_context():
    db.create_all()

@app.before_request
def start_anonymous_session():
    # Give each browser a private, unguessable workspace without requiring login.
    session.setdefault("visitor_id", secrets.token_urlsafe(24))


def current_visitor_id():
    return session.get("visitor_id", "guest")


class ModelUnavailable(Exception):
    """The trained TFLite model or its matching class labels are missing."""


@lru_cache(maxsize=1)
def load_classifier():
    model_dir = Path(__file__).resolve().parent / "model"
    model_path = Path(os.environ.get("MODEL_PATH", model_dir / "crop_model.tflite"))
    labels_path = Path(os.environ.get("MODEL_LABELS_PATH", model_dir / "class_names.json"))
    if not model_path.is_file() or not labels_path.is_file():
        raise ModelUnavailable("A trained classifier has not been installed yet.")

    try:
        from ai_edge_litert.interpreter import Interpreter
        labels = json.loads(labels_path.read_text(encoding="utf-8"))
        interpreter = Interpreter(model_path=str(model_path))
        interpreter.allocate_tensors()
        input_details = interpreter.get_input_details()[0]
        output_details = interpreter.get_output_details()[0]
    except Exception as exc:
        raise ModelUnavailable(f"The classifier could not be loaded: {exc}") from exc

    if not isinstance(labels, list) or len(labels) != output_details["shape"][-1]:
        raise ModelUnavailable("Model labels do not match the trained model outputs.")
    return interpreter, input_details, output_details, labels


def classify_with_openrouter(file):
    """Ask a configured vision model for a cautious, image-based screening result."""
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise ModelUnavailable("No trained classifier or vision API is configured.")

    from PIL import Image, UnidentifiedImageError
    from io import BytesIO

    try:
        image = Image.open(file.stream).convert("RGB")
        image.thumbnail((1024, 1024))
        image_buffer = BytesIO()
        image.save(image_buffer, format="JPEG", quality=85, optimize=True)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError("The selected file could not be read as an image.") from exc

    image_data = base64.b64encode(image_buffer.getvalue()).decode("ascii")
    prompt = (
        "Inspect this plant-leaf photo for visible disease signs. Return ONLY valid JSON with "
        "these string fields: condition, visual_signs, confidence_level. Use condition 'Unable to assess' "
        "if the crop or symptoms cannot be identified reliably. Distinguish visual observation from "
        "confirmed diagnosis; do not invent certainty or recommend pesticides. Mention image limitations."
    )
    payload = {
        "model": os.environ.get("OPENROUTER_MODEL", "google/gemini-2.5-flash"),
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_data}"}},
        ]}],
        "temperature": 0.1,
        "max_tokens": 300,
        "response_format": {"type": "json_object"},
    }
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://crop-ai-disease-prediction.vercel.app",
            "X-Title": "Crop AI Leaf Screening",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=55) as response:
            result = json.loads(response.read().decode("utf-8"))
        content = result["choices"][0]["message"]["content"]
        if isinstance(content, list):
            content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
        content = content.strip()
        if content.startswith("```"):
            content = content.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError:
            # Some vision providers ignore JSON mode. Return an explicit uncertain
            # result with their text rather than failing the entire upload.
            parsed = {
                "condition": "Unable to assess reliably",
                "visual_signs": content or "The vision model returned an empty response.",
                "confidence_level": "uncertain",
            }
        condition = str(parsed.get("condition", "Unable to assess")).strip()[:100]
        signs = str(parsed.get("visual_signs", "No clear visual signs were returned.")).strip()[:500]
        confidence = str(parsed.get("confidence_level", "uncertain")).strip()[:40]
        if not condition:
            condition = "Unable to assess"
        return condition, signs, confidence
    except urllib.error.HTTPError as exc:
        app.logger.warning("Vision provider returned HTTP %s", exc.code)
        if exc.code in (401, 403):
            message = "The vision API rejected its configured key. Check the OpenRouter key in Vercel settings."
        elif exc.code == 402:
            message = "The vision API account has insufficient credits. Check OpenRouter billing."
        elif exc.code == 429:
            message = "The vision API is rate-limited. Wait briefly and try again."
        elif exc.code in (400, 404):
            message = "The configured vision model rejected this request. Check the OPENROUTER_MODEL setting."
        else:
            message = "The vision provider is temporarily unavailable. Please try again later."
        raise RuntimeError(message) from exc
    except (urllib.error.URLError, TimeoutError, KeyError, IndexError, TypeError, ValueError) as exc:
        app.logger.warning("Vision provider request failed (%s)", type(exc).__name__)
        raise RuntimeError("The vision provider could not complete the image screening. Please try again later.") from exc

# ---------------- TRANSLATIONS ----------------
translations = {
    "en":{
        "title_upload":"Upload Image","predict":"Predict Disease","profile":"Profile","logout":"Logout",
        "dashboard":"Dashboard","drag_drop":"Drag & Drop Image Here","click_browse":"Click to Browse",
        "solution_title":"Solution","confidence":"Confidence","title_result":"Result",
        "feedback":"Your comments...","submit":"Submit","rating":"Rate your experience",
        "image":"Image","disease":"Disease","date":"Date"
    },
    "te":{
        "title_upload":"చిత్రాన్ని అప్‌లోడ్ చేయండి","predict":"వ్యాధిని గుర్తించండి","profile":"ప్రొఫైల్",
        "logout":"లాగ్ అవుట్","dashboard":"డాష్‌బోర్డ్","drag_drop":"చిత్రాన్ని డ్రాగ్ చేయండి",
        "click_browse":"బ్రౌజ్ చేయండి","solution_title":"పరిష్కారం","confidence":"నమ్మకం",
        "title_result":"ఫలితం","feedback":"మీ అభిప్రాయం","submit":"సబ్మిట్",
        "rating":"మీ అనుభవాన్ని రేట్ చేయండి","image":"చిత్రం","disease":"వ్యాధి","date":"తేదీ"
    },
    "hi":{
        "title_upload":"छवि अपलोड करें","predict":"रोग पहचानें","profile":"प्रोफ़ाइल",
        "logout":"लॉग आउट","dashboard":"डैशबोर्ड","drag_drop":"छवि ड्रैग करें",
        "click_browse":"ब्राउज़ करें","solution_title":"समाधान","confidence":"विश्वास",
        "title_result":"परिणाम","feedback":"अपनी प्रतिक्रिया","submit":"सबमिट",
        "rating":"अपने अनुभव को रेट करें","image":"छवि","disease":"रोग","date":"तारीख"
    }
}

# ---------------- DISEASE TRANSLATION ----------------
disease_translations = {
    "Leafsmut": {"en":"Leaf Smut","te":"ఆకు స్మట్","hi":"पत्ती स्मट"},
    "Bacterialblight": {"en":"Bacterial Blight","te":"బ్యాక్టీరియా బ్లైట్","hi":"बैक्टीरियल ब्लाइट"},
    "Brownspot": {"en":"Brown Spot","te":"బ్రౌన్ స్పాట్","hi":"ब्राउन स्पॉट"}
}

def get_text():
    return translations.get(session.get("lang","en"), translations["en"])

# ---------------- HOME ----------------
@app.route("/")
def home():
    return redirect("/upload")

# Compatibility routes now go straight into the app; no account is required.
@app.route("/login", methods=["GET", "POST"])
@app.route("/login_user", methods=["POST"])
@app.route("/register", methods=["GET", "POST"])
@app.route("/register_user", methods=["POST"])
@app.route("/forgot_password")
@app.route("/reset_password", methods=["POST"])
def authentication_disabled():
    return redirect("/upload")

# ---------------- PROFILE ----------------
@app.route("/profile")
@app.route("/update_profile", methods=["POST"])
def profile_disabled():
    return redirect("/upload")

# ---------------- NEW ANONYMOUS WORKSPACE ----------------
@app.route("/logout")
def new_workspace():
    session.clear()
    return redirect("/upload")

# ---------------- LANGUAGE ----------------
@app.route("/set_language/<lang>")
def set_language(lang):
    session["lang"] = lang
    return redirect(request.referrer or "/upload")

# ---------------- UPLOAD ----------------
@app.route("/upload")
def upload():
    return render_template("upload.html", text=get_text())

# ---------------- PREDICT ----------------
@app.route("/predict", methods=["POST"])
def predict():
    file = request.files.get("image")
    if not file or file.filename == "":
        return redirect("/upload")

    filename = secure_filename(file.filename)
    if not filename or "." not in filename:
        return render_template("error.html", message="Please upload a valid PNG, JPG, or JPEG image"), 400
    if filename.rsplit(".", 1)[1].lower() not in {"png", "jpg", "jpeg"}:
        return render_template("error.html", message="Please upload a PNG, JPG, or JPEG image"), 400

    ai_note = None
    confidence = None
    try:
        interpreter, input_details, output_details, class_names = load_classifier()
    except ModelUnavailable as exc:
        if not os.environ.get("OPENROUTER_API_KEY"):
            return render_template("model_unavailable.html", message=str(exc)), 503
        try:
            disease, visual_signs, confidence_level = classify_with_openrouter(file)
            ai_note = f"AI visual screening — {confidence_level} confidence. {visual_signs} This is not a confirmed diagnosis."
        except ValueError as exc:
            return render_template("error.html", message=str(exc)), 400
        except RuntimeError as exc:
            return render_template("error.html", message=str(exc)), 502
    else:
        try:
            import numpy as np
            from PIL import Image, UnidentifiedImageError

            image = Image.open(file.stream).convert("RGB").resize((224, 224))
            pixels = np.asarray(image, dtype=np.float32)
            input_tensor = np.expand_dims(pixels, axis=0).astype(input_details["dtype"])
            interpreter.set_tensor(input_details["index"], input_tensor)
            interpreter.invoke()
            scores = interpreter.get_tensor(output_details["index"])[0]
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            return render_template(
                "error.html", message="The selected file could not be read as an image. Please try another JPG or PNG."
            ), 400
        except Exception:
            app.logger.exception("Classifier inference failed")
            return render_template(
                "error.html", message="The classifier could not process this image. Please try another image."
            ), 500

        best_index = int(np.argmax(scores))
        disease = class_names[best_index]
        confidence = round(float(scores[best_index]) * 100, 2)

    # Vercel's deployment directory is read-only; write uploads only to /tmp.
    upload_folder = app.config["UPLOAD_FOLDER"]
    os.makedirs(upload_folder, exist_ok=True)
    file.stream.seek(0)
    file.save(os.path.join(upload_folder, filename))

    db.session.add(Prediction(
        user_email=current_visitor_id(),
        disease=disease,
        confidence=confidence,
        image=filename,
        date=datetime.now().strftime("%d-%m-%Y %H:%M")
    ))
    db.session.commit()

    session["result"] = {"disease": disease, "confidence": confidence, "image": filename, "ai_note": ai_note}
    return redirect("/result")

# ---------------- RESULT ----------------
@app.route("/result")
def result():
    data = session.get("result")
    if not data:
        return redirect("/upload")

    lang = session.get("lang","en")
    disease_name = disease_translations.get(data["disease"], {}).get(lang, data["disease"])

    return render_template("result.html",
        disease=data["disease"],
        disease_name=disease_name,
        confidence=data["confidence"],
        image=data["image"],
        ai_note=data.get("ai_note"),
        text=get_text()
    )

# ---------------- DASHBOARD ----------------
@app.route("/dashboard")
def dashboard():
    lang = session.get("lang","en")
    predictions = Prediction.query.filter_by(user_email=current_visitor_id()).all()

    for p in predictions:
        p.disease_name = disease_translations.get(p.disease, {}).get(lang, p.disease)

    return render_template("dashboard.html",
        data=predictions,
        feedbacks=Feedback.query.filter_by(user_email=current_visitor_id()).all(),
        text=get_text()
    )

# ---------------- FEEDBACK ----------------
@app.route("/feedback")
def feedback():
    return render_template("feedback.html", text=get_text())

@app.route("/submit_feedback", methods=["POST"])
def submit_feedback():
    db.session.add(Feedback(
        user_email=current_visitor_id(),
        comment=request.form.get("comment"),
        rating=int(request.form.get("rating", 5)),
        date=datetime.now().strftime("%d-%m-%Y %H:%M")
    ))
    db.session.commit()

    return redirect("/dashboard")

# ---------------- FILE ----------------
@app.route("/uploads/<filename>")
def uploaded_file(filename):
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)

# ---------------- RUN ----------------
if __name__ == "__main__":
    app.run(debug=True)