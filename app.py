!pip install Flask werkzeug tensorflow numpy opencv-python Pillow pyngrok pdfkit flask-cors
!apt-get install -y wkhtmltopdf
# ==========================================================
#   SmartLung AI - Flask Backend (ViT PyTorch Version)
# ==========================================================


# --- Imports ---
import os
import uuid
import datetime
import base64
import sqlite3
import numpy as np
import cv2
import io
import csv
from functools import wraps
from PIL import Image

# --- PyTorch/timm imports ---
import torch
import timm
from torchvision import transforms

# --- Flask and other utilities ---
from flask import (
    Flask, render_template, request, redirect, url_for,
    session, flash, send_file, jsonify, Response
)
from werkzeug.security import generate_password_hash, check_password_hash
from pyngrok import ngrok
import pdfkit

# ---- Colab Drive (comment if NOT on Colab) ----
try:
    from google.colab import drive
    # Retry mounting with force_remount=True
    drive.mount('/content/drive', force_remount=True)
    print("Google Drive mounted successfully.")
except ImportError:
    print("Not running on Google Colab. Using local paths.")
except Exception as e:
    print(f"Error mounting Google Drive: {e}")


# ======================================
# Paths
# ======================================
# Adjust this root path if you are not running on Google Colab
project_root = '/content/drive/MyDrive/Smart_Lung_Cancer_Project'
db_path = os.path.join(project_root, 'database.db')
models_dir = os.path.join(project_root, 'trained_models')
template_folder = os.path.join(project_root, 'templates')
static_folder = os.path.join(project_root, 'static')
samples_folder = os.path.join(static_folder, 'images', 'samples')

# Create necessary directories
os.makedirs(static_folder, exist_ok=True)
os.makedirs(samples_folder, exist_ok=True)
os.makedirs(os.path.join(static_folder, 'avatars'), exist_ok=True)

# ======================================
#  Database Initialization
# ======================================
def init_db():
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    c.execute("""CREATE TABLE IF NOT EXISTS users(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL,
            full_name TEXT,
            email TEXT UNIQUE NOT NULL,
            avatar_url TEXT
    )""")
    c.execute("""CREATE TABLE IF NOT EXISTS predictions(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            date TEXT, model TEXT, prediction TEXT,
            confidence TEXT, image BLOB, heatmap BLOB,
            report_id TEXT UNIQUE NOT NULL,
            FOREIGN KEY(user_id) REFERENCES users(id)
    )""")
    # Add a demo user if one doesn't exist
    c.execute("SELECT id FROM users WHERE username = 'demo_user'")
    if c.fetchone() is None:
        demo_pw = generate_password_hash('demo123')
        c.execute("INSERT INTO users (username, password, full_name, email) VALUES (?, ?, ?, ?)",
                  ('demo_user', demo_pw, 'Demo User', 'demo@example.com'))
    conn.commit()
    conn.close()
    print("Database initialized successfully.")

# ======================================
# Model Loading and Utilities
# ======================================
VIT_MODEL_PATH = os.path.join(models_dir, 'ViT_Final_Report_Model.pth')
if not os.path.exists(VIT_MODEL_PATH):
    raise FileNotFoundError(f"Model file not found at {VIT_MODEL_PATH}")

MODEL_ARCH = 'vit_base_patch16_224'
MODEL_NAME = 'Vision Transformer'
CLASS_NAMES = ['Adenocarcinoma', 'Benign Tissue', 'Squamous Cell Carcinoma']
LAST_BLOCK_LAYER_NAME = 'blocks.11.norm1'

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

MODEL = timm.create_model(MODEL_ARCH, pretrained=False, num_classes=len(CLASS_NAMES))
MODEL.load_state_dict(torch.load(VIT_MODEL_PATH, map_location=device))
MODEL.to(device)
MODEL.eval()
print(f"{MODEL_ARCH} model loaded successfully.")

preprocess_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

class GradCam:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer_name = target_layer
        self.gradients = None
        self.activations = None
        self._register_hooks()

    def _register_hooks(self):
        target_layer = dict(self.model.named_modules()).get(self.target_layer_name)
        if target_layer is None:
            raise ValueError(f"Target layer {self.target_layer_name} not found in model.")

        def forward_hook(module, input, output): self.activations = output
        def backward_hook(module, grad_in, grad_out): self.gradients = grad_out[0]

        target_layer.register_forward_hook(forward_hook)
        target_layer.register_backward_hook(backward_hook)

    def __call__(self, input_tensor):
        self.model.zero_grad()
        output = self.model(input_tensor)
        class_idx = output.argmax(dim=1).item()
        score = output[:, class_idx]
        score.backward()

        if self.gradients is None or self.activations is None:
            raise RuntimeError("Hooks did not capture gradients or activations.")

        activations = self.activations.detach()[0, 1:] # Skip CLS token for ViT
        gradients = self.gradients.detach()[0, 1:]   # Skip CLS token for ViT

        weights = torch.mean(gradients, dim=0)
        cam = torch.einsum('c, nc -> n', weights, activations)
        cam = cam.reshape(14, 14) # 224/16=14
        cam = cam.clamp(min=0)
        cam -= cam.min()
        cam /= (cam.max() + 1e-7)
        return cam.cpu().numpy()

grad_cam_generator = GradCam(MODEL, LAST_BLOCK_LAYER_NAME)

def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            flash("Please log in to access this page.", "warning")
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

def overlay_heatmap(pil_img, heat):
    original_rgb = np.array(pil_img.convert('RGB'))
    hmap = cv2.resize(heat, (original_rgb.shape[1], original_rgb.shape[0]))
    hmap = np.uint8(255 * hmap)
    hmap = cv2.applyColorMap(hmap, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(original_rgb, 0.6, hmap, 0.4, 0)
    ok, buf = cv2.imencode(".jpeg", cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok: raise RuntimeError("Failed to encode heatmap overlay")
    return base64.b64encode(buf.tobytes()).decode('utf-8'), buf.tobytes()

def predict_on_image(pil_img):
    tensor = preprocess_transform(pil_img).unsqueeze(0).to(device)

    with torch.no_grad():
        preds = MODEL(tensor)
        probs = torch.nn.functional.softmax(preds, dim=1)

    conf_val, idx = torch.max(probs, 1)
    pred_name = CLASS_NAMES[idx.item()]

    heat = grad_cam_generator(tensor)
    heat_b64, heat_bytes = overlay_heatmap(pil_img, heat)

    img_byte_arr = io.BytesIO()
    pil_img.save(img_byte_arr, format='JPEG', quality=95)
    orig_bytes = img_byte_arr.getvalue()
    orig_b64 = base64.b64encode(orig_bytes).decode('utf-8')

    return pred_name, conf_val.item() * 100.0, heat_b64, orig_b64, orig_bytes, heat_bytes

# ======================================
# Flask Setup
# ======================================
app = Flask(__name__, template_folder=template_folder, static_folder=static_folder)
app.secret_key = os.urandom(24)

# ======================================
# Main, Auth & Profile Routes
# ======================================
@app.route("/")
def home(): return render_template("home.html")
@app.route("/demo")
def demo(): return render_template("demo.html")
@app.route("/guidelines")
@login_required
def guidelines(): return render_template("guidelines.html")

@app.route("/register", methods=['GET', 'POST'])
def register():
    if request.method == "POST":
        hashed_pw = generate_password_hash(request.form.get('password'))
        try:
            with sqlite3.connect(db_path) as conn:
                cur = conn.cursor()
                cur.execute("INSERT INTO users (full_name, email, username, password) VALUES (?, ?, ?, ?)",
                            (request.form.get('full_name'), request.form.get('email'), request.form.get('username'), hashed_pw))
                conn.commit()
            flash("Registration successful! Please log in.", "success")
            return redirect(url_for('login'))
        except sqlite3.IntegrityError:
            flash("Username or email already exists.", "danger")
    return render_template("register.html")

@app.route("/login", methods=['GET', 'POST'])
def login():
    if request.method == "POST":
        with sqlite3.connect(db_path) as conn:
            conn.row_factory = sqlite3.Row
            cur = conn.cursor()
            cur.execute("SELECT * FROM users WHERE username = ?", (request.form.get('username'),))
            user = cur.fetchone()
        if user and check_password_hash(user['password'], request.form.get('password')):
            session['user_id'] = user['id']
            session['username'] = user['username']
            return redirect(url_for('home'))
        else:
            flash("Invalid username or password.", "danger")
    return render_template("login.html")

@app.route("/logout")
def logout():
    session.clear()
    flash("You have been logged out.", "info")
    return redirect(url_for('login'))

@app.route("/profile", methods=['GET', 'POST'])
@login_required
def profile():
    user_id = session['user_id']
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        if request.method == 'POST':
            cur.execute("UPDATE users SET full_name=?, email=? WHERE id=?",
                        (request.form.get('full_name'), request.form.get('email'), user_id))
            if 'avatar' in request.files:
                avatar_file = request.files['avatar']
                if avatar_file and avatar_file.filename != '':
                    filename = f"avatar_{user_id}.jpg"
                    avatar_path = os.path.join(static_folder, 'avatars', filename)
                    Image.open(avatar_file).convert("RGB").resize((128, 128)).save(avatar_path, "JPEG", quality=85)
                    db_avatar_path = f"avatars/{filename}"
                    cur.execute("UPDATE users SET avatar_url=? WHERE id=?", (db_avatar_path, user_id))
            conn.commit()
            flash("Profile updated successfully.", "success")
            return redirect(url_for('profile'))

        cur.execute("SELECT * FROM users WHERE id=?", (user_id,))
        user = cur.fetchone()
        cur.execute("SELECT * FROM predictions WHERE user_id=? ORDER BY date DESC", (user_id,))
        activity_rows = cur.fetchall()

    return render_template("profile.html", user=user, activity=activity_rows)

@app.route("/change_password", methods=['POST'])
@login_required
def change_password():
    user_id = session['user_id']
    if request.form.get('new_password') != request.form.get('confirm_new_password'):
        flash("New passwords do not match.", "danger")
        return redirect(url_for('profile'))

    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        cur.execute("SELECT password FROM users WHERE id = ?", (user_id,))
        user = cur.fetchone()

        if not user or not check_password_hash(user['password'], request.form.get('current_password')):
            flash("Incorrect current password.", "danger")
            return redirect(url_for('profile'))

        new_hashed_password = generate_password_hash(request.form.get('new_password'))
        cur.execute("UPDATE users SET password = ? WHERE id = ?", (new_hashed_password, user_id))
        conn.commit()

    flash("Password updated successfully.", "success")
    return redirect(url_for('profile'))

# ======================================
# Prediction & Data Management Routes
# ======================================
@app.route("/upload", methods=['GET', 'POST'])
@login_required
def upload_page():
    if request.method == "POST":
        file = request.files.get('file')
        if not file or file.filename == '':
            return jsonify({"error": "No file selected"}), 400

        try:
            pil_img = Image.open(file).convert("RGB")
            pred_name, conf_val, heat_b64, orig_b64, orig_bytes, heat_bytes = predict_on_image(pil_img)

            report_id = str(uuid.uuid4())
            with sqlite3.connect(db_path) as conn:
                cur = conn.cursor()
                cur.execute(
                    "INSERT INTO predictions (user_id, date, model, prediction, confidence, image, heatmap, report_id) VALUES (?,?,?,?,?,?,?,?)",
                    (session['user_id'], datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), MODEL_NAME,
                     pred_name, f"{conf_val:.2f}", orig_bytes, heat_bytes, report_id)
                )
                conn.commit()

            return jsonify({
                "prediction": pred_name, "confidence": f"{conf_val:.2f}", "heatmap": heat_b64,
                "original_image": orig_b64, "report_id": report_id
            })
        except Exception as e:
            return jsonify({"error": f"An error occurred during analysis: {str(e)}"}), 500

    return render_template("upload.html")

@app.route("/predict_sample/<path:filename>")
def predict_sample(filename):
    img_path = os.path.join(samples_folder, os.path.basename(filename))
    if not os.path.isfile(img_path):
        return jsonify({'error': 'Sample not found'}), 404
    try:
        pil_img = Image.open(img_path).convert("RGB")
        pred_name, conf_val, heat_b64, _, _, _ = predict_on_image(pil_img)
        return jsonify({"prediction": pred_name, "confidence": round(conf_val, 2), "heatmap_image": heat_b64})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route("/history")
@login_required
def history_page():
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        cur.execute("SELECT id, report_id, date, prediction, confidence, model, image, heatmap FROM predictions WHERE user_id=? ORDER BY date DESC", (session['user_id'],))
        rows = cur.fetchall()

    history_list = []
    for row in rows:
        row_dict = dict(row)
        row_dict['image'] = base64.b64encode(row_dict['image']).decode('utf-8')
        row_dict['heatmap'] = base64.b64encode(row_dict['heatmap']).decode('utf-8')
        history_list.append(row_dict)

    return render_template("history.html", history=history_list)

@app.route("/delete_predictions", methods=['POST'])
@login_required
def delete_predictions():
    prediction_ids = request.get_json().get('ids', [])
    if not prediction_ids:
        return jsonify({"error": "No IDs provided"}), 400

    with sqlite3.connect(db_path) as conn:
        cur = conn.cursor()
        placeholders = ','.join('?' for _ in prediction_ids)
        cur.execute(f"DELETE FROM predictions WHERE id IN ({placeholders}) AND user_id = ?",
                    prediction_ids + [session['user_id']])
        conn.commit()
        rows_deleted = cur.rowcount

    flash(f"{rows_deleted} prediction(s) deleted successfully.", "success")
    return jsonify({"message": f"{rows_deleted} items deleted"}), 200

@app.route("/download_csv")
@login_required
def download_csv():
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        cur.execute("SELECT date, prediction, confidence, model, report_id FROM predictions WHERE user_id=? ORDER BY date DESC", (session['user_id'],))
        rows = cur.fetchall()

    si = io.StringIO()
    cw = csv.writer(si)
    if rows:
        cw.writerow(rows[0].keys())
        cw.writerows([tuple(row) for row in rows])

    return Response(si.getvalue(), mimetype="text/csv", headers={"Content-disposition": "attachment; filename=prediction_history.csv"})

@app.route("/download_report/<report_id>")
@login_required
def download_report(report_id):
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        cur.execute("SELECT * FROM predictions WHERE report_id=? AND user_id=?", (report_id, session['user_id']))
        row = cur.fetchone()
    if not row:
        flash("Report not found.", "danger")
        return redirect(url_for('history_page'))

    data = {
        'username': session.get('username'),
        'date': row['date'], 'prediction': row['prediction'], 'confidence': row['confidence'],
        'model': row['model'], 'report_id': report_id,
        'image': base64.b64encode(row['image']).decode(),
        'heatmap': base64.b64encode(row['heatmap']).decode()
    }

    html = render_template("report_template.html", data=data)

    pdf_path = os.path.join(static_folder, f"{report_id}.pdf")

    try:
        pdfkit.from_string(html, pdf_path, options={"enable-local-file-access": ""})
        return send_file(pdf_path, as_attachment=True, download_name=f"SmartLung_Report_{report_id[:8]}.pdf")
    except Exception as e:
        flash(f"Could not generate PDF. Ensure wkhtmltopdf is installed. Error: {e}", "danger")
        return redirect(url_for('history_page'))
    finally:
        if os.path.exists(pdf_path):
            os.remove(pdf_path)

# ======================================
# NGROK & App Execution
# ======================================
if __name__ == "__main__":
    init_db()
    try:
        authtoken = os.environ.get("NGROK_AUTHTOKEN")  # set this in your environment, do NOT hardcode
        if authtoken:
            ngrok.set_auth_token(authtoken)
            public_url = ngrok.connect(5000)
            print(" * Public URL:", public_url)
        else:
            print(" * No Ngrok token found. Running locally.")
    except Exception as e:
        print(f" * Ngrok not initialized. Error: {e}")

    app.run(port=5000, debug=False, use_reloader=False)
