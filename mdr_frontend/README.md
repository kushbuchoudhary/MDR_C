# 🏥 MDR AI Patient Face Detection & Contact Risk Tracking System

A **production-ready**, hospital-grade AI surveillance platform for detecting MDR (Multi-Drug Resistant) patients, tracking close contacts, and predicting infection risk in real time.

---

## ✨ Features

| Category | Details |
|---|---|
| **Authentication** | Login / Signup, password hashing, session + JWT, role-based access |
| **Roles** | Admin · Doctor · Viewer |
| **Face Recognition** | FaceNet embeddings — raw images never stored |
| **Person Detection** | YOLOv8 nano — fast, accurate |
| **Multi-Person Tracking** | DeepSORT — persistent track IDs across frames |
| **Contact Detection** | Distance + duration thresholds, zone multipliers |
| **Risk Prediction** | Random Forest (default) or XGBoost (auto if installed) |
| **Explainability** | SHAP top-4 reasons per prediction |
| **Alerts** | Real-time dashboard popups + email (SMTP optional) |
| **Reports** | CSV + PDF download with hospital branding |
| **Dashboard** | Chart.js doughnut + radar + line charts, live SocketIO updates |
| **Live Feed** | Webcam via browser WebRTC |

---

## 🚀 Quick Start (Local)

### 1. Clone & enter directory
```bash
git clone <your-repo-url>
cd mdr_ai_system
```

### 2. Create a virtual environment
```bash
python -m venv venv
source venv/bin/activate        # Linux / Mac
venv\Scripts\activate           # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```
> ⚠️ First install may take a few minutes (PyTorch + YOLO download).

### 4. Configure environment
```bash
cp .env.example .env
# Edit .env with your MongoDB URI and secret keys
```

### 5. Start MongoDB
```bash
# Local MongoDB
mongod --dbpath /data/db

# OR use MongoDB Atlas — paste the connection string in .env
```

### 6. Run the app
```bash
python run.py
```
Open **http://localhost:5000** — you'll see the login page.

---

## 🌐 Environment Variables

| Variable | Description | Default |
|---|---|---|
| `SECRET_KEY` | Flask session secret | *(change this!)* |
| `JWT_SECRET_KEY` | JWT signing key | *(change this!)* |
| `MONGO_URI` | MongoDB connection string | `mongodb://localhost:27017/mdr_ai_system` |
| `HOSPITAL_NAME` | Displayed in reports | `MedGuard Hospital` |
| `MAIL_USERNAME` | Gmail / SMTP username | *(optional)* |
| `MAIL_PASSWORD` | App password | *(optional)* |
| `ALERT_EMAIL_TO` | Alert recipient email | *(optional)* |
| `PORT` | Server port | `5000` |

---

## 🗄️ MongoDB Setup

**Local:**
```
MONGO_URI=mongodb://localhost:27017/mdr_ai_system
```

**Atlas (free tier):**
1. Create cluster at https://cloud.mongodb.com
2. Add a database user
3. Whitelist your IP
4. Copy the connection string
```
MONGO_URI=mongodb+srv://username:password@cluster0.abc123.mongodb.net/mdr_ai_system
```

---

## ☁️ Deploy to Render

1. Push code to GitHub
2. New Web Service → connect repo
3. Build command: `pip install -r requirements.txt`
4. Start command: `gunicorn run:app --worker-class eventlet -w 1`
5. Add environment variables in the Render dashboard
6. Deploy ✅

## ☁️ Deploy to Railway

```bash
railway login
railway init
railway up
```
Set environment variables via Railway dashboard.

---

## 📁 Project Structure

```
mdr_ai_system/
├── app.py              # Flask factory
├── run.py              # Entry point
├── config.py           # Configuration classes
├── requirements.txt
├── Procfile            # Gunicorn command
├── runtime.txt         # Python version
├── .env.example
│
├── models/             # MongoDB document models + ML wrapper
│   ├── user_model.py
│   ├── patient_model.py
│   ├── contact_model.py
│   └── ml_model.py
│
├── routes/             # Flask Blueprints
│   ├── auth_routes.py
│   ├── dashboard_routes.py
│   ├── admin_routes.py
│   ├── report_routes.py
│   └── api_routes.py
│
├── services/           # Business logic
│   ├── face_service.py
│   ├── detect_service.py
│   ├── tracking_service.py
│   ├── contact_service.py
│   ├── risk_service.py
│   ├── alert_service.py
│   ├── report_service.py
│   └── storage_service.py
│
├── utils/
│   ├── decorators.py   # Role-based access
│   ├── helpers.py
│   ├── logger.py
│   └── security.py
│
├── templates/          # Jinja2 HTML templates
└── static/             # CSS, JS, uploads, exports
```

---

## 🧠 ML Model

- **Default**: `RandomForestClassifier` (200 trees, balanced class weight)
- **Auto-upgrade**: If `xgboost` is installed, XGBoostClassifier is used automatically
- **Training**: Synthetic data on first launch; retrains when real data accumulates
- **Metrics**: Accuracy, Precision, Recall, F1, ROC AUC (shown on admin dashboard)
- **Explainability**: SHAP top-4 feature importances per prediction

---

## 🔐 Security Notes

- Passwords are hashed with `bcrypt`
- CSRF tokens on all forms
- Face images are deleted immediately after embedding generation
- JWT for API endpoints
- Role decorators on all sensitive routes
- Never commit your `.env` file

---

## 📋 First-Time Setup Checklist

- [ ] Copy `.env.example` → `.env` and fill in values
- [ ] Start MongoDB (local or Atlas)
- [ ] `pip install -r requirements.txt`
- [ ] `python run.py`
- [ ] Visit `http://localhost:5000/auth/signup`
- [ ] Create an **Admin** account
- [ ] Register MDR patients via Dashboard → Register Patient
- [ ] Visit Admin Panel → Retrain Model

---

## 📜 License

For educational and hospital internal use. Not for commercial redistribution.
