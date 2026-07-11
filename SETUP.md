# 🚀 Setup & Deployment Guide

## Step 1: Add Your Gemini API Key

1. Get a free key at: https://aistudio.google.com/app/apikey
2. Copy `.env.example` → `.env` in the project folder
3. Open `.env` and replace the placeholder:
   ```
   GOOGLE_API_KEY=AIzaSy...your_actual_key_here
   ```

---

## Step 2: Activate Virtual Environment

**Windows (PowerShell):**
```powershell
cd "F:\RAG model"
venv\Scripts\activate
```

You should see `(venv)` in your terminal.

---

## Step 3: Test the Pipeline

```bash
python test_pipeline.py
```

If this prints an answer — everything works! ✅

---

## Step 4: Run the App

```bash
streamlit run app.py
```

Open http://localhost:8501 in your browser.

---

## Step 5: Push to GitHub

### Option A: Using the helper script (easiest)

1. Get a GitHub Personal Access Token:
   - Go to: https://github.com/settings/tokens/new
   - Note: "DocuMind deploy"
   - Expiration: 90 days
   - Scopes: ✅ repo (all)
   - Click "Generate token" and COPY it

2. Run:
   ```bash
   python create_github_repo.py --token YOUR_TOKEN_HERE
   ```

### Option B: Manual steps

1. Create repo at https://github.com/new
   - Name: `documind`
   - Public, no README (we have one already)
   - Click "Create repository"

2. In terminal:
   ```bash
   git remote add origin https://github.com/YOUR_USERNAME/documind.git
   git push -u origin main
   ```
   (Use your GitHub username and password/token when prompted)

---

## Step 6: Deploy on Streamlit Cloud (Free)

1. Go to https://share.streamlit.io
2. Sign in with GitHub
3. Click "New app"
4. Repository: `YOUR_USERNAME/documind`
5. Branch: `main`
6. Main file: `app.py`
7. Click "Advanced settings" → Secrets → add:
   ```toml
   GOOGLE_API_KEY = "AIzaSy...your_key"
   ```
8. Click "Deploy" → get your public URL!

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| `GOOGLE_API_KEY not found` | Check `.env` file exists and key is correct |
| `ModuleNotFoundError` | Make sure venv is activated: `venv\Scripts\activate` |
| App very slow on first run | Embedding model downloading (90 MB, one-time only) |
| ChromaDB error | Click "♻️ Reset All" in the app sidebar |
| Streamlit Cloud error | Add `GOOGLE_API_KEY` in Secrets dashboard |
