# Deploying SceneScope AI (Vercel + Railway)

This folder (`firewatch/`) is self-contained and ready to push to its **own GitHub repository** (so unrelated workspace files and `read.txt` are never uploaded).

## 1. Push `firewatch/` to a new GitHub repo

Create an empty repository on GitHub (for example `scenescope-ai`), then run inside `firewatch/`:

```powershell
cd "D:\DRONE - Copy\DRONE\firewatch"
git init
git add .
git commit -m "Prepare SceneScope AI for Vercel + Railway deployment"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo>.git
git push -u origin main
```

Included weights in `models/` total ~36 MB (`yolov8n.pt`, `fire_best.pt`, `gun_best.pt`, `injury_best.pt`, `numberplate_best.pt`, `currency_best.pt`), each ~6 MB — well under GitHub's 100 MB per-file limit.

## 2. Deploy the Backend on Railway

1. Go to [railway.app](https://railway.app) → **New Project** → **Deploy from GitHub repo** → select your repo.
2. Keep **Root Directory** blank (`/`). Railway automatically detects `railway.json` and builds `Dockerfile` (CPU-only PyTorch + FastAPI + Uvicorn + all 6 `.pt` models, 1 replica, health check at `/api/health`).
3. Under **Settings → Networking**, click **Generate Domain** to get a public HTTPS URL like `https://<your-backend>.up.railway.app`.
4. Under **Variables**, add:
   - `ALLOWED_ORIGINS` = `https://<your-frontend>.vercel.app` (set this after Step 3, then redeploy — no trailing slash)
   - Optional Gemini note (backend only, never put keys in Vercel):
     - `AI_SECOND_OPINION_ENABLED` = `true`
     - `GEMINI_API_KEY` = `<your-rotated-google-ai-studio-key>`
     - `GEMINI_MODEL` = `gemini-3.5-flash-lite`
5. Open `https://<your-backend>.up.railway.app/api/health` and verify `"status": "ready"` and the models show `"available": true`.

## 3. Deploy the Frontend on Vercel

1. Go to [vercel.com](https://vercel.com) → **Add New → Project** → import the **same** GitHub repo.
2. Set **Root Directory** to `frontend` (Framework Preset: **Vite**, Build Command: `npm run build`, Output Directory: `dist`).
3. Under **Environment Variables**, add:
   - `VITE_API_BASE` = `https://<your-backend>.up.railway.app` (exact Railway URL, no trailing slash)
4. Click **Deploy**.
5. Copy the resulting `https://<your-frontend>.vercel.app` URL and paste it into Railway's `ALLOWED_ORIGINS` variable (Step 2.4), then let Railway redeploy.

## 4. Quick Presentation Checklist

- Open `https://<your-frontend>.vercel.app` and confirm the backend status shows ready (no CORS / unreachable error).
- Test one image and one short video **before** presenting so the YOLO weights are already warm in memory.
- Remember: `numReplicas` is set to `1` in `railway.json` because jobs are stored in memory (`app.state.jobs`) and evidence files live under `/app/data` for `JOB_TTL_MINUTES` (default 60 min).
