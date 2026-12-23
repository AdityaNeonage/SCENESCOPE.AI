# Deploying SceneScope AI (Vercel Only)

Everything (React frontend + FastAPI/YOLO backend + all 6 `.pt` models) runs inside **one Vercel project** — no Railway, no Docker, no separate server.

## 1. Push `firewatch/` to GitHub

```powershell
cd "D:\DRONE - Copy\DRONE\firewatch"
git init
git add .
git commit -m "SceneScope AI all-in-one Vercel deployment"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo>.git
git push -u origin main
```

## 2. Import into Vercel (one project, one link)

1. Go to [vercel.com/new](https://vercel.com/new) and import your repo.
2. Leave **Root Directory** blank (`/`). Vercel automatically reads `vercel.json` and `pyproject.toml`.
3. Under **Environment Variables**, add:
   - `VERCEL_SUPPORT_LARGE_FUNCTIONS` = `1` *(required so PyTorch + YOLO fit above the default 500 MB limit)*
   - *(Optional Gemini note)*: `AI_SECOND_OPINION_ENABLED` = `true`, `GEMINI_API_KEY` = `<your-key>`, `GEMINI_MODEL` = `gemini-3.5-flash-lite`
   - Do **NOT** set `VITE_API_BASE` — the frontend automatically calls `/api/...` on the same Vercel link.
4. Click **Deploy**.
5. Open your `https://<your-project>.vercel.app` link.

The Vercel dependency manifest pins `opencv-python-headless==4.12.0.88` and excludes Ultralytics' GUI-enabled `opencv-python` dependency. Keep that pairing when updating dependencies: the 4.13.0.90 headless wheel can fail to import in Linux serverless environments that lack `libxcb.so.1`.

## Important limits on Vercel

- **Upload size:** up to **4 MB** per image/clip (Vercel's hard edge limit is 4.5 MB). Use compressed short clips or still images for demos.
- **Cold starts & RAM:** first analysis after idle loads PyTorch/YOLO on CPU (takes longer than local GPU). Vercel Hobby provides fixed 2 GB RAM / 1 vCPU and 300 s max duration.
