# Deploy the app on Render (Streamlit web service)

The app is already prepared: `render.yaml`, `.python-version`,
`requirements.txt` (runtime only) and a start command that uses `$PORT`.
`artifacts/model_bundle.joblib` is committed, so the build needs no data.

You do the steps below. Nothing here has been deployed or pushed.

---

## 0. Before you start (once, on your machine)

The project folder is not a git repository yet. Create one, then check what git
will upload:

```bash
git init -b main
```

This folder also contains files from a different project (BillShield: `src/`,
`package.json`, `node_modules/`, `index.html`, `BILLSHIELD.md`, ...). Add only
the ML project, not everything:

```bash
git add .gitignore .python-version .renderignore requirements.txt requirements-dev.txt \
        render.yaml DEPLOY_RENDER.md README.md run_local.bat \
        config depression_speech app scripts tests docs deck deploy.json \
        artifacts/model_bundle.joblib artifacts/reports/metrics.json artifacts/reports/metrics.md
git status --short          # review this list
```

**Check this list before committing.** It must not contain any `*.wav`, `*.zip`,
`data/`, `artifacts/feature_cache/`, `artifacts/archive/`, `.run/`, `.venv/`,
`node_modules/` or `vercel/`. If it does, fix `.gitignore` first.

Then:

```bash
git commit -m "Depression severity from speech: cleaned pipeline, tests, deploy config"
```

Create a **private** GitHub repository (do not make it public: the licence of
DAIC-WOZ is restrictive, and the repository history may mention it):

```bash
git remote add origin https://github.com/<you>/<repo>.git
git push -u origin main
```

## 1. Create the service on Render

Option A - Blueprint (uses `render.yaml`):

1. Sign in at <https://dashboard.render.com>.
2. **New +** → **Blueprint**.
3. Connect GitHub, choose the private repository, branch `main`.
4. Render reads `render.yaml` and shows one web service
   `depression-speech-phq8`. Confirm build command
   `pip install -r requirements.txt` and the start command with `$PORT`.
5. Click **Apply**.

Option B - manual web service:

1. **New +** → **Web Service**.
2. Repository, branch `main`, region closest to you.
3. Runtime **Python 3**, build command `pip install -r requirements.txt`.
4. Start command:
   ```
   streamlit run app/streamlit_app.py --server.address 0.0.0.0 --server.port $PORT --server.headless true --server.maxUploadSize 50 --browser.gatherUsageStats false
   ```
5. Instance type: Free is fine for a demo but sleeps after idle; Starter gives a
   smoother demo.
6. Health check path: `/_stcore/health`.
7. Environment variables:
   - `PYTHON_VERSION` = `3.12.5` (Render also reads `.python-version`).
   - `MAX_AUDIO_SECONDS` = `240` on the free plan. This is the longest accepted
     upload. Raise it on Starter, e.g. `1200`.
   - `APP_PASSWORD` (optional). Set it to lock the app behind a password box.
     Leave it unset for an open app. The Blueprint marks it `sync: false`,
     so you set the value in the dashboard, never in the file.
8. **Create Web Service**.

The first build takes roughly 5-10 minutes (numpy, scipy, librosa, streamlit
wheels). Watch the log; the app is up when you see the health check pass.

## 2. Post-deploy checklist

1. Open `https://<service>.onrender.com/_stcore/health` → expect `ok`.
2. Open `https://<service>.onrender.com/` → the page must show the title, the
   disclaimer and the sidebar with *Algorithm: elasticnet*, *Sessions used: 57*,
   *Held-out accuracy* and the "severe cases are underestimated" panel.
3. Upload one of your own recordings, **at least 3 minutes long** (shorter clips
   are refused on purpose). Check:
   - the estimate and the PHQ-8 band,
   - the threshold sentence,
   - "Typical error on held-out data ± 6.6 (MAE, n = 6)",
   - the vocal-tone table with a filled **Plain English** column,
   - no mood or emotion label anywhere.
4. Expect a **slow first response after idle** on the free plan (cold start of
   30-60 s). That is normal.

## 2b. Memory (measured on this machine, `scripts/measure_prediction.py`)

| Situation | Peak memory of one prediction |
|---|---|
| Imports + model bundle loaded | 159 MB |
| 5-minute clip | 453 MB |
| 10-minute clip | 677 MB |
| 20-minute clip | 1123 MB |

Wall time for a 20-minute file: about 14-17 s.

* **Free plan (512 MB):** upload 3-5 minute clips. A full 20-minute interview
  will run out of memory.
* **Starter plan (2 GB):** any interview-length file works.
* No feature definitions were changed to save memory; the cost is linear in
  analysed audio length, mostly inside librosa's pitch tracker.

## 3. Redeploy

Push to `main`; Render rebuilds automatically:

```bash
git add -A && git commit -m "change" && git push
```

In the dashboard you can also press **Manual Deploy → Deploy latest commit**.

## 4. Roll back

* Dashboard → your service → **Deploys** → pick an earlier successful deploy →
  **Redeploy**.
* Or revert the commit (`git revert <sha>`) and push.

## 5. After the demo

* Free services sleep; nothing to clean up.
* Remove the local Windows scheduled task that starts the app on your laptop:

```bash
schtasks /Delete /TN "DepressionSpeechLocal" /F
```

* If you want to stop paying for Starter, downgrade or suspend the service in
  the dashboard.

## 6. Notes and limits

* Do **not** deploy `vercel/` - it is the old Random Forest export. It is
  excluded by `.gitignore` and `.renderignore`, and Render only installs
  `requirements.txt` and starts the Streamlit app.
* The deployed app does not need `data/` or any absolute Windows path. The
  config default is `data/daic_woz`, and training commands accept
  `DEPRESSION_DATASET_ROOT` for your local corpus.
* Uploads are capped at 50 MB and deleted after scoring.
* If the model bundle were missing, the app shows a setup message instead of a
  stack trace.
