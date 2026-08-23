# Deployment Guide

## Why Vercel Fails

This project is a Streamlit dashboard. Vercel's Python runtime is for Python serverless functions and WSGI/ASGI apps such as Flask or FastAPI.

Vercel scans files such as `app.py` and expects one of these top-level variables:

- `app`
- `application`
- `handler`

This Streamlit file is started with:

```powershell
streamlit run app.py
```

Because of that, Vercel shows:

```text
Found app.py but it does not export a top-level "app", "application", or "handler" variable.
```

That error is expected for a normal Streamlit app. Do not deploy this project on Vercel unless you rewrite it as a Flask/FastAPI app.

## Recommended Option: Streamlit Community Cloud

1. Push this repository to GitHub.
2. Make sure these files are committed:
   - `app.py`
   - `requirements.txt`
   - `runtime.txt`
   - `models/skin_cancer_model.keras`
   - `models/cancer_binary_model.keras` if available
   - `models/class_names.txt`
3. Open Streamlit Community Cloud.
4. Create a new app from your GitHub repository.
5. Open Advanced settings.
6. Select Python 3.12.
7. Set main file path to:

```text
app.py
```

TensorFlow does not currently install on Python 3.14 in Streamlit Cloud. If the app was already created with Python 3.14, rebooting is not enough. Delete the app and redeploy it, then choose Python 3.12 in Advanced settings before clicking Deploy.

`runtime.txt` is included for platforms that read it, but Streamlit Community Cloud Python version should be selected from the deployment UI.

## Alternative Option: Render

This repo includes `render.yaml` and `Procfile`.

On Render:

1. Create a new Web Service from the GitHub repository.
2. Use Python environment.
3. Build command:

```text
pip install -r requirements.txt
```

4. Start command:

```text
streamlit run app.py --server.address 0.0.0.0 --server.port $PORT
```

## Fix The Git Submodule Warning

The repository currently contains a tracked nested submodule named `SkinCancerDetection`. Vercel warned:

```text
Failed to fetch one or more git submodules
```

If you do not need that nested repository, remove it from Git tracking before deploying:

```powershell
git rm --cached SkinCancerDetection
git commit -m "Remove broken nested submodule"
```

Only run that if you are sure the nested folder is not needed.
