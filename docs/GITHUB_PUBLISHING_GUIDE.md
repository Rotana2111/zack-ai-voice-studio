# GitHub Repository & Release Publishing Guide — ZACK AI VOICE STUDIO

This repository is pre-configured with `.gitignore`, `README.md`, `CHANGELOG.md`, `requirements-gpu.txt`, `requirements-cpu.txt`, and `.github/workflows/build-windows.yml`.

All 164 repository source/config/documentation files were scanned for secrets (**0 hits**). Large model checkpoints (`models/`), virtual environments (`.venv/`), user projects (`Projects/`), exports (`Exports/`), logs (`logs/`), and local `config/settings.json` are excluded via `.gitignore`.

---

## 1. Install Git and GitHub CLI (Windows)

`git` and `gh` are not currently installed on this PC. Install them cleanly via Winget:

```powershell
winget install --id Git.Git -e --source winget
winget install --id GitHub.cli -e --source winget
```

Restart PowerShell after installation, then configure your Git identity:

```powershell
git config --global user.name "Your Name"
git config --global user.email "your-email@example.com"
```

---

## 2. Authenticate Securely with GitHub

Never paste tokens or passwords into source code or config files. Use interactive OAuth login:

```powershell
gh auth login
```

Choose **GitHub.com → HTTPS → Login with a web browser**.

---

## 3. Initialize, Review, Commit & Publish `zack-ai-voice-studio`

```powershell
cd D:\Tools\ZACK_AI_VOICE_STUDIO

git init -b main
git status --short
```

Verify that `.venv/`, `models/`, `Projects/`, `Exports/`, `VoiceLibrary/`, `build/`, `dist/`, `release/`, and `config/settings.json` do **NOT** appear in `git status`. Then commit and create the GitHub repository:

```powershell
git add .
git commit -m "Release ZACK AI VOICE STUDIO v2.0.0 (Windows EXE, Installer, CI & Docs)"

# Create repository on your GitHub account and push main
gh repo create zack-ai-voice-studio --public --source=. --remote=origin --push
```

---

## 4. Publish GitHub Release `v2.0.0`

### Option A — Automated Build via GitHub Actions (Recommended)
Tagging and pushing `v2.0.0` automatically triggers `.github/workflows/build-windows.yml` to run all 18 tests, build both **CPU Edition** and **GPU Edition**, compile the Windows installer, generate `SHA256SUMS.txt`, and publish the GitHub Release:

```powershell
git tag -a v2.0.0 -m "ZACK AI VOICE STUDIO v2.0.0"
git push origin v2.0.0
```

### Option B — Upload Local Built Installer Directly (Note GitHub's 2 GB per-file Release Limit)
> **Note:** GitHub Releases enforces a **2 GiB maximum per individual uploaded asset**. Because the GPU CUDA 12.1 installer data slice (`ZACK_AI_VOICE_STUDIO_SETUP-1.bin`) is `2.39 GB`, either split into 1.9 GB slices (`DiskSliceSize=1900000000` in `installer/zack_ai_voice_studio.iss`) before uploading to GitHub Releases, or host the GPU CUDA slice on Hugging Face / cloud mirror and attach the **CPU Edition** + installer manifest + `SHA256SUMS.txt` directly to the GitHub Release:

```powershell
gh release create v2.0.0 `
  release\ZACK_AI_VOICE_STUDIO\SHA256SUMS.txt `
  release\ZACK_AI_VOICE_STUDIO\Documentation\Installation_Guide.pdf `
  release\ZACK_AI_VOICE_STUDIO\Documentation\User_Guide.pdf `
  release\ZACK_AI_VOICE_STUDIO\Documentation\Troubleshooting.pdf `
  --title "ZACK AI VOICE STUDIO v2.0.0" `
  --notes-file CHANGELOG.md
```
