# Deploying to a permanent public link (Hugging Face Spaces)

This gives you a free, always-on, permanent URL like
`https://huggingface.co/spaces/<your-username>/ntsb-narrative-intelligence`
that anyone can open. It runs on CPU (16 GB RAM, 2 vCPU on the free tier) — enough
for this pipeline, including torch + the MiniLM embedding model.

No Docker, Homebrew, or git-lfs needed on your machine — the `huggingface_hub`
uploader handles the large model files for you, and Hugging Face builds the
Docker image on its own servers.

---

## Step 1 — Create a free Hugging Face account + token

1. Sign up at https://huggingface.co/join
2. Create an access token: https://huggingface.co/settings/tokens
   → "New token" → type **Write** → copy it.

## Step 2 — Create the Space (in the browser)

1. Go to https://huggingface.co/new-space
2. **Owner**: you · **Space name**: `ntsb-narrative-intelligence`
3. **SDK**: choose **Docker** → **Blank**
4. **Hardware**: `CPU basic` (free) · Visibility: **Public**
5. Click **Create Space**. Leave the empty Space page open.

## Step 3 — Upload this folder from your terminal

```bash
cd /Users/denghaonan/Desktop/capstone/code/NTSB_reader_website

# install the uploader (one-time)
python3 -m pip install -U "huggingface_hub[cli]"

# log in (paste the Write token from Step 1)
huggingface-cli login

# upload everything (replace <your-username>)
huggingface-cli upload \
  <your-username>/ntsb-narrative-intelligence \
  . . \
  --repo-type=space \
  --exclude ".venv/*" "**/__pycache__/*" "*.log" ".cache/*" ".git/*" ".DS_Store"
```

The upload is ~350 MB (the TF-IDF/SGD model pickles + reference CSVs). It chunks
large files automatically — no git-lfs required.

## Step 4 — Watch it build

On the Space page, open the **Logs / Building** tab. Hugging Face builds the
`Dockerfile`, installs CPU torch, and starts uvicorn on port 7860. First build
takes a few minutes. When it says **Running**, your public URL is live:

```
https://huggingface.co/spaces/<your-username>/ntsb-narrative-intelligence
```

Share that link — it stays up. (Free Spaces sleep after ~48 h of zero traffic and
wake automatically on the next visit; the first request after sleeping is slower.)

---

## Updating later

Re-run the same `huggingface-cli upload ...` command. The Space rebuilds and
redeploys automatically.

## Alternative: Render / Railway

A `Dockerfile` is included, so the same image runs on any Docker host. On Render:
New → Web Service → connect repo → Docker → instance with **≥ 2 GB RAM** (torch +
the reference embeddings need more than the 512 MB free tier). Hugging Face Spaces
is recommended because its free tier has enough RAM and a permanent URL.
