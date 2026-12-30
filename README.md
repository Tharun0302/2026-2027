# CardioSense

A browser-based heart sound recorder and research demonstration. Use it for a college project. A phone recording cannot establish whether you have a heart problem. Contact a healthcare professional with concerns. For severe symptoms such as severe chest pain, severe difficulty breathing or fainting, contact local emergency services immediately. Do not wait for app results. See [NHS emergency guidance](https://www.nhs.uk/conditions/heart-attack/).

## Deploy a demo on Render

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/Tharun0302/2026-2027)

Sign in to Render, allow access to this repository if prompted, and review the Blueprint from `main`. Confirm one **Free** Docker web service in Singapore. Render builds the frontend, installs FFmpeg and the API dependencies, and runs database migrations on startup. No separate static site, build command or API key is needed.

Once the service is live, open its HTTPS URL. Check that `/api/v1/health` returns `{"ok":true,"database":"sqlite"}` and try a synthetic WAV on **Record**. If the button cannot access the repository, choose **New → Blueprint** in the Render dashboard, connect `Tharun0302/2026-2027` and select the root `render.yaml`.

Use synthetic clips and disposable test accounts only. The [free service](https://render.com/docs/free) sleeps after 15 idle minutes. SQLite accounts, history and retained audio disappear on sleep, restart or redeploy. The GitHub deployment excludes the local database, research recordings and trained weights. Recording and signal analysis work independently of the optional research classifier.

## Start on this Windows computer

Open [CardioSense](http://127.0.0.1:8000) if the server is already running. Otherwise double-click **Start-CardioSense.cmd** in the prepared folder, or run the commands below from PowerShell. Leave the terminal open. Stop a foreground server with Ctrl+C.

~~~powershell
Set-Location 'D:\Final year Project'
.\.venv\Scripts\python.exe -m alembic upgrade head
npm.cmd start
~~~

For the live model demonstration open [Research](http://127.0.0.1:8000/research), select **a0002**, listen and click **Run model**. The first TensorFlow startup can take several seconds. The experimental model misses many abnormal examples. See [evaluation and data terms](docs/RESEARCH.md). A walkthrough and real phone checklist are in [DEMO.md](docs/DEMO.md).

To compare a de-identified research recording, open **Research → Test a research recording**. Choose a 6–60 second WAV, WebM or MP4 up to 15 MB, confirm permission and click **Classify study clip**. The app shows the waveforms and withholds predictions when it cannot identify consistent sound pairs. It processes study uploads temporarily on the local server. The Record page and personal history are separate.

The five-network ensemble scored **71.9% accuracy and 69.8% balanced accuracy** on 392 source A recordings. It missed 69 of 276 abnormal examples and flagged 41 of 116 normal ones. On source B, used for tuning, accuracy was only 38.0% at the same threshold. The test source has been reused in development. These exploratory results do not establish performance on phone recordings.

Sign in before recording if you want history. Guests can analyse temporarily. Review the audio and tick the processing consent. Saving results and retaining original sound are two separate choices. With saved results only, graph data, metadata, quality, estimated rate and any notes remain. Audio will be unavailable after you leave. Delete individual sessions in History or remove all account data in Profile. Protect downloaded PDFs yourself.

### Check what the chart is showing

On **Record**, use your device’s built-in microphone. Disconnect headsets and verify the microphone name after allowing access. If only System default appears, allow access, cancel and check the list again. The app requests mono audio with speech processing off. A warning appears if the browser reports that any of these processors are still active.

1. Tap **Check placement**. In a quiet room, rest the phone’s microphone end gently against your chest. Keep it clear of clothing. Breathe normally and hold still for six seconds.
2. If prompted, reposition slightly and wait another six seconds. The check looks for consistent pairs of sound bursts and can be fooled by rhythmic noise. It stops after one minute. No practice audio is uploaded or included in the recording.
3. Tap **Start recording** while keeping the same position. The guided mode leaves a 1.2-second pause for tap noise to settle before starting a fresh 30-second capture. You can also start directly from the Record page.

The scrolling 20–400 Hz preview and level meter use the latest two seconds. The display scales automatically, so a large waveform alone cannot confirm a heartbeat. Watch for clipping, faint input and steady noise. PCM capture keeps the original browser samples in a 24-bit WAV when size permits. The file depth does not establish the microphone's resolution. The page identifies a compressed fallback when PCM is unavailable.

After **Analyse**, start at low volume and switch on **Listen to filtered audio**. The app keeps the same playback position and shows any persistent hum frequencies removed from the filtered trace. **Download filtered WAV** saves that listening copy to your device. It is temporary on the results page, even if you save a session. Only the original audio can be retained in History. See [the recording benchmark](docs/RESEARCH.md#recording-and-playback) for limitations.

1. On Record, capture or upload a short WAV with a quiet beginning and a distinct sound near the end. Use the local preview before submitting. Local drawing depends on browser decoding support.
2. Analyse it. On localhost or HTTPS, the browser compares its SHA-256 digest with the digest of the bytes processed by the server. Upload verified confirms a byte match. The fingerprint is saved with consented graph metadata.
3. Tap a plotted point to seek through available audio. Enable Fixed amplitude scale to compare levels across different clips. Open How was this measured? for the clip ID and a CSV of the plotted time and amplitude samples. The raw trace keeps high frequencies that the filtered analysis removes.
4. Repeat with a new clip. Distinctive peaks should move with the recorded sounds even when BPM is unavailable. Previously saved graphs have their original format. For a repeatable temporary API check, run .\.venv\Scripts\python.exe -m scripts.check_live_audio with the app on port 8000.

## New computer or extracted package

Use Windows PowerShell in the extracted project root, Python 3.11, Node 22, FFmpeg on PATH and uv. The package includes built assets, source, models and eligible public examples. Virtual environments and databases are machine-specific and excluded. No API key is needed.

~~~powershell
node --version
ffmpeg -version
uv venv --python 3.11 .venv
uv pip install --python .venv\Scripts\python.exe -r backend\requirements.txt
.\.venv\Scripts\python.exe -m alembic upgrade head
npm.cmd ci
npm.cmd run build
# Optional on a fresh machine, required for research inference
uv venv --python 3.11 .venv-ml
uv pip install --python .venv-ml\Scripts\python.exe -r ml\requirements.txt
npm.cmd start
~~~

If uv is unavailable, use py -3.11 -m venv .venv followed by .\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt. Repeat for .venv-ml with ml\requirements.txt if needed. The main site runs without the research environment.

**Development** uses npm.cmd run dev in place of npm.cmd start. Visit http://localhost:5173 for Vite with an API proxy to port 8000. Stop any other instance using that port first. The built frontend and API use one origin on port 8000 with npm.cmd start. Rebuild after UI changes. Keep a consistent hostname when signing in.

## Verify

~~~powershell
.\.venv\Scripts\python.exe -m pytest tests -q
npm.cmd test
npm.cmd run build
npx.cmd playwright install chromium
npm.cmd run e2e
~~~

Tests create isolated SQLite databases and a clearly synthetic recording under data. Keep port 8109 free. The browser suite uses the built site. It covers sign-up and sign-in, upload consent, reload and deletion, PDF, local chat, microphone denial, playback, cancel, retry, upload failure recovery, automatic stopping and the research demo. Server tests check cross-account denial, missing weights, unavailable BPM, two sessions on a day, Kolkata day boundaries, report pagination, supported codecs and invalid data.

Verified locally with SQLite, FFmpeg, Windows and Chromium at 390 and 1440 pixels. The microphone was simulated. A downloaded single-session PDF was also rendered and inspected. No physical phone, MySQL service, Colab runtime, external provider or public deployment was used.

## Configuration

Defaults require no environment variables. To override them copy .env.example to .env. Python reads it on startup. SQLite stores cardiosense.db in this folder. For optional MySQL 8, create an empty database with utf8mb4, use a dedicated account with migration and application privileges on that database, set DATABASE_URL to the mysql+pymysql URI shown in .env.example and run the same Alembic upgrade. URL-encode password characters and check max_allowed_packet for retained audio up to 15 MB. An initialized SQLite file does not transfer automatically to MySQL.

- FFMPEG can point to an absolute executable path. Restart after changing it. A decoder error leaves the local preview intact.
- ML_PYTHON specifies the optional research interpreter. Keep the models folder together, including cnn.keras, cnn-gru.keras, phase-spectrum.keras, phase-dynamic.keras, adapted.keras, acoustic.npz, eligible.npy and evaluation.json. Missing weights show setup guidance. Do not load untrusted model files.
- SECURE_COOKIE=1 forces secure cookies for TLS. HTTPS_CERT, HTTPS_KEY and LAN_HOST are development options described in [the phone checklist](docs/DEMO.md).
- Check [health](http://127.0.0.1:8000/api/v1/health) and [API schema](http://127.0.0.1:8000/docs). POST and DELETE require the X-CardioSense header set to 1. Authenticated writes require the X-CSRF value from the session and the HttpOnly cookie. Dates are stored in UTC. Date range reports and CardioBot use the browser's current offset, so historical daylight-saving transitions may differ.
- If the microphone is denied, allow it in site settings, close other capture apps and verify the trusted origin. Backgrounding the page or a call may interrupt capture. Retry in the foreground. If playback fails, convert the source to a PCM WAV using FFmpeg.
- A port-in-use error usually means another instance is running. Check the health URL before starting another. A 429 means the per-process limit was reached. Wait one minute.

## Code map and scope

| Folder | Contents |
| --- | --- |
| frontend | React, TypeScript, Tailwind, Vite, Plotly, live canvas and PCM worklet |
| backend | FastAPI, SQLAlchemy, Alembic, shared signal processing, account sessions, CardioBot and ReportLab |
| ml | PhysioNet and CirCor import, spectral features, CNN, CNN-GRU, SVM and tree training, threshold selection, inference and Colab |
| tests | pytest fixtures and Chromium flows. Vitest files live beside the UI code |
| scripts | Archive downloads, notebook and demonstration packaging |
| docs | Research methodology, metrics, troubleshooting and demo |
| data, models | Local ignored research artifacts. No real user history belongs here |

This is a local research prototype. The database includes sensitive data in readable form for anyone with filesystem access. Restrict the folder to the owner. Sessions use Argon2id, random server-side tokens and SameSite cookies, following [OWASP session guidance](https://cheatsheetseries.owasp.org/cheatsheets/Session_Management_Cheat_Sheet.html). The limiter is in memory and history pagination is client-side. Public deployment would need additional privacy review, infrastructure controls, monitoring and security testing. CardioBot is a deterministic local query interface. No Gemini connection or persistent chat history is enabled.
