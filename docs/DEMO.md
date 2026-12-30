# Two-minute college demo

Before the demonstration, start the server, sign in on the laptop and prepare a phone on the same trusted origin. Use a private demonstration account. Test sound output at a comfortable volume. If phone access is unavailable, label a file upload accurately.

| Time | Action |
| --- | --- |
| 0–15 s | Explain that the graph shows microphone sound pressure changes. The app estimates a rate only when there are clear pairs. |
| 15–45 s | Tap Record on the phone and hold it still. Point out capture settings, the amplitude trace and countdown. |
| 45–65 s | Review a few seconds. Choose processing consent and save results. Leave audio retention off unless needed. Analyse and explain the actual quality message, even if BPM is unavailable. |
| 65–85 s | On the laptop refresh History, open the saved session, zoom the waveform, download the report and ask CardioBot for the latest usable reading. |
| 85–120 s | Open Research. Select public recording a0002, play it and run the model. Compare the prediction with the reference. Show the missed examples and false alarms in the evaluation. Keep personal audio on the Record page. |

For another demonstration, use **Test a research recording** to select the same public WAV from data/training-a. Confirm permission and compare the returned study label and traces with the built-in sample. Uploaded study clips do not enter training or history.

## Trusted phone checklist

1. Use a private network and a development TLS certificate trusted by both devices with the laptop's LAN address in its subject alternative names. A trusted institutional development certificate also works. Do not bypass browser warnings or share private keys.
2. Stop the standalone server before starting development. Set LAN_HOST to the laptop's actual private IP, HTTPS_CERT and HTTPS_KEY to local certificate paths and SECURE_COOKIE=1 in the root .env. Run npm.cmd run dev. Use the HTTPS address Vite prints on both devices. Keep port 8000 on loopback. Allow port 5173 only on your private network if needed. Do not use a public tunnel.
3. On the phone, grant microphone access after tapping Start. Check the selected input, sample rate and processing choices. Cancel and choose another input if the browser selected a headset or reports unwanted processing. Some devices filter low frequencies or ignore constraints. PCM avoids lossy encoding where supported. It cannot restore sounds removed by the phone. The fallback requests 192 kbps MediaRecorder audio when available.
4. Tap **Check placement** and rest the phone’s microphone end gently against the chest in a quiet room. Avoid rubbing clothing. Keep the page visible. Stop if uncomfortable. Wait six seconds after each adjustment. Check for faint signal, steady noise and clipping. When pairs repeat, tap **Start recording**. Check the brief settling pause, 30-second countdown, stop, cancel, retry, playback and release of the microphone indicator. A sound pair is only a placement cue.
5. Verify that an interrupted network leaves the local clip available. After analysis, start at low volume, switch between original and filtered sound and check the chart cursor. Confirm that History has no playback when audio retention was off. Compare two sessions on one day and inspect a range PDF. Delete test recordings afterward.
6. Stop Vite when done and remove the LAN settings for local-only use. This checklist requires real device testing.
