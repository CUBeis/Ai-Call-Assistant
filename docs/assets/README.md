# Media assets

Drop your demo recording and screenshots here — the main [`README.md`](../../README.md)
references them, so they'll appear automatically once added.

| File | What to capture |
|---|---|
| `demo.gif` | A ~15–30s screen recording of one full call: **Connect → say an Arabic issue → hear the coached reply**. |
| `screenshot-call.png` | The Pipecat Playground mid-call (live transcript + the bot's Arabic reply). |
| `screenshot-terminal.png` | The terminal showing `🚀 Bot ready!` and one turn's logs (STT → KB → LLM → TTS). |

## Record the demo GIF (Windows, ~1 minute)

1. Install **[ScreenToGif](https://www.screentogif.com/)** (free).
2. Start the bot (`python bot.py`) and open `http://localhost:7860`, click **Connect**.
3. Record the browser window while you speak one issue and hear the reply.
4. Export as **`demo.gif`** into this folder and commit it.

> Prefer video? Record with OBS, upload the MP4 to the GitHub release/issue, and paste the link
> into the **Demo** section of the README (GitHub auto-embeds uploaded MP4s).
