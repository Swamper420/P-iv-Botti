# P-iv-Botti

Async and modular Telegram bot skeleton.

## Features

- Async bot runtime using `python-telegram-bot`
- Extendable command/reply modules under `bot/commands/`
- Environment-driven configuration via `.env` (template in `example.env`)
- Persistent data directory under `storage/`
- CS2 RSS update watcher that posts new updates to active bot chats

## Current behavior

- **`!help`**: Auto-discovers and lists available bot commands.
- **`!hoi` / `!hoijaa`**: Manages and pings mention lists for chat groups (`!hoi <lista>`, `!hoi @käyttäjä <lista>`, `!hoijaa @käyttäjä <lista>`).
- **`!naama` / `!naamatarra`**: Finds every person and animal in a photo (or replied photo) and mirrors them symmetrically along the middle of the face, or cuts them out as a sticker. Follows the face's real midline (InsightFace 3D landmarks, with YOLO pose as fallback), so tilted, turned and sideways heads work too. Suffixes pick the half to keep: `o` right, `v` left, `y` top, `a` bottom.
- **`<ääni> puhuu: <teksti>` + photo**: Talking photo. Send a photo (or image file) with the caption `Matti puhuu: Hei kaikki!`, or reply to a photo with it, and the bot answers with an MP4 where the photo's main face says the text in the TTS voice. The mouth is warped along the face's own axis (InsightFace 68 landmarks) and lip-synced to the speech: loudness opens the jaw, the voice's spectral balance rounds (o, u) or spreads (i, e) the lips, with teeth and tongue painted into the opening, plus blinks, eyebrow lifts on stressed syllables and a slight head sway. The body moves too: the chest breathes in before each phrase, a shoulder rises on some stressed words, both shoulders shrug with a tilted head at the end of a question, and the upper body sways and leans in on emphasis (shoulders and hips from the YOLO pose model, estimated from the face without one; `PUHEKUVA_BODY_SCALE=0` keeps the body still). Without a face the plain voice message is sent. Tuned via `PUHEKUVA_*` in `.env`.
- **`!meme [vihje]`**: Photo-only meme generator. Send a photo with caption `!meme [vihje]` or reply to a photo with `!meme [vihje]`. The external Eyes vision model (`eyes-gemma-4-12b-q4`) writes the funny Finnish top/bottom caption directly from the image (Eyes description + local Ollama, then local YOLO + Tesseract OCR + Ollama as fallbacks), rendered in classic meme style over the original photo.
- **`!sääkuva <kaupunki>`**: Fetches current weather information from OpenWeather and weather camera images from Digitraffic for the requested location.
- **`!twitch`**: Shows current status and live links for configured Twitch channels.
- **`!mumina` / `!mumina <käyttäjä>`**: Shows who is on the [Mumina](https://github.com/Swamper420/Mumina) voice server, grouped by channel, with mute/deafen state and BOT badges, or one user's channel and status. The bot connects briefly through Mumina's `mumina-bot-bridge` binary (from the Mumina bot release tarball) as a deaf bot, reads the roster and disconnects; results are cached for `MUMINA_CACHE_SECONDS`. Set `MUMINA_SERVER` to the server's invite URI (`mumina://host:7474#sha256:...`, which also pins its certificate) plus `MUMINA_PASSWORD`, and `MUMINA_BRIDGE_PATH` if the bridge is not on `PATH`. The bot's Mumina identity key and pinned certificate live in `storage/mumina/`.
- **CS2 RSS Notifier**: Background task polling Steam's CS2 RSS feed and forwarding new updates to active bot chats. `STEAM_CS2_RSS_URL`, `STEAM_RSS_POLL_INTERVAL_SECONDS`, and `STEAM_RSS_REQUEST_TIMEOUT_SECONDS` are configurable through `.env`.
- **Twitch Polling Notifier**: Background task polling Twitch API every 60s and sending notifications with stream title, category, preview image, and direct link whenever tracked channels go live on Twitch. Configured via `TWITCH_CLIENT_ID`, `TWITCH_CLIENT_SECRET`, and `TWITCH_CHANNELS` in `.env`.


## Setup

1. Create and activate a virtual environment.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Create your runtime config:
   ```bash
   cp example.env .env
   ```
4. Set `TELEGRAM_BOT_TOKEN` in `.env` (and optionally `OPENWEATHER_API_KEY` for weather reports).
5. Run:
   ```bash
   python -m bot.main
   ```

## systemd (Linux)

Example unit:

```ini
[Unit]
Description=P-iv-Botti Telegram Bot
After=network.target

[Service]
Type=simple
WorkingDirectory=/opt/P-iv-Botti
EnvironmentFile=/opt/P-iv-Botti/.env
ExecStart=/opt/P-iv-Botti/.venv/bin/python -m bot.main
Restart=always
RestartSec=3
User=botuser
Group=botuser

[Install]
WantedBy=multi-user.target
```

Adjust paths and user/group for your Linux host.
