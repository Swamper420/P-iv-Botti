# Agent Quality Requirements

When extending this project:

1. Keep the bot async (`async def` handlers, non-blocking logic).
2. Keep functionality modular:
   - Add new bot features as separate modules under `bot/commands/`.
   - Keep one command per command module and one command-logic module (do not mix command logic in shared command files).
   - Register new modules through `bot/commands/__init__.py`.
3. Keep configuration environment-based:
   - Add new config keys to `example.env`.
   - Load runtime config only via `bot/config.py`.
   - Do not hardcode runtime tuning values (URLs, timeouts, token limits, message limits) in command modules.
4. Keep persistent data in `storage/` only.
5. Keep failures explicit:
   - Validate configuration at startup.
   - Fail fast with clear logs for unrecoverable setup errors.
6. Add focused tests for new command/reply logic.
7. Preserve Linux + systemd compatibility (`python -m bot.main` as entrypoint).

## Current codebase map (keep this section updated)

- Commands are implemented as module pairs in `bot/commands/`:
  - `aih.py` + `aih_logic.py`
  - `help.py` + `help_logic.py`
  - `hoi.py` + `hoi_logic.py`
  - `maraton.py` + `maraton_logic.py`
  - `muistuta.py` + `muistuta_logic.py`
  - `naama.py` + `naama_logic.py` (YOLO masks + InsightFace 3D landmarks; folds each face along its own `MirrorAxis`, YOLO pose as fallback)
  - `niilo.py` + `niilo_logic.py`
  - `paranna.py` + `paranna_logic.py`
  - `puhekuva.py` + `puhekuva_logic.py` (`x puhuu: <teksti>` on/answering a picture: TTS speech + lip-synced face warp MP4; loudness drives the jaw, spectral centroid rounds/spreads the lips, painted teeth/tongue, blinks, brow lifts, head sway; body breathing with pre-phrase inhale behind a 0.36 s lead-in, emphasis shoulder lifts, question shrug + head tilt, upper-body sway and lean-in as precomputed displacement fields from a YOLO pose `BodyRig` or one estimated from the face, plus diffeomorphic two-bone `LimbRig` capsule flow warps for detected skeleton arms, hands, and legs; voice-only fallback without a face)
  - `mine.py` + `mine_logic.py`
  - `meme.py` + `meme_logic.py`
  - `mumble.py` + `mumble_logic.py`
  - `mumina.py` + `mumina_logic.py` (`!mumina [käyttäjä]`: Mumina server roster via a short-lived `mumina-bot-bridge` child process (`--deaf`, reads the JSON-lines `ready` event, then `quit`); `MuminaClient` serializes fetches and caches successful snapshots for `MUMINA_CACHE_SECONDS`; identity + pinned certs in `storage/mumina/`)
  - `stt.py` + `stt_logic.py`
  - `telkkari.py` + `telkkari_logic.py`
  - `tiivista.py` + `tiivista_logic.py`
  - `tts.py` + `tts_logic.py`
  - `twitch.py` + `twitch_logic.py`
  - `weather.py` + `weather_logic.py`
- Shared command utilities in `bot/commands/`:
  - `common.py`: `@command_handler` decorator for chat tracking and error handling
  - `message_utils.py`: `message_image(...)` (photo or image file of a message), `REPLY_TO_IMAGE` filter (keeps `x puhuu:` answers to pictures away from `tts`), `split_message(...)`, `reply_in_chunks(...)` (with `parse_mode` and `disable_web_page_preview`), and `reply_with_image(...)` (with automatic fallback to text on upload error)
- Shared vision client in `bot/vision.py`:
  - `prepare_image_data_url(...)` (downscale + JPEG + base64 data URL) and `describe_image_with_eyes(...)` (OpenAI-compatible `/v1/chat/completions` client for Eyes, returns "" on failure)
- Shared face landmarks in `bot/faces.py`:
  - `get_face_analyzer(...)` (cached InsightFace detection + 3D 68-point landmarks) and `detect_faces(...)` (optionally in padded/turned copies, landmarks mapped back); used by `naama` and `puhekuva`
- Command modules are auto-discovered in `bot/commands/__init__.py` (files ending in `_logic.py` are excluded from registration).
- Background tasks are modularized in `bot/tasks/`:
  - `cs2_rss.py`: `Cs2RssNotifier` for background RSS polling
  - `maraton.py` + `maraton_logic.py`: `MaratonNotifier` for daily escalating Tampere Maraton 2027 maratonviesti countdown & training reminders in Telegram HTML
  - `mumble.py` + `mumble_logic.py` + `_mumble_protocol.py`: `MumbleTask` with zero-dependency pure-Python asyncio Mumble TCP control protocol client for server presence and stats tracking
  - `reminders.py`: `ReminderNotifier` for scheduled reminder delivery
  - `twitch.py`: `TwitchEventSubNotifier` for Twitch API polling (60s) live notifications
  - Auto-discovered and registered via `bot/tasks/__init__.py` (`register_tasks`)
- Type protocols live in `bot/protocols.py` (`CommandModule`, `TaskModule`).
- JSON storage abstraction lives in `bot/storage.py` (`load_json_data`, `save_json_data`).
- Message handlers use `filters.Regex` (avoid broad text filters that can block later handlers).
- Runtime configuration is provided by `BotConfig` in `bot/config.py` with domain sub-configs (`WeatherConfig`, `Cs2RssConfig`, `NaamaConfig` with `face_*` landmark settings (empty `face_model_name` disables them), `OllamaConfig`, `EyesConfig`, `TwitchConfig`, `ParannaConfig`, `TtsConfig`, `TelkkariConfig`, `SttConfig`, `ReminderConfig`, `TiivistaConfig` with `vision_*`/`direct_prompt`, `MemeConfig` with `vision_*`, `direct_prompt`, caption word/char caps (`max_top_words`/`max_bottom_words`, `max_top_chars`/`max_bottom_chars`) and render fit tuning (`min_font_size`, `max_caption_fraction`), `CraftyConfig`, `MumbleConfig`, `MuminaConfig` (server/invite URI, password, fingerprint, TOFU, bridge path, data dir, timeout, cache seconds), `MaratonConfig`, `NiiloConfig`, `PuhekuvaConfig` with face model, pose model (`pose_model_name`, empty estimates the body from the face; `pose_confidence_threshold`), fps, output size, max duration, `mouth_scale`, `body_scale`, `limb_scale` and ffmpeg encode settings).

- Active chat persistence is handled in `bot/active_chats.py` under `storage/active_chat_ids.json`.
- Targeted tests: `python -m unittest tests.test_weather_logic` (replace module with the area you changed).
- Full regression: `./venv/bin/python -m unittest`.

## Quick command-extension checklist

1. Add `<name>_logic.py` for pure command logic.
2. Add `<name>.py` with one `register(application, config, ...)` function and `filters.Regex(...)` handler.
3. Add `COMMAND_USAGE` in the command module so `!help` can auto-discover it.
4. Reuse `bot/commands/common.py` and `bot/commands/message_utils.py` for handlers and long replies.
5. Add focused tests in `tests/test_<name>_logic.py` (and handler registration tests only if needed).

## Telegram Formatting Conventions

- Prefer clean Telegram HTML (`parse_mode="HTML"`) via `reply_in_chunks(...)` using `<b>`, `<i>`, `<code>`, `<pre>`, `<blockquote>`, `<blockquote expandable>`, and `<a href="...">` links.
- Escape all dynamic/external strings with `html.escape(...)`.
- Avoid emojis unless strictly necessary; use concise status tags (`<code>[LIVE]</code>`, `<code>[MUTE]</code>`, etc.) and clean typography instead.
- For genuine photo/video responses (`!sääkuva`, `!meme`, `!naama`, `puhekuva`), send native Telegram media (`reply_photo`, `reply_media_group`, `reply_with_image`) with clean HTML captions and text fallback.
