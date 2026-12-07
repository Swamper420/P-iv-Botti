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
  - `kuse.py` + `kuse_logic.py` (`!kuse`: waifu walks to the left corner and pees on the poop pile, shrinking it)
  - `maraton.py` + `maraton_logic.py`
  - `muistuta.py` + `muistuta_logic.py`
  - `naama.py` + `naama_logic.py` (YOLO masks + InsightFace 3D landmarks; folds each face along its own `MirrorAxis`, YOLO pose as fallback)
  - `niilo.py` + `niilo_logic.py`
  - `paranna.py` + `paranna_logic.py`
  - `pasko.py` + `pasko_logic.py` (`!pasko`: waifu walks to the left corner, squats and poops to get skinnier while growing the persistent poop pile)
  - `puhekuva.py` + `puhekuva_logic.py` (`x puhuu: <teksti>` on/answering a picture: TTS speech + lip-synced face warp MP4; loudness drives the jaw, spectral centroid rounds/spreads the lips, painted teeth/tongue, blinks, brow lifts, head sway; body breathing with pre-phrase inhale behind a 0.36 s lead-in, emphasis shoulder lifts, question shrug + head tilt, upper-body sway and lean-in as precomputed displacement fields from a YOLO pose `BodyRig` or one estimated from the face, plus diffeomorphic two-bone `LimbRig` capsule flow warps for detected skeleton arms, hands, and legs; voice-only fallback without a face)
  - `mine.py` + `mine_logic.py`
  - `meme.py` + `meme_logic.py`
  - `mumble.py` + `mumble_logic.py`
  - `mumina.py` + `mumina_logic.py` (`!mumina [käyttäjä]`: Mumina server roster via a short-lived `mumina-bot-bridge` child process (`--deaf`, reads the JSON-lines `ready` event, then `quit`); `MuminaClient` serializes fetches and caches successful snapshots for `MUMINA_CACHE_SECONDS`; identity + pinned certs in `storage/mumina/`)
  - `stt.py` + `stt_logic.py`
  - `syota.py` + `syota_logic.py` (`!syötä [ruoka]`: feeds the waifu so she gets progressively fatter)
  - `telkkari.py` + `telkkari_logic.py`
  - `tiivista.py` + `tiivista_logic.py`
  - `tts.py` + `tts_logic.py`
  - `twitch.py` + `twitch_logic.py`
  - `weather.py` + `weather_logic.py`
- Shared command utilities in `bot/commands/`:
  - `common.py`: `@command_handler` decorator for chat tracking and error handling
  - `message_utils.py`: `message_image(...)` (photo or image file of a message), `REPLY_TO_IMAGE` filter (keeps `x puhuu:` answers to pictures away from `tts`), `split_message(...)`, `reply_in_chunks(...)`, `reply_with_image(...)`, `reply_with_card(...)`, and `reply_with_desktop_card(...)` (with automatic fallback to text on upload error)
- Shared vision client in `bot/vision.py`:
  - `prepare_image_data_url(...)` (downscale + JPEG + base64 data URL) and `describe_image_with_eyes(...)` (OpenAI-compatible `/v1/chat/completions` client for Eyes, returns "" on failure)
- Shared face landmarks in `bot/faces.py`:
  - `get_face_analyzer(...)` (cached InsightFace detection + 3D 68-point landmarks) and `detect_faces(...)` (optionally in padded/turned copies, landmarks mapped back); used by `naama` and `puhekuva`
- Picture rendering system in `bot/rendering/`:
  - `engine.py`: 4:3 Windows XP Luna desktop on vintage CRT monitor renderer (`DesktopScene`, `render_card`, `render_text_card`, `render_table_card`) with scrollable viewport, Picture & Fax Viewer gallery stage, multi-window cascading/background snapshot windows, exact ink-bbox typography, light-surface contrast adaptation, and system font resolution
  - `desktop_state.py`: Persistent per-chat Windows XP desktop (`storage/desktop_state.json` + real window pixels in `storage/desktop_snapshots/*.png`): open windows and z-order (`DesktopWindowState`, `DesktopState`), mouse cursor, waifu position/facing, `waifu_fatness` and left-corner `poop_pile` (`compute_waifu_action_outcome`), last-active time, and close-or-cascade transitions (`plan_desktop_transition`, `load_desktop_state`, `save_desktop_state`). Every video starts on the exact desktop the previous one ended on; all formats (MP4/GIF/PNG) share it, and `reply_with_card` / `reply_with_desktop_card` serialize commands per chat and save only after the picture was delivered
  - `animator.py`: Animated 24fps H.264 MP4 (`render_card_video`, `render_card_mp4`, `RenderedVideo`), GIF (`render_card_animation`, `render_card_gif`) & PNG (`render_card_still`) storyboard engine. `_Keyframe`s describe the desktop and what the waifu does; `_FramePainter` simulates every output frame, redraws only the changed regions, and streams frames to `ffmpeg`. Choreographs closing old windows via `[X]` (raising covered ones from the taskbar first), launching programs from desktop icons with XP wireframe zoom-open, cursor glides, gallery clicks, Luna scrollbar dragging, and away-time reactions (wave / asleep). The return walk from the app icon has a one-in-three chance of being a hand walk. The per-chat trick rotation gives three slots each to handstands and headstands in every eight selections
  - `sound.py`: Procedural + pre-generated neural voice 44.1 kHz stereo WAV/AAC soundtrack synthesizer (`SoundEvent`, `extract_sound_events`, `synthesize_xp_soundtrack`, `build_xp_soundtrack_wav`) combining 16 neural Japanese waifu voice WAVs in `assets/waifu_voices/` (`waifu_uwu`, `waifu_owo`, `waifu_nyaa`, `waifu_hai`, `waifu_kyaa`, `waifu_ehehe`, `waifu_ara`, `waifu_mmm`, `waifu_error`, `waifu_wave`, `waifu_startled`, `waifu_sleep`, `waifu_whee`, `waifu_tada`, `waifu_done`, `waifu_click`) matched to speech/pose and stereo-panned to her position with sidechain ducking over CRT degauss & room hum, Suitcase Rhodes XP chimes, window open/close swooshes, taskbar/hover clicks, sneaker footsteps, acrobatic takeoff/spin/landing/bounce SFX, sparkle flourishes, mouse clicks/swishes, scrollbar ratchets, and IDE HDD seeks
  - `crt_monitor.py`: Strict 4:3 parametric beige CRT monitor SVG generator (`build_crt_monitor_svg`, `build_crt_glass_overlay_svg`, `compute_crt_4_3_geometry`, `compute_crt_geometry`, `CRTCompositor`, `composite_into_crt`), `rsvg-convert` rasterization with a 1:1 zero-dependency Pillow+NumPy fallback, and NumPy CRT scanline/vignette effects
  - `assets/crt_monitor.svg`: Standalone 4:3 reference SVG of the vintage beige CRT monitor bezel
  - `xp_chrome.py`: Authentic Windows XP Luna desktop (Bliss sky/clouds/hills, desktop icons), glossy title bar with caption buttons, menu bar, Explorer ListView headers, Luna vertical scrollbar, Picture & Fax Viewer toolbar, segmented green progress bars, notification icons, pixel-art XP arrow/hand cursors, status bar with resize grip, and Luna taskbar (`start` button, Quick Launch, blinking system tray)
  - `waifu_rig.py`: Draws one full-body frame from a `RigPose`: head/torso/skirt of the sprite art in `assets/waifu/` bent by a deformation mesh, cel-shaded 3/4 bust + riding sailor bow, cut-out hands, IK legs with thick plush bare thighs and knee-high socks, jointed arms, painted blinks/mouths/expressions, inverted skirt folds with a pink detail beneath the foreground pleats, and floor anchoring on the palms or crown
  - `waifu_actor.py`: `WaifuActor` motion simulation (planted non-sliding footsteps, pelvis bob, arm swing, hair/skirt/bust/thigh underdamped bounce springs with footstep/hop/acrobatic impulses, breathing, blinking, talking, cursor-following eyes, hops, acrobatics, turns), with gravity-driven skirt folds through flips, distinct handstand and headstand holds, and alternating planted palms for hand walking, named `POSES`, and `plan_walk(...)`
  - `waifu.py`: Compositing of the waifu with contact shadow and pale-yellow XP Agent speech balloons (`draw_waifu_frame`, `draw_desktop_waifu`, `draw_waifu_speech_balloon`)
  - `waifu_props.py`: Desktop props for waifu care actions (`draw_poop_pile`, `draw_piss_stream`, `draw_poop_drop`, `draw_food_prop`, `poop_pile_anchor`, `resolve_food_kind`)
  - `icons.py`: Crisp geometric vector icons (`draw_icon`, `weather_icon_name`) and PIL emoji/tofu sanitizer (`sanitize_for_pil`)
  - `models.py`: `Card`, `Badge`, `BadgeColor`, `Theme`, `XP_THEME`, `DARK_THEME` (alias), `theme_from_config(...)`, and element models (`TextElement`, `KeyValuesElement`, `TableElement` with `Badge` cells & `mono_cols`, `DividerElement`, `ProgressBarElement`, `CodeBlockElement`, `ImageElement`, `ImageGridElement`, `SectionHeaderElement`, `HeroElement`, `StatGridElement` / `StatTile`, `TimelineElement` / `TimelineItem`, `BarListElement` / `BarItem`, `RangeBarElement`, `CalloutElement`)
- Command modules are auto-discovered in `bot/commands/__init__.py` (files ending in `_logic.py` are excluded from registration).
- Background tasks are modularized in `bot/tasks/`:
  - `cs2_rss.py`: `Cs2RssNotifier` for background RSS polling
  - `maraton.py` + `maraton_logic.py` + `_maraton_render.py`: `MaratonNotifier` for daily escalating Tampere Maraton 2027 maratonviesti countdown & training reminders with bespoke dark poster graphics
  - `mumble.py` + `mumble_logic.py` + `_mumble_protocol.py`: `MumbleTask` with zero-dependency pure-Python asyncio Mumble TCP control protocol client for server presence and stats tracking
  - `reminders.py`: `ReminderNotifier` for scheduled reminder delivery
  - `twitch.py`: `TwitchEventSubNotifier` for Twitch API polling (60s) live notifications
  - Auto-discovered and registered via `bot/tasks/__init__.py` (`register_tasks`)
- Type protocols live in `bot/protocols.py` (`CommandModule`, `TaskModule`).
- JSON storage abstraction lives in `bot/storage.py` (`load_json_data`, `save_json_data`).
- Message handlers use `filters.Regex` (avoid broad text filters that can block later handlers).
- Runtime configuration is provided by `BotConfig` in `bot/config.py` with domain sub-configs (`WeatherConfig`, `Cs2RssConfig`, `NaamaConfig` with `face_*` landmark settings (empty `face_model_name` disables them), `OllamaConfig`, `EyesConfig`, `TwitchConfig`, `ParannaConfig`, `TtsConfig`, `TelkkariConfig`, `SttConfig`, `ReminderConfig`, `TiivistaConfig` with `vision_*`/`direct_prompt`, `MemeConfig` with `vision_*`, `direct_prompt`, caption word/char caps (`max_top_words`/`max_bottom_words`, `max_top_chars`/`max_bottom_chars`) and render fit tuning (`min_font_size`, `max_caption_fraction`), `CraftyConfig`, `MumbleConfig`, `MuminaConfig` (server/invite URI, password, fingerprint, TOFU, bridge path, data dir, timeout, cache seconds), `RenderingConfig`, `MaratonConfig`, `NiiloConfig`, `PuhekuvaConfig` with face model, pose model (`pose_model_name`, empty estimates the body from the face; `pose_confidence_threshold`), fps, output size, max duration, `mouth_scale`, `body_scale`, `limb_scale` and ffmpeg encode settings).

- Active chat persistence is handled in `bot/active_chats.py` under `storage/active_chat_ids.json`.
- Targeted tests: `python -m unittest tests.test_weather_logic` (replace module with the area you changed).
- Full regression: `./venv/bin/python -m unittest`.

## Quick command-extension checklist

1. Add `<name>_logic.py` for pure command logic.
2. Add `<name>.py` with one `register(application, config, ...)` function and `filters.Regex(...)` handler.
3. Add `COMMAND_USAGE` in the command module so `!help` can auto-discover it.
4. Reuse `bot/commands/common.py` and `bot/commands/message_utils.py` for handlers and long replies.
5. Add focused tests in `tests/test_<name>_logic.py` (and handler registration tests only if needed).

## Rendering System (Picture Responses)

Commands reply with playable **960px HD 4:3 Windows XP Luna** desktop videos (24fps full 24-bit color H.264 MP4 via Telegram `reply_video` with play/pause & timeline scrubbing, automatic GIF fallback if `ffmpeg` is unavailable) displayed inside a **vintage beige CRT monitor** bezel (strict 4:3 CRT screen with Bliss wallpaper, desktop icons, Quick Launch, blinking system tray, floating XP window, smooth XP cursor & Luna scrollbar scrolling for long content, clickable Picture & Fax Viewer gallery for multi-photo cards, subtle CRT scanlines, and curved glass reflection; zero-dependency Pillow+NumPy fallback matches the SVG 1:1).

### Visual Styles
Configure via `RENDER_THEME` (`xp` / `luna_blue` default, `olive`, or `silver`), `RENDER_CARD_WIDTH` (default `960`), `RENDER_ANIMATED` (`true` default; `false` sends static 4:3 PNGs), `RENDER_VIDEO_FORMAT` (`mp4` default, `gif`, or `png`), `RENDER_FFMPEG_PATH` (`ffmpeg` default), `RENDER_WAIFU` (`true` default shows the animated Windows XP OS-tan anime desktop assistant), and `RENDER_SOUND` (`true` default synthesizes synchronized stereo AAC Windows XP, CRT, mouse, HDD, and waifu audio). All `Card` elements render as native Windows XP controls (Luna glossy title bar, menu bar, Explorer ListView tables, segmented green progress bars, `cmd.exe` code blocks, pale-yellow notification callouts, and recessed status bar with resize grip).

### How to Port or Add Picture Responses to a Command

There are two straightforward approaches:

#### 1. Instant Port (Existing Text Command -> Picture Card)
Convert any existing text reply into a clean picture card with `render_text_card(...)` and `reply_with_image(...)`:

```python
from bot.commands.message_utils import reply_with_image
from bot.rendering import render_text_card

# In command handler:
reply_text = handle_my_command(args)

# Render image asynchronously to avoid blocking the event loop:
image_bytes = await asyncio.to_thread(
    render_text_card,
    title="Otsikko",
    text=reply_text,
    subtitle="Valinnainen alaotsikko",
    badge="STATUS",           # Optional status badge
    badge_color="green",      # "green", "red", "yellow", "blue", "purple", "gray"
    footer="Päivitetty nyt",  # Optional footer note
)

# Send image with automatic fallback to text if photo upload fails:
await reply_with_image(
    update,
    image=image_bytes,
    fallback_text=reply_text,
)
```

#### 2. Structured Card Builder (Dashboards, Tables, Server Status)
Construct rich cards with key-value pairs, progress bars, tables, and badges:

```python
from bot.commands.message_utils import reply_with_card
from bot.rendering import Card, Badge, BadgeColor

card = (
    Card(title="Minecraft Palvelimet", subtitle="crafty.lan", footer="P-iv-Botti")
    .set_badge("ONLINE", BadgeColor.GREEN)
    .add_text("Palvelin on käynnissä ja vastaa kyselyihin.")
    .add_key_value("Versio", "Paper 1.21.1")
    .add_key_value("Pelaajat", "5 / 20")
    .add_progress_bar("Muisti", value=4.2, max_value=8.0, unit="GB", color="#38bdf8")
    .add_divider()
    .add_table(
        headers=["Pelaaja", "Aika"],
        rows=[["Matti", "1h 12m"], ["Teppo", "45m"]],
        alignments=["left", "right"],
    )
    .add_code_block("connect mc.example.fi:25565")
)

# reply_with_card renders card in a worker thread and replies with fallback support:
await reply_with_card(
    update,
    card=card,
    fallback_text="Minecraft Palvelimet: ONLINE, 5/20 pelaajaa.",
)
```

### Best Practices for Picture Responses
- **Always provide `fallback_text`**: If Telegram fails to deliver the photo (e.g. timeout or network glitch), `reply_with_image` and `reply_with_card` will automatically fall back to sending `fallback_text` via `reply_in_chunks`.
- **Non-blocking rendering**: `reply_with_card` automatically renders via `asyncio.to_thread`. When calling `render_card` or `render_text_card` directly in async handlers, wrap with `await asyncio.to_thread(render_card, ...)`.
- **Keep pure logic in `_logic.py`**: Assemble data dicts, tuples, or `Card` objects in `<name>_logic.py` so they are fully unit-testable without Telegram dependencies.
