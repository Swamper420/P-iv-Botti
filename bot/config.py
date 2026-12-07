from __future__ import annotations

from datetime import date
import os
import re
from dataclasses import dataclass
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


def _load_env_file(env_path: Path) -> None:
    if not env_path.exists():
        return

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        if not key:
            continue

        os.environ.setdefault(key, value.strip())


@dataclass(frozen=True)
class WeatherConfig:
    openweather_api_key: str
    weathercam_stations_url: str
    weathercam_image_base_url: str
    openweather_current_url: str
    timeout_seconds: int
    digitraffic_user: str


@dataclass(frozen=True)
class Cs2RssConfig:
    url: str
    poll_interval_seconds: int
    request_timeout_seconds: int


@dataclass(frozen=True)
class NaamaConfig:
    model_name: str = "yolo26n-seg.pt"
    confidence_threshold: float = 0.15
    mask_threshold: float = 0.35
    max_image_bytes: int = 10_000_000
    face_model_name: str = "buffalo_s"
    face_model_root: str = "storage/models/insightface"
    face_det_size: int = 640
    face_det_threshold: float = 0.5


@dataclass(frozen=True)
class EyesConfig:
    base_url: str = "https://eyes.tsih.fi/v1"
    model: str = "eyes-gemma-4-12b-q4"
    timeout_seconds: int = 60
    max_tokens: int = 500
    max_image_dimension: int = 1024
    jpeg_quality: int = 85


@dataclass(frozen=True)
class OllamaConfig:
    base_url: str = "http://localhost:11434"
    model: str = "gemma3"
    default_num_predict: int = 100
    max_num_predict: int = 2000
    num_ctx: int = 2048
    timeout_seconds: int = 120
    system_prompt: str = "Vastaa aina suomeksi suoraan ja tiiviisti."




@dataclass(frozen=True)
class TwitchConfig:
    client_id: str = ""
    client_secret: str = ""
    channels: tuple[str, ...] = ()
    token_url: str = "https://id.twitch.tv/oauth2/token"
    helix_base_url: str = "https://api.twitch.tv/helix"
    poll_interval_seconds: int = 60

    @property
    def is_configured(self) -> bool:
        return bool(self.client_id and self.client_secret and self.channels)



@dataclass(frozen=True)
class ParannaConfig:
    model_path: str = "storage/models/RealESRGAN_x4plus_anime_6B.pth"
    model_url: str = (
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth"
    )
    tile_size: int = 256
    tile_pad: int = 10
    max_input_dimension: int = 2560
    max_output_dimension: int = 4096
    jpeg_quality: int = 95
    max_image_bytes: int = 15_000_000

@dataclass(frozen=True)
class TtsConfig:
    base_url: str = "http://localhost:8080"
    timeout_seconds: int = 60
    format: str = "ogg"
    error_message: str = "Virhe puheen synteesissä."
    language: str = "fi"
    speed: float = 1.0
    num_step: int = 32
    guidance_scale: float = 2.0
    reencode_audio: bool = True
    ffmpeg_path: str = "ffmpeg"
    audio_sample_rate: int = 48000
    audio_channels: int = 1
    audio_bitrate: str = "32k"




@dataclass(frozen=True)
class TelkkariConfig:
    epg_url: str = "https://epgshare01.online/epgshare01/epg_ripper_FI1.xml.gz"
    default_channels: tuple[int, ...] = (1, 2, 3, 4, 5, 6)
    cache_timeout_seconds: int = 1800
    timeout_seconds: int = 30


@dataclass(frozen=True)
class SttConfig:
    base_url: str = "http://localhost:8001"
    timeout_seconds: int = 60
    beam_size: int = 5
    vad_filter: bool = True
    word_timestamps: bool = False
    initial_prompt: str = ""


@dataclass(frozen=True)
class ReminderConfig:
    check_interval_seconds: int = 5
    max_per_chat: int = 50


@dataclass(frozen=True)
class TiivistaConfig:
    timeout_seconds: int = 60
    max_web_page_bytes: int = 2_000_000
    max_text_length: int = 12_000
    summary_num_predict: int = 300
    user_agent: str = "Mozilla/5.0 (compatible; P-iv-Botti/1.0)"
    system_prompt: str = (
        "Tiivistä annettu teksti tiiviiksi, selkeäksi ja sujuvaksi suomenkieliseksi "
        "yhteenvedoksi. Vastaa pelkällä tiivistelmällä ilman alustuksia, sillä se luetaan ääneen."
    )
    caption_num_words: int = 3
    yolo_model: str = "yolo26n.pt"
    yolo_confidence_threshold: float = 0.25
    max_image_bytes: int = 10_000_000
    ocr_enabled: bool = True
    ocr_language: str = "fin+eng"
    ocr_tesseract_cmd: str = "tesseract"
    ocr_tessdata_dir: str = ""
    ocr_timeout_seconds: int = 30
    vision_prompt: str = (
        "Kuvaile kuva yksityiskohtaisesti suomeksi tiivistelmää varten. "
        "Kerro ihmiset, eläimet, esineet, toiminta, ympäristö "
        "ja mahdollinen kuvassa näkyvä teksti sanatarkasti. "
        "Vastaa tiiviisti, enintään muutamalla virkkeellä."
    )
    vision_max_tokens: int = 800
    direct_prompt: str = (
        "Tiivistä tämän kuvan sisältö tiiviiksi, selkeäksi ja sujuvaksi "
        "suomenkieliseksi yhteenvedoksi. Kerro mitä kuvassa näkyy ja toista "
        "mahdollinen kuvassa näkyvä teksti. Vastaa pelkällä tiivistelmällä "
        "ilman alustuksia, sillä se luetaan ääneen."
    )


@dataclass(frozen=True)
class MemeConfig:
    max_image_bytes: int = 10_000_000
    yolo_model: str = "yolo26n.pt"
    yolo_confidence_threshold: float = 0.25
    ocr_enabled: bool = True
    ocr_language: str = "fin+eng"
    ocr_tesseract_cmd: str = "tesseract"
    ocr_tessdata_dir: str = ""
    ocr_timeout_seconds: int = 30
    vision_prompt: str = (
        "Kuvaile kuva yksityiskohtaisesti suomeksi meemiä varten. "
        "Kerro ihmiset, eläimet, esineet, toiminta, ilmeet, ympäristö "
        "ja mahdollinen kuvassa näkyvä teksti sanatarkasti. "
        "Vastaa tiiviisti, enintään muutamalla virkkeellä."
    )
    vision_max_tokens: int = 500
    caption_num_predict: int = 120
    direct_prompt: str = (
        "Keksi tähän kuvaan hauska suomenkielinen meemiteksti. "
        "Vastaa täsmälleen kahdella eri rivillä: ensimmäisellä rivillä "
        "YLÄ: <lyhyt iskulause, 4-6 sanaa> ja toisella rivillä "
        "ALA: <lyhyt punchline, 4-6 sanaa>. Molemmat rivit enintään 6 sanaa. "
        "Älä yhdistä molempia samalle riville. "
        "Ei muuta tekstiä, ei lainausmerkkejä."
    )
    system_prompt: str = (
        "Keksi kuvaan hauska suomenkielinen meemiteksti. "
        "Saat kuvahavainnot, kuvasta luetun tekstin ja käyttäjän vihjeen. "
        "Vastaa täsmälleen kahdella eri rivillä: ensimmäisellä rivillä "
        "YLÄ: <lyhyt isku­lause, 4-6 sanaa> ja toisella rivillä "
        "ALA: <lyhyt punchline, 4-6 sanaa>. Molemmat rivit enintään 6 sanaa. "
        "Älä yhdistä molempia samalle riville. "
        "Ei muuta tekstiä, ei lainausmerkkejä."
    )
    max_top_chars: int = 40
    max_bottom_chars: int = 40
    max_top_words: int = 6
    max_bottom_words: int = 6
    min_font_size: int = 20
    max_caption_fraction: float = 0.22
    output_max_width: int = 1080
    jpeg_quality: int = 90


@dataclass(frozen=True)
class CraftyConfig:
    base_url: str = "https://localhost:8443"
    api_token: str = ""
    timeout_seconds: int = 10
    verify_ssl: bool = False
    default_server_id: str = ""

    @property
    def is_configured(self) -> bool:
        return bool(self.api_token)


@dataclass(frozen=True)
class MumbleConfig:
    host: str = ""
    port: int = 64738
    user: str = "P-iv-Botti"
    password: str = ""
    channel: str = ""
    auto_deafen: bool = True
    auto_mute: bool = True
    reconnect_delay_seconds: int = 10
    certfile: str = ""
    keyfile: str = ""
    stats_timeout_seconds: float = 2.0

    @property
    def is_configured(self) -> bool:
        return bool(self.host)


@dataclass(frozen=True)
class MuminaConfig:
    """Mumina server presence for `!mumina`, read through Mumina's `mumina-bot-bridge`."""

    # host[:port] or invite URI mumina://host:port#sha256:... (also pins the certificate).
    server: str = ""
    password: str = ""
    nickname: str = "P-iv-Botti"
    # Expected server certificate fingerprint (sha256:...); not needed with an invite URI.
    fingerprint: str = ""
    # Pin an unknown server certificate on first connect instead of refusing.
    trust_on_first_use: bool = False
    bridge_path: str = "mumina-bot-bridge"
    # Bot identity (identity.key) and pinned certificates (known_servers.txt).
    data_dir: str = "storage/mumina"
    timeout_seconds: float = 10.0
    # Reuse a snapshot this long so repeated !mumina calls don't reconnect every time.
    cache_seconds: float = 15.0

    @property
    def is_configured(self) -> bool:
        return bool(self.server)


@dataclass(frozen=True)
class RenderingConfig:
    theme: str = "xp"
    card_width: int = 960
    font_family: str = "auto"
    animated: bool = True
    video_format: str = "mp4"
    ffmpeg_path: str = "ffmpeg"
    waifu_enabled: bool = True
    sound_enabled: bool = True


@dataclass(frozen=True)
class MaratonConfig:
    enabled: bool = True
    event_date: str = "2027-09-05"
    send_time: str = "09:00"
    timezone: str = "Europe/Helsinki"
    check_interval_seconds: int = 60
    chat_ids: tuple[int, ...] = ()
    use_card: bool = True


@dataclass(frozen=True)
class NiiloConfig:
    enabled: bool = True
    person_name: str = "Niilo"
    reference_dir: str = "storage/niilo"
    model_name: str = "buffalo_s"
    model_root: str = "storage/models/insightface"
    det_size: int = 640
    det_threshold: float = 0.5
    similarity_threshold: float = 0.45
    max_image_bytes: int = 10_000_000
    max_video_bytes: int = 20_000_000
    video_sample_interval_seconds: float = 1.0
    max_video_frames: int = 30


@dataclass(frozen=True)
class PuhekuvaConfig:
    max_image_bytes: int = 10_000_000
    face_model_name: str = "buffalo_s"
    face_model_root: str = "storage/models/insightface"
    face_det_size: int = 640
    face_det_threshold: float = 0.5
    fps: int = 25
    max_output_dimension: int = 720
    max_duration_seconds: float = 60.0
    mouth_scale: float = 1.0
    body_scale: float = 1.0
    limb_scale: float = 1.0
    pose_model_name: str = "yolo26n-pose.pt"
    pose_confidence_threshold: float = 0.25
    video_crf: int = 23
    audio_bitrate: str = "96k"
    ffmpeg_path: str = "ffmpeg"
    render_timeout_seconds: int = 180


@dataclass(frozen=True)
class BotConfig:
    telegram_bot_token: str
    storage_dir: Path
    max_reply_length: int
    weather: WeatherConfig
    cs2_rss: Cs2RssConfig
    naama: NaamaConfig
    ollama: OllamaConfig = OllamaConfig()
    eyes: EyesConfig = EyesConfig()
    twitch: TwitchConfig = TwitchConfig()
    paranna: ParannaConfig = ParannaConfig()
    tts: TtsConfig = TtsConfig()
    telkkari: TelkkariConfig = TelkkariConfig()
    stt: SttConfig = SttConfig()
    reminder: ReminderConfig = ReminderConfig()
    tiivista: TiivistaConfig = TiivistaConfig()
    meme: MemeConfig = MemeConfig()
    crafty: CraftyConfig = CraftyConfig()
    mumble: MumbleConfig = MumbleConfig()
    mumina: MuminaConfig = MuminaConfig()
    rendering: RenderingConfig = RenderingConfig()
    maraton: MaratonConfig = MaratonConfig()
    niilo: NiiloConfig = NiiloConfig()
    puhekuva: PuhekuvaConfig = PuhekuvaConfig()







    # Backward compatibility properties
    @property
    def openweather_api_key(self) -> str:
        return self.weather.openweather_api_key

    @property
    def weathercam_stations_url(self) -> str:
        return self.weather.weathercam_stations_url

    @property
    def weathercam_image_base_url(self) -> str:
        return self.weather.weathercam_image_base_url

    @property
    def openweather_current_url(self) -> str:
        return self.weather.openweather_current_url

    @property
    def weather_api_timeout_seconds(self) -> int:
        return self.weather.timeout_seconds

    @property
    def digitraffic_user(self) -> str:
        return self.weather.digitraffic_user

    @property
    def steam_cs2_rss_url(self) -> str:
        return self.cs2_rss.url

    @property
    def steam_rss_poll_interval_seconds(self) -> int:
        return self.cs2_rss.poll_interval_seconds

    @property
    def steam_rss_request_timeout_seconds(self) -> int:
        return self.cs2_rss.request_timeout_seconds

    @property
    def naama_model_name(self) -> str:
        return self.naama.model_name

    @property
    def naama_confidence_threshold(self) -> float:
        return self.naama.confidence_threshold

    @property
    def naama_mask_threshold(self) -> float:
        return self.naama.mask_threshold

    @property
    def naama_max_image_bytes(self) -> int:
        return self.naama.max_image_bytes

    @property
    def ollama_base_url(self) -> str:
        return self.ollama.base_url

    @property
    def ollama_model(self) -> str:
        return self.ollama.model

    @property
    def ollama_default_num_predict(self) -> int:
        return self.ollama.default_num_predict

    @property
    def ollama_max_num_predict(self) -> int:
        return self.ollama.max_num_predict

    @property
    def ollama_num_ctx(self) -> int:
        return self.ollama.num_ctx

    @property
    def ollama_timeout_seconds(self) -> int:
        return self.ollama.timeout_seconds

    @property
    def ollama_system_prompt(self) -> str:
        return self.ollama.system_prompt

    @property
    def twitch_client_id(self) -> str:
        return self.twitch.client_id

    @property
    def twitch_client_secret(self) -> str:
        return self.twitch.client_secret

    @property
    def twitch_channels(self) -> tuple[str, ...]:
        return self.twitch.channels

    @property
    def tts_base_url(self) -> str:
        return self.tts.base_url

    @property
    def tts_timeout_seconds(self) -> int:
        return self.tts.timeout_seconds

    @property
    def tts_format(self) -> str:
        return self.tts.format

    @property
    def tts_error_message(self) -> str:
        return self.tts.error_message

    @property
    def tts_language(self) -> str:
        return self.tts.language

    @property
    def tts_speed(self) -> float:
        return self.tts.speed

    @property
    def tts_num_step(self) -> int:
        return self.tts.num_step

    @property
    def tts_guidance_scale(self) -> float:
        return self.tts.guidance_scale

    @property
    def tts_reencode_audio(self) -> bool:
        return self.tts.reencode_audio

    @property
    def tts_ffmpeg_path(self) -> str:
        return self.tts.ffmpeg_path

    @property
    def tts_audio_sample_rate(self) -> int:
        return self.tts.audio_sample_rate

    @property
    def tts_audio_channels(self) -> int:
        return self.tts.audio_channels

    @property
    def tts_audio_bitrate(self) -> str:
        return self.tts.audio_bitrate

    @property
    def stt_base_url(self) -> str:
        return self.stt.base_url

    @property
    def stt_timeout_seconds(self) -> int:
        return self.stt.timeout_seconds

    @property
    def stt_beam_size(self) -> int:
        return self.stt.beam_size

    @property
    def stt_vad_filter(self) -> bool:
        return self.stt.vad_filter

    @property
    def stt_word_timestamps(self) -> bool:
        return self.stt.word_timestamps

    @property
    def stt_initial_prompt(self) -> str:
        return self.stt.initial_prompt


    @classmethod

    def from_environment(cls) -> "BotConfig":
        project_root = Path(__file__).resolve().parent.parent
        _load_env_file(project_root / ".env")

        token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
        if not token:
            raise ValueError("TELEGRAM_BOT_TOKEN is required")

        storage_dir = Path(
            os.getenv("STORAGE_DIR", str(project_root / "storage"))
        ).resolve()
        storage_dir.mkdir(parents=True, exist_ok=True)

        naama_confidence_threshold = float(
            os.getenv("NAAMA_CONFIDENCE_THRESHOLD", "0.15")
        )
        if not 0 <= naama_confidence_threshold <= 1:
            raise ValueError("NAAMA_CONFIDENCE_THRESHOLD must be between 0 and 1")
        naama_mask_threshold = float(
            os.getenv("NAAMA_MASK_THRESHOLD", "0.35")
        )
        if not 0 <= naama_mask_threshold <= 1:
            raise ValueError("NAAMA_MASK_THRESHOLD must be between 0 and 1")
        naama_max_image_bytes = int(
            os.getenv("NAAMA_MAX_IMAGE_BYTES", "10000000")
        )
        if naama_max_image_bytes < 1:
            raise ValueError("NAAMA_MAX_IMAGE_BYTES must be >= 1")
        # An empty model name disables face landmarks (YOLO pose is used instead)
        naama_face_model_name = os.getenv("NAAMA_FACE_MODEL_NAME", "buffalo_s").strip()
        naama_face_model_root = os.getenv(
            "NAAMA_FACE_MODEL_ROOT", str(storage_dir / "models" / "insightface")
        ).strip()
        if not naama_face_model_root:
            raise ValueError("NAAMA_FACE_MODEL_ROOT must not be empty")
        naama_face_det_size = int(os.getenv("NAAMA_FACE_DET_SIZE", "640"))
        if not 128 <= naama_face_det_size <= 2048:
            raise ValueError("NAAMA_FACE_DET_SIZE must be between 128 and 2048")
        naama_face_det_threshold = float(
            os.getenv("NAAMA_FACE_DET_THRESHOLD", "0.5")
        )
        if not 0 <= naama_face_det_threshold <= 1:
            raise ValueError("NAAMA_FACE_DET_THRESHOLD must be between 0 and 1")

        ollama_default_num_predict = int(
            os.getenv("OLLAMA_DEFAULT_NUM_PREDICT", "100")
        )
        if ollama_default_num_predict < 1:
            raise ValueError("OLLAMA_DEFAULT_NUM_PREDICT must be >= 1")
        ollama_max_num_predict = int(
            os.getenv("OLLAMA_MAX_NUM_PREDICT", "2000")
        )
        if ollama_max_num_predict < 1:
            raise ValueError("OLLAMA_MAX_NUM_PREDICT must be >= 1")
        ollama_num_ctx = int(os.getenv("OLLAMA_NUM_CTX", "2048"))
        if ollama_num_ctx < 1:
            raise ValueError("OLLAMA_NUM_CTX must be >= 1")
        ollama_timeout_seconds = int(
            os.getenv("OLLAMA_TIMEOUT_SECONDS", "120")
        )
        if ollama_timeout_seconds < 1:
            raise ValueError("OLLAMA_TIMEOUT_SECONDS must be >= 1")
        default_system = "Vastaa aina suomeksi suoraan ja tiiviisti."
        ollama_system_prompt = os.getenv("OLLAMA_SYSTEM_PROMPT", default_system).strip()

        weather_config = WeatherConfig(
            openweather_api_key=os.getenv("OPENWEATHER_API_KEY", "").strip(),
            weathercam_stations_url=os.getenv(
                "WEATHERCAM_STATIONS_URL",
                "https://tie.digitraffic.fi/api/weathercam/v1/stations",
            ).strip(),
            weathercam_image_base_url=os.getenv(
                "WEATHERCAM_IMAGE_BASE_URL", "https://weathercam.digitraffic.fi"
            ).strip(),
            openweather_current_url=os.getenv(
                "OPENWEATHER_CURRENT_URL",
                "https://api.openweathermap.org/data/2.5/weather",
            ).strip(),
            timeout_seconds=int(
                os.getenv("WEATHER_API_TIMEOUT_SECONDS", "30")
            ),
            digitraffic_user=os.getenv("DIGITRAFFIC_USER", "telegram-bot-1.0").strip(),
        )

        cs2_rss_config = Cs2RssConfig(
            url=os.getenv(
                "STEAM_CS2_RSS_URL", "https://steamcommunity.com/games/csgo/rss/"
            ).strip(),
            poll_interval_seconds=int(
                os.getenv("STEAM_RSS_POLL_INTERVAL_SECONDS", "300")
            ),
            request_timeout_seconds=int(
                os.getenv("STEAM_RSS_REQUEST_TIMEOUT_SECONDS", "30")
            ),
        )

        naama_config = NaamaConfig(
            model_name=os.getenv("NAAMA_MODEL_NAME", "yolo26n-seg.pt").strip(),
            confidence_threshold=naama_confidence_threshold,
            mask_threshold=naama_mask_threshold,
            max_image_bytes=naama_max_image_bytes,
            face_model_name=naama_face_model_name,
            face_model_root=naama_face_model_root,
            face_det_size=naama_face_det_size,
            face_det_threshold=naama_face_det_threshold,
        )

        ollama_config = OllamaConfig(
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip(),
            model=os.getenv("OLLAMA_MODEL", "gemma3").strip(),
            default_num_predict=ollama_default_num_predict,
            max_num_predict=ollama_max_num_predict,
            num_ctx=ollama_num_ctx,
            timeout_seconds=ollama_timeout_seconds,
            system_prompt=ollama_system_prompt,
        )

        eyes_timeout_seconds = int(os.getenv("EYES_TIMEOUT_SECONDS", "60"))
        if eyes_timeout_seconds < 1:
            raise ValueError("EYES_TIMEOUT_SECONDS must be >= 1")
        eyes_max_tokens = int(os.getenv("EYES_MAX_TOKENS", "500"))
        if not 1 <= eyes_max_tokens <= 4096:
            raise ValueError("EYES_MAX_TOKENS must be between 1 and 4096")
        eyes_max_image_dimension = int(os.getenv("EYES_MAX_IMAGE_DIMENSION", "1024"))
        if not 100 <= eyes_max_image_dimension <= 4000:
            raise ValueError("EYES_MAX_IMAGE_DIMENSION must be between 100 and 4000")
        eyes_jpeg_quality = int(os.getenv("EYES_JPEG_QUALITY", "85"))
        if not 1 <= eyes_jpeg_quality <= 100:
            raise ValueError("EYES_JPEG_QUALITY must be between 1 and 100")
        eyes_config = EyesConfig(
            base_url=os.getenv("EYES_BASE_URL", "https://eyes.tsih.fi/v1").strip(),
            model=os.getenv("EYES_MODEL", "eyes-gemma-4-12b-q4").strip(),
            timeout_seconds=eyes_timeout_seconds,
            max_tokens=eyes_max_tokens,
            max_image_dimension=eyes_max_image_dimension,
            jpeg_quality=eyes_jpeg_quality,
        )

        raw_channels = os.getenv("TWITCH_CHANNELS", "").strip()
        twitch_channels = tuple(
            c.strip().lower() for c in raw_channels.split(",") if c.strip()
        )
        twitch_config = TwitchConfig(
            client_id=os.getenv("TWITCH_CLIENT_ID", "").strip(),
            client_secret=os.getenv("TWITCH_CLIENT_SECRET", "").strip(),
            channels=twitch_channels,
            token_url=os.getenv(
                "TWITCH_TOKEN_URL", "https://id.twitch.tv/oauth2/token"
            ).strip(),
            helix_base_url=os.getenv(
                "TWITCH_HELIX_BASE_URL", "https://api.twitch.tv/helix"
            ).strip(),
            poll_interval_seconds=int(
                os.getenv("TWITCH_POLL_INTERVAL_SECONDS", "60")
            ),
        )


        paranna_config = ParannaConfig(
            model_path=os.getenv(
                "PARANNA_MODEL_PATH", "storage/models/RealESRGAN_x4plus_anime_6B.pth"
            ).strip(),
            model_url=os.getenv(
                "PARANNA_MODEL_URL",
                "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth",
            ).strip(),
            tile_size=int(os.getenv("PARANNA_TILE_SIZE", "256")),
            tile_pad=int(os.getenv("PARANNA_TILE_PAD", "10")),
            max_input_dimension=int(os.getenv("PARANNA_MAX_INPUT_DIMENSION", "2560")),
            max_output_dimension=int(os.getenv("PARANNA_MAX_OUTPUT_DIMENSION", "4096")),
            jpeg_quality=int(os.getenv("PARANNA_JPEG_QUALITY", "95")),
            max_image_bytes=int(os.getenv("PARANNA_MAX_IMAGE_BYTES", "15000000")),
        )

        tts_config = TtsConfig(
            base_url=os.getenv("TTS_BASE_URL", "http://localhost:8080").strip(),
            timeout_seconds=int(os.getenv("TTS_TIMEOUT_SECONDS", "60")),
            format=os.getenv("TTS_FORMAT", "ogg").strip(),
            error_message=os.getenv(
                "TTS_ERROR_MESSAGE", "Virhe puheen synteesissä."
            ).strip(),
            language=os.getenv("TTS_LANGUAGE", "fi").strip(),
            speed=float(os.getenv("TTS_SPEED", "1.0")),
            num_step=int(os.getenv("TTS_NUM_STEP", "32")),
            guidance_scale=float(os.getenv("TTS_GUIDANCE_SCALE", "2.0")),
            reencode_audio=(
                os.getenv("TTS_REENCODE_AUDIO", "true").strip().lower() == "true"
            ),
            ffmpeg_path=os.getenv("TTS_FFMPEG_PATH", "ffmpeg").strip(),
            audio_sample_rate=int(os.getenv("TTS_AUDIO_SAMPLE_RATE", "48000")),
            audio_channels=int(os.getenv("TTS_AUDIO_CHANNELS", "1")),
            audio_bitrate=os.getenv("TTS_AUDIO_BITRATE", "32k").strip(),
        )

        raw_telkkari_channels = os.getenv(
            "TELKKARI_DEFAULT_CHANNELS", "1,2,3,4,5,6"
        ).strip()
        telkkari_default_channels = tuple(
            int(c.strip())
            for c in raw_telkkari_channels.split(",")
            if c.strip().isdigit()
        )
        if not telkkari_default_channels:
            telkkari_default_channels = (1, 2, 3, 4, 5, 6)

        telkkari_config = TelkkariConfig(
            epg_url=os.getenv(
                "TELKKARI_EPG_URL",
                "https://epgshare01.online/epgshare01/epg_ripper_FI1.xml.gz",
            ).strip(),
            default_channels=telkkari_default_channels,
            cache_timeout_seconds=int(
                os.getenv("TELKKARI_CACHE_TIMEOUT_SECONDS", "1800")
            ),
            timeout_seconds=int(os.getenv("TELKKARI_TIMEOUT_SECONDS", "30")),
        )

        stt_beam_size = int(os.getenv("STT_BEAM_SIZE", "5"))
        if stt_beam_size < 1:
            raise ValueError("STT_BEAM_SIZE must be >= 1")

        stt_timeout_seconds = int(os.getenv("STT_TIMEOUT_SECONDS", "60"))
        if stt_timeout_seconds < 1:
            raise ValueError("STT_TIMEOUT_SECONDS must be >= 1")

        stt_config = SttConfig(
            base_url=os.getenv("STT_BASE_URL", "http://localhost:8001").strip(),
            timeout_seconds=stt_timeout_seconds,
            beam_size=stt_beam_size,
            vad_filter=(
                os.getenv("STT_VAD_FILTER", "true").strip().lower() == "true"
            ),
            word_timestamps=(
                os.getenv("STT_WORD_TIMESTAMPS", "false").strip().lower() == "true"
            ),
            initial_prompt=os.getenv("STT_INITIAL_PROMPT", "").strip(),
        )

        reminder_check_interval_seconds = int(
            os.getenv("REMINDER_CHECK_INTERVAL_SECONDS", "5")
        )
        if reminder_check_interval_seconds < 1:
            raise ValueError("REMINDER_CHECK_INTERVAL_SECONDS must be >= 1")

        reminder_max_per_chat = int(
            os.getenv("REMINDER_MAX_PER_CHAT", "50")
        )
        if reminder_max_per_chat < 1:
            raise ValueError("REMINDER_MAX_PER_CHAT must be >= 1")

        reminder_config = ReminderConfig(
            check_interval_seconds=reminder_check_interval_seconds,
            max_per_chat=reminder_max_per_chat,
        )

        tiivista_timeout_seconds = int(os.getenv("TIIVISTA_TIMEOUT_SECONDS", "60"))
        if tiivista_timeout_seconds < 1:
            raise ValueError("TIIVISTA_TIMEOUT_SECONDS must be >= 1")

        tiivista_max_web_page_bytes = int(
            os.getenv("TIIVISTA_MAX_WEB_PAGE_BYTES", "2000000")
        )
        if tiivista_max_web_page_bytes < 1:
            raise ValueError("TIIVISTA_MAX_WEB_PAGE_BYTES must be >= 1")

        tiivista_max_text_length = int(
            os.getenv("TIIVISTA_MAX_TEXT_LENGTH", "12000")
        )
        if tiivista_max_text_length < 1:
            raise ValueError("TIIVISTA_MAX_TEXT_LENGTH must be >= 1")

        tiivista_summary_num_predict = int(
            os.getenv("TIIVISTA_SUMMARY_NUM_PREDICT", "300")
        )
        if tiivista_summary_num_predict < 1:
            raise ValueError("TIIVISTA_SUMMARY_NUM_PREDICT must be >= 1")

        tiivista_caption_num_words = int(
            os.getenv("TIIVISTA_CAPTION_NUM_WORDS", "3")
        )
        if tiivista_caption_num_words < 1:
            raise ValueError("TIIVISTA_CAPTION_NUM_WORDS must be >= 1")

        tiivista_yolo_confidence_threshold = float(
            os.getenv("TIIVISTA_YOLO_CONFIDENCE_THRESHOLD", "0.25")
        )
        if not 0 <= tiivista_yolo_confidence_threshold <= 1:
            raise ValueError(
                "TIIVISTA_YOLO_CONFIDENCE_THRESHOLD must be between 0 and 1"
            )

        tiivista_max_image_bytes = int(
            os.getenv("TIIVISTA_MAX_IMAGE_BYTES", "10000000")
        )
        if tiivista_max_image_bytes < 1:
            raise ValueError("TIIVISTA_MAX_IMAGE_BYTES must be >= 1")

        tiivista_ocr_enabled = (
            os.getenv("TIIVISTA_OCR_ENABLED", "true").strip().lower() == "true"
        )
        tiivista_ocr_language = os.getenv(
            "TIIVISTA_OCR_LANGUAGE", "fin+eng"
        ).strip()
        tiivista_ocr_tesseract_cmd = os.getenv(
            "TIIVISTA_OCR_TESSERACT_CMD", "tesseract"
        ).strip()
        tiivista_ocr_tessdata_dir = os.getenv(
            "TIIVISTA_OCR_TESSDATA_DIR", ""
        ).strip()
        tiivista_ocr_timeout_seconds = int(
            os.getenv("TIIVISTA_OCR_TIMEOUT_SECONDS", "30")
        )
        if tiivista_ocr_timeout_seconds < 1:
            raise ValueError("TIIVISTA_OCR_TIMEOUT_SECONDS must be >= 1")

        default_tiivista_vision_prompt = TiivistaConfig.vision_prompt
        tiivista_vision_prompt = os.getenv(
            "TIIVISTA_VISION_PROMPT", default_tiivista_vision_prompt
        ).strip()
        if not tiivista_vision_prompt:
            raise ValueError("TIIVISTA_VISION_PROMPT must not be empty")

        tiivista_vision_max_tokens = int(
            os.getenv("TIIVISTA_VISION_MAX_TOKENS", "800")
        )
        if not 1 <= tiivista_vision_max_tokens <= 4096:
            raise ValueError("TIIVISTA_VISION_MAX_TOKENS must be between 1 and 4096")

        default_tiivista_direct_prompt = TiivistaConfig.direct_prompt
        tiivista_direct_prompt = os.getenv(
            "TIIVISTA_DIRECT_PROMPT", default_tiivista_direct_prompt
        ).strip()
        if not tiivista_direct_prompt:
            raise ValueError("TIIVISTA_DIRECT_PROMPT must not be empty")

        default_tiivista_prompt = (
            "Tiivistä annettu teksti tiiviiksi, selkeäksi ja sujuvaksi suomenkieliseksi "
            "yhteenvedoksi. Vastaa pelkällä tiivistelmällä ilman alustuksia, sillä se luetaan ääneen."
        )

        tiivista_config = TiivistaConfig(
            timeout_seconds=tiivista_timeout_seconds,
            max_web_page_bytes=tiivista_max_web_page_bytes,
            max_text_length=tiivista_max_text_length,
            summary_num_predict=tiivista_summary_num_predict,
            user_agent=os.getenv(
                "TIIVISTA_USER_AGENT", "Mozilla/5.0 (compatible; P-iv-Botti/1.0)"
            ).strip(),
            system_prompt=os.getenv(
                "TIIVISTA_SYSTEM_PROMPT", default_tiivista_prompt
            ).strip(),
            caption_num_words=tiivista_caption_num_words,
            yolo_model=os.getenv("TIIVISTA_YOLO_MODEL", "yolo26n.pt").strip(),
            yolo_confidence_threshold=tiivista_yolo_confidence_threshold,
            max_image_bytes=tiivista_max_image_bytes,
            ocr_enabled=tiivista_ocr_enabled,
            ocr_language=tiivista_ocr_language,
            ocr_tesseract_cmd=tiivista_ocr_tesseract_cmd,
            ocr_tessdata_dir=tiivista_ocr_tessdata_dir,
            ocr_timeout_seconds=tiivista_ocr_timeout_seconds,
            vision_prompt=tiivista_vision_prompt,
            vision_max_tokens=tiivista_vision_max_tokens,
            direct_prompt=tiivista_direct_prompt,
        )

        meme_max_image_bytes = int(
            os.getenv("MEME_MAX_IMAGE_BYTES", "10000000")
        )
        if meme_max_image_bytes < 1:
            raise ValueError("MEME_MAX_IMAGE_BYTES must be >= 1")

        meme_yolo_confidence_threshold = float(
            os.getenv("MEME_YOLO_CONFIDENCE_THRESHOLD", "0.25")
        )
        if not 0 <= meme_yolo_confidence_threshold <= 1:
            raise ValueError(
                "MEME_YOLO_CONFIDENCE_THRESHOLD must be between 0 and 1"
            )

        meme_ocr_enabled = (
            os.getenv("MEME_OCR_ENABLED", "true").strip().lower() == "true"
        )
        meme_ocr_language = os.getenv(
            "MEME_OCR_LANGUAGE", "fin+eng"
        ).strip()
        meme_ocr_tesseract_cmd = os.getenv(
            "MEME_OCR_TESSERACT_CMD", "tesseract"
        ).strip()
        meme_ocr_tessdata_dir = os.getenv(
            "MEME_OCR_TESSDATA_DIR", ""
        ).strip()
        meme_ocr_timeout_seconds = int(
            os.getenv("MEME_OCR_TIMEOUT_SECONDS", "30")
        )
        if meme_ocr_timeout_seconds < 1:
            raise ValueError("MEME_OCR_TIMEOUT_SECONDS must be >= 1")

        meme_caption_num_predict = int(
            os.getenv("MEME_CAPTION_NUM_PREDICT", "120")
        )
        if meme_caption_num_predict < 1:
            raise ValueError("MEME_CAPTION_NUM_PREDICT must be >= 1")

        default_meme_prompt = MemeConfig.system_prompt
        meme_system_prompt = os.getenv(
            "MEME_SYSTEM_PROMPT", default_meme_prompt
        ).strip()
        if not meme_system_prompt:
            raise ValueError("MEME_SYSTEM_PROMPT must not be empty")

        default_meme_vision_prompt = MemeConfig.vision_prompt
        meme_vision_prompt = os.getenv(
            "MEME_VISION_PROMPT", default_meme_vision_prompt
        ).strip()
        if not meme_vision_prompt:
            raise ValueError("MEME_VISION_PROMPT must not be empty")

        default_meme_direct_prompt = MemeConfig.direct_prompt
        meme_direct_prompt = os.getenv(
            "MEME_DIRECT_PROMPT", default_meme_direct_prompt
        ).strip()
        if not meme_direct_prompt:
            raise ValueError("MEME_DIRECT_PROMPT must not be empty")

        meme_vision_max_tokens = int(os.getenv("MEME_VISION_MAX_TOKENS", "500"))
        if not 1 <= meme_vision_max_tokens <= 4096:
            raise ValueError("MEME_VISION_MAX_TOKENS must be between 1 and 4096")

        meme_max_top_chars = int(os.getenv("MEME_MAX_TOP_CHARS", "40"))
        if meme_max_top_chars < 1:
            raise ValueError("MEME_MAX_TOP_CHARS must be >= 1")

        meme_max_bottom_chars = int(os.getenv("MEME_MAX_BOTTOM_CHARS", "40"))
        if meme_max_bottom_chars < 1:
            raise ValueError("MEME_MAX_BOTTOM_CHARS must be >= 1")

        meme_max_top_words = int(os.getenv("MEME_MAX_TOP_WORDS", "6"))
        if not 1 <= meme_max_top_words <= 20:
            raise ValueError("MEME_MAX_TOP_WORDS must be between 1 and 20")

        meme_max_bottom_words = int(os.getenv("MEME_MAX_BOTTOM_WORDS", "6"))
        if not 1 <= meme_max_bottom_words <= 20:
            raise ValueError("MEME_MAX_BOTTOM_WORDS must be between 1 and 20")

        meme_min_font_size = int(os.getenv("MEME_MIN_FONT_SIZE", "20"))
        if not 8 <= meme_min_font_size <= 100:
            raise ValueError("MEME_MIN_FONT_SIZE must be between 8 and 100")

        meme_max_caption_fraction = float(
            os.getenv("MEME_MAX_CAPTION_FRACTION", "0.22")
        )
        if not 0.05 <= meme_max_caption_fraction <= 0.45:
            raise ValueError("MEME_MAX_CAPTION_FRACTION must be between 0.05 and 0.45")

        meme_output_max_width = int(os.getenv("MEME_OUTPUT_MAX_WIDTH", "1080"))
        if not 100 <= meme_output_max_width <= 4000:
            raise ValueError("MEME_OUTPUT_MAX_WIDTH must be between 100 and 4000")

        meme_jpeg_quality = int(os.getenv("MEME_JPEG_QUALITY", "90"))
        if not 1 <= meme_jpeg_quality <= 100:
            raise ValueError("MEME_JPEG_QUALITY must be between 1 and 100")

        meme_config = MemeConfig(
            max_image_bytes=meme_max_image_bytes,
            yolo_model=os.getenv("MEME_YOLO_MODEL", "yolo26n.pt").strip(),
            yolo_confidence_threshold=meme_yolo_confidence_threshold,
            ocr_enabled=meme_ocr_enabled,
            ocr_language=meme_ocr_language,
            ocr_tesseract_cmd=meme_ocr_tesseract_cmd,
            ocr_tessdata_dir=meme_ocr_tessdata_dir,
            ocr_timeout_seconds=meme_ocr_timeout_seconds,
            vision_prompt=meme_vision_prompt,
            vision_max_tokens=meme_vision_max_tokens,
            caption_num_predict=meme_caption_num_predict,
            direct_prompt=meme_direct_prompt,
            system_prompt=meme_system_prompt,
            max_top_chars=meme_max_top_chars,
            max_bottom_chars=meme_max_bottom_chars,
            max_top_words=meme_max_top_words,
            max_bottom_words=meme_max_bottom_words,
            min_font_size=meme_min_font_size,
            max_caption_fraction=meme_max_caption_fraction,
            output_max_width=meme_output_max_width,
            jpeg_quality=meme_jpeg_quality,
        )

        crafty_timeout_seconds = int(os.getenv("CRAFTY_TIMEOUT_SECONDS", "10"))
        if crafty_timeout_seconds < 1:
            raise ValueError("CRAFTY_TIMEOUT_SECONDS must be >= 1")

        crafty_config = CraftyConfig(
            base_url=os.getenv("CRAFTY_BASE_URL", "https://localhost:8443").strip(),
            api_token=os.getenv("CRAFTY_API_TOKEN", "").strip(),
            timeout_seconds=crafty_timeout_seconds,
            verify_ssl=(
                os.getenv("CRAFTY_VERIFY_SSL", "false").strip().lower() == "true"
            ),
            default_server_id=os.getenv("CRAFTY_DEFAULT_SERVER_ID", "").strip(),
        )

        mumble_port = int(os.getenv("MUMBLE_PORT", "64738"))
        if not (1 <= mumble_port <= 65535):
            raise ValueError("MUMBLE_PORT must be between 1 and 65535")

        mumble_reconnect_delay = int(
            os.getenv("MUMBLE_RECONNECT_DELAY_SECONDS", "10")
        )
        if mumble_reconnect_delay < 1:
            raise ValueError("MUMBLE_RECONNECT_DELAY_SECONDS must be >= 1")

        mumble_stats_timeout = float(
            os.getenv("MUMBLE_STATS_TIMEOUT_SECONDS", "2.0")
        )
        if mumble_stats_timeout <= 0:
            raise ValueError("MUMBLE_STATS_TIMEOUT_SECONDS must be > 0")

        mumble_config = MumbleConfig(
            host=os.getenv("MUMBLE_HOST", "").strip(),
            port=mumble_port,
            user=os.getenv("MUMBLE_USER", "P-iv-Botti").strip() or "P-iv-Botti",
            password=os.getenv("MUMBLE_PASSWORD", "").strip(),
            channel=os.getenv("MUMBLE_CHANNEL", "").strip(),
            auto_deafen=(
                os.getenv("MUMBLE_AUTO_DEAFEN", "true").strip().lower() == "true"
            ),
            auto_mute=(
                os.getenv("MUMBLE_AUTO_MUTE", "true").strip().lower() == "true"
            ),
            reconnect_delay_seconds=mumble_reconnect_delay,
            certfile=os.getenv("MUMBLE_CERTFILE", "").strip(),
            keyfile=os.getenv("MUMBLE_KEYFILE", "").strip(),
            stats_timeout_seconds=mumble_stats_timeout,
        )

        mumina_timeout = float(os.getenv("MUMINA_TIMEOUT_SECONDS", "10.0"))
        if mumina_timeout <= 0:
            raise ValueError("MUMINA_TIMEOUT_SECONDS must be > 0")

        mumina_cache_seconds = float(os.getenv("MUMINA_CACHE_SECONDS", "15.0"))
        if mumina_cache_seconds < 0:
            raise ValueError("MUMINA_CACHE_SECONDS must be >= 0")

        mumina_config = MuminaConfig(
            server=os.getenv("MUMINA_SERVER", "").strip(),
            password=os.getenv("MUMINA_PASSWORD", "").strip(),
            nickname=os.getenv("MUMINA_NICKNAME", "P-iv-Botti").strip() or "P-iv-Botti",
            fingerprint=os.getenv("MUMINA_FINGERPRINT", "").strip(),
            trust_on_first_use=(
                os.getenv("MUMINA_TRUST_ON_FIRST_USE", "false").strip().lower() == "true"
            ),
            bridge_path=(
                os.getenv("MUMINA_BRIDGE_PATH", "mumina-bot-bridge").strip()
                or "mumina-bot-bridge"
            ),
            data_dir=(
                os.getenv("MUMINA_DATA_DIR", "").strip() or str(storage_dir / "mumina")
            ),
            timeout_seconds=mumina_timeout,
            cache_seconds=mumina_cache_seconds,
        )

        render_width_raw = os.getenv("RENDER_CARD_WIDTH", "960").strip()
        try:
            render_card_width = int(render_width_raw)
        except ValueError as exc:
            raise ValueError("RENDER_CARD_WIDTH must be an integer") from exc

        if render_card_width < 300 or render_card_width > 4000:
            raise ValueError("RENDER_CARD_WIDTH must be between 300 and 4000")

        render_video_format = (
            os.getenv("RENDER_VIDEO_FORMAT", "mp4").strip().lower() or "mp4"
        )
        if render_video_format not in ("mp4", "gif", "png"):
            raise ValueError("RENDER_VIDEO_FORMAT must be one of: mp4, gif, png")

        rendering_config = RenderingConfig(
            theme=os.getenv("RENDER_THEME", "xp").strip() or "xp",
            card_width=render_card_width,
            font_family=os.getenv("RENDER_FONT_FAMILY", "auto").strip() or "auto",
            animated=(os.getenv("RENDER_ANIMATED", "true").strip().lower() != "false"),
            video_format=render_video_format,
            ffmpeg_path=os.getenv("RENDER_FFMPEG_PATH", "ffmpeg").strip() or "ffmpeg",
            waifu_enabled=(os.getenv("RENDER_WAIFU", "true").strip().lower() != "false"),
            sound_enabled=(os.getenv("RENDER_SOUND", "true").strip().lower() != "false"),
        )

        maraton_enabled = (
            os.getenv("MARATON_ENABLED", "true").strip().lower() == "true"
        )
        maraton_event_date = os.getenv("MARATON_EVENT_DATE", "2027-09-05").strip()
        try:
            date.fromisoformat(maraton_event_date)
        except ValueError as exc:
            raise ValueError(
                "MARATON_EVENT_DATE must be a valid YYYY-MM-DD date"
            ) from exc

        maraton_send_time = os.getenv("MARATON_SEND_TIME", "09:00").strip()
        send_time_match = re.match(r"^(\d{2}):(\d{2})$", maraton_send_time)
        if not send_time_match:
            raise ValueError("MARATON_SEND_TIME must be in HH:MM format (00:00-23:59)")
        send_hour, send_minute = map(int, send_time_match.groups())
        if not (0 <= send_hour <= 23 and 0 <= send_minute <= 59):
            raise ValueError("MARATON_SEND_TIME must be in HH:MM format (00:00-23:59)")

        maraton_timezone = os.getenv("MARATON_TIMEZONE", "Europe/Helsinki").strip()
        try:
            ZoneInfo(maraton_timezone)
        except (ZoneInfoNotFoundError, KeyError, ValueError) as exc:
            raise ValueError("MARATON_TIMEZONE must be a valid IANA timezone") from exc

        maraton_check_interval_seconds = int(
            os.getenv("MARATON_CHECK_INTERVAL_SECONDS", "60")
        )
        if maraton_check_interval_seconds < 1:
            raise ValueError("MARATON_CHECK_INTERVAL_SECONDS must be >= 1")

        raw_maraton_chat_ids = os.getenv("MARATON_CHAT_IDS", "").strip()
        maraton_chat_ids_list: list[int] = []
        if raw_maraton_chat_ids:
            for item in raw_maraton_chat_ids.split(","):
                chat_id_str = item.strip()
                if not chat_id_str:
                    continue
                try:
                    maraton_chat_ids_list.append(int(chat_id_str))
                except ValueError as exc:
                    raise ValueError(
                        "MARATON_CHAT_IDS must be a comma-separated list of integer chat IDs"
                    ) from exc

        maraton_use_card = (
            os.getenv("MARATON_USE_CARD", "true").strip().lower() == "true"
        )

        maraton_config = MaratonConfig(
            enabled=maraton_enabled,
            event_date=maraton_event_date,
            send_time=maraton_send_time,
            timezone=maraton_timezone,
            check_interval_seconds=maraton_check_interval_seconds,
            chat_ids=tuple(maraton_chat_ids_list),
            use_card=maraton_use_card,
        )

        niilo_enabled = (
            os.getenv("NIILO_ENABLED", "true").strip().lower() == "true"
        )
        niilo_person_name = os.getenv("NIILO_PERSON_NAME", "Niilo").strip()
        if not niilo_person_name:
            raise ValueError("NIILO_PERSON_NAME must not be empty")

        niilo_reference_dir = os.getenv(
            "NIILO_REFERENCE_DIR", str(storage_dir / "niilo")
        ).strip()
        if not niilo_reference_dir:
            raise ValueError("NIILO_REFERENCE_DIR must not be empty")

        niilo_model_name = os.getenv("NIILO_MODEL_NAME", "buffalo_s").strip()
        if not niilo_model_name:
            raise ValueError("NIILO_MODEL_NAME must not be empty")

        niilo_model_root = os.getenv(
            "NIILO_MODEL_ROOT", str(storage_dir / "models" / "insightface")
        ).strip()
        if not niilo_model_root:
            raise ValueError("NIILO_MODEL_ROOT must not be empty")

        niilo_det_size = int(os.getenv("NIILO_DET_SIZE", "640"))
        if not 128 <= niilo_det_size <= 2048:
            raise ValueError("NIILO_DET_SIZE must be between 128 and 2048")

        niilo_det_threshold = float(os.getenv("NIILO_DET_THRESHOLD", "0.5"))
        if not 0.0 <= niilo_det_threshold <= 1.0:
            raise ValueError("NIILO_DET_THRESHOLD must be between 0 and 1")

        niilo_similarity_threshold = float(
            os.getenv("NIILO_SIMILARITY_THRESHOLD", "0.45")
        )
        if not 0.0 <= niilo_similarity_threshold <= 1.0:
            raise ValueError("NIILO_SIMILARITY_THRESHOLD must be between 0 and 1")

        niilo_max_image_bytes = int(
            os.getenv("NIILO_MAX_IMAGE_BYTES", "10000000")
        )
        if niilo_max_image_bytes < 1:
            raise ValueError("NIILO_MAX_IMAGE_BYTES must be >= 1")

        niilo_max_video_bytes = int(
            os.getenv("NIILO_MAX_VIDEO_BYTES", "20000000")
        )
        if niilo_max_video_bytes < 1:
            raise ValueError("NIILO_MAX_VIDEO_BYTES must be >= 1")

        niilo_video_sample_interval_seconds = float(
            os.getenv("NIILO_VIDEO_SAMPLE_INTERVAL_SECONDS", "1.0")
        )
        if niilo_video_sample_interval_seconds <= 0:
            raise ValueError("NIILO_VIDEO_SAMPLE_INTERVAL_SECONDS must be > 0")

        niilo_max_video_frames = int(os.getenv("NIILO_MAX_VIDEO_FRAMES", "30"))
        if niilo_max_video_frames < 1:
            raise ValueError("NIILO_MAX_VIDEO_FRAMES must be >= 1")

        niilo_config = NiiloConfig(
            enabled=niilo_enabled,
            person_name=niilo_person_name,
            reference_dir=niilo_reference_dir,
            model_name=niilo_model_name,
            model_root=niilo_model_root,
            det_size=niilo_det_size,
            det_threshold=niilo_det_threshold,
            similarity_threshold=niilo_similarity_threshold,
            max_image_bytes=niilo_max_image_bytes,
            max_video_bytes=niilo_max_video_bytes,
            video_sample_interval_seconds=niilo_video_sample_interval_seconds,
            max_video_frames=niilo_max_video_frames,
        )

        puhekuva_config = PuhekuvaConfig(
            max_image_bytes=int(os.getenv("PUHEKUVA_MAX_IMAGE_BYTES", "10000000")),
            face_model_name=os.getenv("PUHEKUVA_FACE_MODEL_NAME", "buffalo_s").strip(),
            face_model_root=os.getenv(
                "PUHEKUVA_FACE_MODEL_ROOT", str(storage_dir / "models" / "insightface")
            ).strip(),
            face_det_size=int(os.getenv("PUHEKUVA_FACE_DET_SIZE", "640")),
            face_det_threshold=float(os.getenv("PUHEKUVA_FACE_DET_THRESHOLD", "0.5")),
            fps=int(os.getenv("PUHEKUVA_FPS", "25")),
            max_output_dimension=int(os.getenv("PUHEKUVA_MAX_OUTPUT_DIMENSION", "720")),
            max_duration_seconds=float(os.getenv("PUHEKUVA_MAX_DURATION_SECONDS", "60")),
            mouth_scale=float(os.getenv("PUHEKUVA_MOUTH_SCALE", "1.0")),
            body_scale=float(os.getenv("PUHEKUVA_BODY_SCALE", "1.0")),
            limb_scale=float(os.getenv("PUHEKUVA_LIMB_SCALE", "1.0")),
            # An empty pose model estimates the body from the face
            pose_model_name=os.getenv("PUHEKUVA_POSE_MODEL_NAME", "yolo26n-pose.pt").strip(),
            pose_confidence_threshold=float(
                os.getenv("PUHEKUVA_POSE_CONFIDENCE_THRESHOLD", "0.25")
            ),
            video_crf=int(os.getenv("PUHEKUVA_VIDEO_CRF", "23")),
            audio_bitrate=os.getenv("PUHEKUVA_AUDIO_BITRATE", "96k").strip(),
            ffmpeg_path=os.getenv("PUHEKUVA_FFMPEG_PATH", "ffmpeg").strip(),
            render_timeout_seconds=int(
                os.getenv("PUHEKUVA_RENDER_TIMEOUT_SECONDS", "180")
            ),
        )
        if puhekuva_config.max_image_bytes < 1:
            raise ValueError("PUHEKUVA_MAX_IMAGE_BYTES must be >= 1")
        if not puhekuva_config.face_model_name:
            raise ValueError("PUHEKUVA_FACE_MODEL_NAME must not be empty")
        if not puhekuva_config.face_model_root:
            raise ValueError("PUHEKUVA_FACE_MODEL_ROOT must not be empty")
        if not 128 <= puhekuva_config.face_det_size <= 2048:
            raise ValueError("PUHEKUVA_FACE_DET_SIZE must be between 128 and 2048")
        if not 0 <= puhekuva_config.face_det_threshold <= 1:
            raise ValueError("PUHEKUVA_FACE_DET_THRESHOLD must be between 0 and 1")
        if not 5 <= puhekuva_config.fps <= 60:
            raise ValueError("PUHEKUVA_FPS must be between 5 and 60")
        if not 64 <= puhekuva_config.max_output_dimension <= 4096:
            raise ValueError("PUHEKUVA_MAX_OUTPUT_DIMENSION must be between 64 and 4096")
        if puhekuva_config.max_duration_seconds <= 0:
            raise ValueError("PUHEKUVA_MAX_DURATION_SECONDS must be > 0")
        if not 0 <= puhekuva_config.mouth_scale <= 3:
            raise ValueError("PUHEKUVA_MOUTH_SCALE must be between 0 and 3")
        if not 0 <= puhekuva_config.body_scale <= 3:
            raise ValueError("PUHEKUVA_BODY_SCALE must be between 0 and 3")
        if not 0 <= puhekuva_config.limb_scale <= 3:
            raise ValueError("PUHEKUVA_LIMB_SCALE must be between 0 and 3")
        if not 0 <= puhekuva_config.pose_confidence_threshold <= 1:
            raise ValueError("PUHEKUVA_POSE_CONFIDENCE_THRESHOLD must be between 0 and 1")
        if not 0 <= puhekuva_config.video_crf <= 51:
            raise ValueError("PUHEKUVA_VIDEO_CRF must be between 0 and 51")
        if not puhekuva_config.ffmpeg_path:
            raise ValueError("PUHEKUVA_FFMPEG_PATH must not be empty")
        if puhekuva_config.render_timeout_seconds < 1:
            raise ValueError("PUHEKUVA_RENDER_TIMEOUT_SECONDS must be >= 1")

        return cls(
            telegram_bot_token=token,
            storage_dir=storage_dir,
            max_reply_length=int(os.getenv("MAX_REPLY_LENGTH", "5000")),
            weather=weather_config,
            cs2_rss=cs2_rss_config,
            naama=naama_config,
            ollama=ollama_config,
            eyes=eyes_config,
            twitch=twitch_config,
            paranna=paranna_config,
            tts=tts_config,
            telkkari=telkkari_config,
            stt=stt_config,
            reminder=reminder_config,
            tiivista=tiivista_config,
            meme=meme_config,
            crafty=crafty_config,
            mumble=mumble_config,
            mumina=mumina_config,
            rendering=rendering_config,
            maraton=maraton_config,
            niilo=niilo_config,
            puhekuva=puhekuva_config,
        )




