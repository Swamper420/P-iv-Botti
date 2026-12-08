from __future__ import annotations

import gzip
import html
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from bot.config import BotConfig, WeatherConfig

LOGGER = logging.getLogger(__name__)


def parse_weather_camera_location(
    text: str | None,
) -> tuple[bool, str | None, int | None]:
    """Parse ``!sääkuva <kaupunki> [kulma]``.

    Returns ``(matched, location_query, angle_number)`` where ``angle_number``
    is a 1-based camera-angle selector (``None`` when not given). The trailing
    token is treated as an angle only when it is pure digits and a city name
    precedes it, so ``!sääkuva Helsinki 2`` selects angle 2 while
    ``!sääkuva 2`` alone is treated as a missing city (usage).
    """
    if text is None:
        return False, None, None

    stripped = text.strip()
    lowered = stripped.casefold()

    for prefix in ("!sääkuva", "!saakuva"):
        if not lowered.startswith(prefix):
            continue

        rest = stripped[len(prefix) :]
        if rest and not rest[0].isspace():
            continue

        rest_stripped = rest.strip()
        if not rest_stripped:
            return True, None, None

        # A lone number without a city is not a valid query -> usage.
        if rest_stripped.isdigit():
            return True, None, None

        # Split off a trailing angle number, e.g. "Uusi Kaupunki 2".
        head, sep, tail = rest_stripped.rpartition(" ")
        # rpartition always returns 3 parts; sep == "" means no space found.
        if sep and tail.isdigit():
            location = head.strip() or None
            if location is None:
                return True, None, None
            try:
                angle = int(tail)
            except ValueError:
                return True, rest_stripped, None
            return True, location, angle

        return True, rest_stripped, None

    return False, None, None


def _fetch_json(url: str, timeout_seconds: int, headers: dict[str, str] | None = None) -> dict:
    req_headers = dict(headers) if headers else {}
    req_headers["Accept-Encoding"] = "gzip"

    request = Request(url, headers=req_headers)
    with urlopen(request, timeout=timeout_seconds) as response:
        data = response.read()
        if response.info().get("Content-Encoding") == "gzip":
            data = gzip.decompress(data)
        return json.loads(data.decode("utf-8"))


def _download_bytes(
    url: str, timeout_seconds: int, headers: dict[str, str] | None = None
) -> bytes:
    req_headers = dict(headers) if headers else {}
    req_headers["Accept-Encoding"] = "gzip"

    request = Request(url, headers=req_headers)
    with urlopen(request, timeout=timeout_seconds) as response:
        data = response.read()
        if response.info().get("Content-Encoding") == "gzip":
            data = gzip.decompress(data)
        return data


def _extract_weather_config(config: WeatherConfig | BotConfig) -> WeatherConfig:
    if isinstance(config, WeatherConfig):
        return config
    return config.weather


# ---------------------------------------------------------------------------
# Structured weather models
# ---------------------------------------------------------------------------


@dataclass
class WeatherInfo:
    location_name: str
    country: str | None = None
    description: str = "ei kuvausta"
    main_condition: str = ""
    condition_id: int = 800
    icon: str = ""
    temp_c: float = 0.0
    feels_like_c: float = 0.0
    temp_min_c: float | None = None
    temp_max_c: float | None = None
    humidity_pct: int | None = None
    pressure_hpa: int | None = None
    wind_speed_ms: float | None = None
    wind_deg: int | None = None
    wind_gust_ms: float | None = None
    clouds_pct: int | None = None
    visibility_m: int | None = None
    observation_ts: int | None = None
    timezone_offset_s: int = 0
    sunrise_ts: int | None = None
    sunset_ts: int | None = None


@dataclass
class CameraFrame:
    camera_id: str
    image_bytes: bytes
    angle_number: int  # 1-based preset order


@dataclass
class WeatherCamResult:
    image_bytes: bytes | None = None
    camera_id: str | None = None
    station_name: str | None = None
    error: str | None = None
    frames: list[CameraFrame] = field(default_factory=list)
    selected_angle: int | None = None
    total_angles: int | None = None

    def __post_init__(self) -> None:
        # Backward-compat convenience: mirror first/selected frame.
        if self.image_bytes is None and self.frames:
            self.image_bytes = self.frames[0].image_bytes
        if self.camera_id is None and self.frames:
            self.camera_id = self.frames[0].camera_id


def _as_float(value: object) -> float | None:
    try:
        if value is None:
            return None
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def _as_int(value: object) -> int | None:
    try:
        if value is None:
            return None
        return int(float(value))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def parse_openweather_payload(data: dict, fallback_query: str) -> WeatherInfo | None:
    """Parse OpenWeather current-weather JSON into a WeatherInfo.

    Returns None when mandatory temperature fields are missing.
    """
    if not isinstance(data, dict):
        return None
    weather_list = data.get("weather") or [{}]
    weather = weather_list[0] if isinstance(weather_list, list) else {}
    if not isinstance(weather, dict):
        weather = {}
    main = data.get("main", {})
    if not isinstance(main, dict):
        main = {}
    wind = data.get("wind", {})
    if not isinstance(wind, dict):
        wind = {}
    clouds = data.get("clouds", {})
    if not isinstance(clouds, dict):
        clouds = {}
    sys_info = data.get("sys", {})
    if not isinstance(sys_info, dict):
        sys_info = {}

    temp = _as_float(main.get("temp"))
    feels_like = _as_float(main.get("feels_like"))
    if temp is None or feels_like is None:
        return None

    try:
        condition_id = int(weather.get("id", 800))
    except (TypeError, ValueError):
        condition_id = 800

    location_name = str(data.get("name") or fallback_query)
    country_raw = sys_info.get("country")
    country = str(country_raw).strip() if country_raw else None

    try:
        tz_offset = int(data.get("timezone", 0))
    except (TypeError, ValueError):
        tz_offset = 0

    return WeatherInfo(
        location_name=location_name,
        country=country,
        description=str(weather.get("description") or "ei kuvausta"),
        main_condition=str(weather.get("main") or ""),
        condition_id=condition_id,
        icon=str(weather.get("icon") or ""),
        temp_c=temp,
        feels_like_c=feels_like,
        temp_min_c=_as_float(main.get("temp_min")),
        temp_max_c=_as_float(main.get("temp_max")),
        humidity_pct=_as_int(main.get("humidity")),
        pressure_hpa=_as_int(main.get("pressure")),
        wind_speed_ms=_as_float(wind.get("speed")),
        wind_deg=_as_int(wind.get("deg")),
        wind_gust_ms=_as_float(wind.get("gust")),
        clouds_pct=_as_int(clouds.get("all")),
        visibility_m=_as_int(data.get("visibility")),
        observation_ts=_as_int(data.get("dt")),
        timezone_offset_s=tz_offset,
        sunrise_ts=_as_int(sys_info.get("sunrise")),
        sunset_ts=_as_int(sys_info.get("sunset")),
    )


def get_openweather_details(
    location_query: str, config: WeatherConfig | BotConfig
) -> WeatherInfo | None:
    """Fetch full OpenWeather details. Returns None when unavailable."""
    cfg = _extract_weather_config(config)
    if not cfg.openweather_api_key:
        return None

    params = urlencode(
        {
            "q": location_query,
            "appid": cfg.openweather_api_key,
            "units": "metric",
            "lang": "fi",
        }
    )
    url = f"{cfg.openweather_current_url}?{params}"

    try:
        data = _fetch_json(url, cfg.timeout_seconds)
    except (HTTPError, URLError, TimeoutError, OSError, json.JSONDecodeError):
        LOGGER.warning("OpenWeather fetch failed for location %s", location_query)
        return None

    try:
        return parse_openweather_payload(data, location_query)
    except Exception:
        LOGGER.warning("OpenWeather payload parsing failed for %s", location_query)
        return None


def get_openweather_summary(
    location_query: str, config: WeatherConfig | BotConfig
) -> str | None:
    info = get_openweather_details(location_query, config)
    if info is None:
        return None
    return (
        f"{info.location_name}: {info.description}, "
        f"{float(info.temp_c):.1f}°C (tuntuu kuin {float(info.feels_like_c):.1f}°C)"
    )


def _find_station_feature(data: dict, location_query: str) -> dict | None:
    for feature in data.get("features", []):
        if not isinstance(feature, dict):
            continue
        props = feature.get("properties", {})
        if not isinstance(props, dict):
            continue
        name = str(props.get("name", ""))
        if location_query.casefold() in name.casefold():
            return feature
    return None


MAX_CAM_ANGLES_GRID = 4


def _extract_preset_ids(props: dict) -> list[str]:
    """Extract ordered camera preset ids, e.g. ['C01501', 'C01502', ...]."""
    try:
        presets = props.get("presets")
    except AttributeError:
        return []
    if not isinstance(presets, list):
        return []
    ids: list[str] = []
    for preset in presets:
        if not isinstance(preset, dict):
            continue
        raw_id = preset.get("id")
        if raw_id is None:
            continue
        cleaned = str(raw_id).strip()
        if cleaned:
            ids.append(cleaned)
    return ids


def _select_preset_index(preset_ids: list[str], angle: int) -> int | None:
    """Select preset index for a 1-based angle number.

    Primary rule follows Traficom convention where the last digit of the
    camera id is the angle (1, 2, 3, ...). Falls back to positional index
    for stations whose ids do not follow that convention.
    """
    if not preset_ids:
        return None
    angle_str = str(angle)
    for idx, pid in enumerate(preset_ids):
        if pid.endswith(angle_str):
            return idx
    if 1 <= angle <= len(preset_ids):
        return angle - 1
    return None


def _download_preset_image(cfg: WeatherConfig, camera_id: str) -> bytes | None:
    image_url = f"{cfg.weathercam_image_base_url.rstrip('/')}/{camera_id}.jpg"
    image_headers = {
        "Digitraffic-User": cfg.digitraffic_user,
        "If-None-Match": "",
    }
    try:
        img_data = _download_bytes(image_url, cfg.timeout_seconds, headers=image_headers)
    except TimeoutError:
        LOGGER.warning("Weather camera image download timed out for %s", camera_id)
        return None
    except (HTTPError, URLError, OSError):
        LOGGER.warning("Weather camera image download failed for %s", camera_id)
        return None
    if not img_data:
        return None
    return img_data


def get_weather_cam_details(
    location_query: str,
    config: WeatherConfig | BotConfig,
    angle: int | None = None,
    max_images: int = MAX_CAM_ANGLES_GRID,
) -> WeatherCamResult:
    """Fetch Digitraffic station + camera image(s) with rich metadata.

    Without ``angle`` downloads up to ``max_images`` presets for a 2x2 grid.
    With ``angle`` (1-based) downloads only that camera direction.
    """
    cfg = _extract_weather_config(config)
    if max_images < 1:
        max_images = 1
    max_images = min(max_images, MAX_CAM_ANGLES_GRID)
    station_headers = {
        "Digitraffic-User": cfg.digitraffic_user,
        "If-None-Match": "",
    }
    try:
        data = _fetch_json(
            cfg.weathercam_stations_url,
            cfg.timeout_seconds,
            headers=station_headers,
        )
    except TimeoutError:
        LOGGER.exception("Weather camera station fetch timed out")
        return WeatherCamResult(error="API-yhteys aikakatkesi")
    except json.JSONDecodeError:
        LOGGER.exception("Weather camera station response could not be parsed")
        return WeatherCamResult(error="API vastasi virheellisellä datalla")
    except (HTTPError, URLError, OSError):
        LOGGER.exception("Weather camera station fetch failed")
        return WeatherCamResult(error="API-yhteys epäonnistui")

    location_json = _find_station_feature(data, location_query)
    if not location_json:
        return WeatherCamResult(error="Sijaintia ei löytynyt")

    props = location_json.get("properties", {})
    if not isinstance(props, dict):
        props = {}
    station_name = str(props.get("name", "")).strip() or None
    preset_ids = _extract_preset_ids(props)
    if not preset_ids:
        return WeatherCamResult(
            station_name=station_name, error="Kamera ei ole saatavilla"
        )

    total = len(preset_ids)

    # Single-angle mode: "!sääkuva <kaupunki> <kulma>".
    if angle is not None:
        if angle < 1:
            return WeatherCamResult(
                station_name=station_name,
                error=f"Virheellinen kulma {angle} (saatavilla 1–{total})",
                selected_angle=angle,
                total_angles=total,
            )
        idx = _select_preset_index(preset_ids, angle)
        if idx is None:
            return WeatherCamResult(
                station_name=station_name,
                error=f"Kulmaa {angle} ei löytynyt (saatavilla 1–{total})",
                selected_angle=angle,
                total_angles=total,
            )
        camera_id = preset_ids[idx]
        img_data = _download_preset_image(cfg, camera_id)
        if img_data is None:
            return WeatherCamResult(
                camera_id=camera_id,
                station_name=station_name,
                error="Kuvan lataus epäonnistui",
                selected_angle=angle,
                total_angles=total,
            )
        frame = CameraFrame(
            camera_id=camera_id, image_bytes=img_data, angle_number=idx + 1
        )
        return WeatherCamResult(
            image_bytes=img_data,
            camera_id=camera_id,
            station_name=station_name,
            frames=[frame],
            selected_angle=angle,
            total_angles=total,
        )

    # Grid mode: up to max_images presets (2x2).
    wanted_ids = preset_ids[:max_images]
    frames: list[CameraFrame] = []
    for idx, camera_id in enumerate(wanted_ids):
        img_data = _download_preset_image(cfg, camera_id)
        if img_data is None:
            continue
        frames.append(
            CameraFrame(camera_id=camera_id, image_bytes=img_data, angle_number=idx + 1)
        )

    if not frames:
        first_id = wanted_ids[0] if wanted_ids else None
        return WeatherCamResult(
            camera_id=first_id,
            station_name=station_name,
            error="Kuvien lataus epäonnistui",
            total_angles=total,
        )

    return WeatherCamResult(
        image_bytes=frames[0].image_bytes,
        camera_id=frames[0].camera_id,
        station_name=station_name,
        frames=frames,
        total_angles=total,
    )


def get_weather_cam_data(
    location_query: str, config: WeatherConfig | BotConfig
) -> tuple[bytes | None, str]:
    """Backward-compatible wrapper returning (image_bytes, filename_or_error)."""
    result = get_weather_cam_details(location_query, config)
    if result.image_bytes is None:
        return None, result.error or "Kuvan lataus epäonnistui"
    return result.image_bytes, f"{result.camera_id}.jpg"


# ---------------------------------------------------------------------------
# Presentation helpers (pure, unit-testable)
# ---------------------------------------------------------------------------


def wind_direction_label(deg: int | None) -> str | None:
    """Map wind degrees to Finnish compass label with arrow, e.g. '↙ Lounas'."""
    if deg is None:
        return None
    try:
        d = int(deg) % 360
    except (TypeError, ValueError):
        return None
    idx = int((d + 22.5) // 45) % 8
    labels = [
        ("↑", "Pohjoinen"),
        ("↗", "Koillinen"),
        ("→", "Itä"),
        ("↘", "Kaakko"),
        ("↓", "Etelä"),
        ("↙", "Lounas"),
        ("←", "Länsi"),
        ("↖", "Luode"),
    ]
    arrow, label = labels[idx]
    return f"{arrow} {label}"


def wind_direction_name(deg: int | None) -> str | None:
    """Map wind degrees to Finnish compass name without arrow symbols."""
    if deg is None:
        return None
    try:
        d = int(deg) % 360
    except (TypeError, ValueError):
        return None
    idx = int((d + 22.5) // 45) % 8
    names = [
        "Pohjoinen",
        "Koillinen",
        "Itä",
        "Kaakko",
        "Etelä",
        "Lounas",
        "Länsi",
        "Luode",
    ]
    return names[idx]


def format_wind(speed_ms: float | None, deg: int | None) -> str | None:
    if speed_ms is None:
        return None
    base = f"{float(speed_ms):.1f} m/s"
    direction = wind_direction_label(deg)
    if direction:
        return f"{base} {direction}"
    if deg is not None:
        return f"{base} ({int(deg)}°)"
    return base


def format_visibility(visibility_m: int | None) -> str | None:
    if visibility_m is None:
        return None
    try:
        v = int(visibility_m)
    except (TypeError, ValueError):
        return None
    if v < 0:
        return None
    if v >= 1000:
        return f"{v / 1000:.1f} km"
    return f"{v} m"


def _local_time(ts: int | None, tz_offset_s: int, fmt: str) -> str | None:
    if ts is None:
        return None
    try:
        tz = timezone(timedelta(seconds=int(tz_offset_s)))
        dt = datetime.fromtimestamp(int(ts), tz=tz)
        return dt.strftime(fmt)
    except (TypeError, ValueError, OverflowError, OSError):
        return None


def format_observation_time(info: WeatherInfo) -> str | None:
    return _local_time(info.observation_ts, info.timezone_offset_s, "%d.%m. %H:%M")


def format_sun_time(ts: int | None, tz_offset_s: int) -> str | None:
    return _local_time(ts, tz_offset_s, "%H:%M")


def _capitalize_fi(text: str) -> str:
    if not text:
        return text
    return text[0].upper() + text[1:]


def get_cam_display_frames(cam: WeatherCamResult | None) -> list[CameraFrame]:
    """Frames to display (max 4), with backward compat for legacy single-image results."""
    if cam is None:
        return []
    if cam.frames:
        return list(cam.frames[:MAX_CAM_ANGLES_GRID])
    if cam.image_bytes:
        angle = cam.selected_angle or 1
        return [
            CameraFrame(
                camera_id=cam.camera_id or "kamera",
                image_bytes=cam.image_bytes,
                angle_number=angle,
            )
        ]
    return []


def format_weather_error_html(message: str, location_query: str | None = None) -> str:
    """Format a clean Telegram HTML error reply for `!sääkuva`."""
    header = "<b>Säähaku epäonnistui</b>"
    if location_query:
        header += f" · <code>{html.escape(location_query)}</code>"
    return (
        f"{header}\n"
        f"<blockquote>{html.escape(message)}</blockquote>\n"
        "<i>Kokeile toista läheistä paikkaa, esim. <code>!sääkuva Helsinki</code>.</i>"
    )


def format_weather_html(
    location_query: str,
    cam: WeatherCamResult | None = None,
    weather: WeatherInfo | None = None,
) -> str:
    """Format a crisp Telegram HTML weather report (safe as photo caption or text)."""
    lines: list[str] = []
    if weather is not None:
        title = weather.location_name
        if weather.country:
            title = f"{title}, {weather.country}"
        desc = _capitalize_fi(weather.description)
        lines.append(f"<b>{html.escape(title)}</b> — {html.escape(desc)}")

        temp_line = f"<b>{weather.temp_c:.1f} °C</b> <i>(tuntuu {weather.feels_like_c:.1f} °C"
        if weather.temp_min_c is not None and weather.temp_max_c is not None:
            temp_line += f" · min {weather.temp_min_c:.1f} / max {weather.temp_max_c:.1f} °C"
        temp_line += ")</i>"
        lines.append(temp_line)

        quote_rows: list[str] = []
        wind_str = format_wind(weather.wind_speed_ms, weather.wind_deg)
        if wind_str:
            wind_row = f"<b>Tuuli:</b> {html.escape(wind_str)}"
            if weather.wind_gust_ms is not None:
                wind_row += f" (puuskat {weather.wind_gust_ms:.1f} m/s)"
            quote_rows.append(wind_row)

        atmos: list[str] = []
        if weather.humidity_pct is not None:
            atmos.append(f"<b>Kosteus:</b> {weather.humidity_pct} %")
        if weather.pressure_hpa is not None:
            atmos.append(f"<b>Paine:</b> {weather.pressure_hpa} hPa")
        if weather.clouds_pct is not None:
            atmos.append(f"<b>Pilvisyys:</b> {weather.clouds_pct} %")
        if atmos:
            quote_rows.append(" · ".join(atmos))

        extra: list[str] = []
        vis = format_visibility(weather.visibility_m)
        if vis:
            extra.append(f"<b>Näkyvyys:</b> {html.escape(vis)}")
        sunrise = format_sun_time(weather.sunrise_ts, weather.timezone_offset_s)
        sunset = format_sun_time(weather.sunset_ts, weather.timezone_offset_s)
        if sunrise and sunset:
            extra.append(f"<b>Aurinko:</b> {sunrise}–{sunset}")
        elif sunrise:
            extra.append(f"<b>Auringonnousu:</b> {sunrise}")
        elif sunset:
            extra.append(f"<b>Auringonlasku:</b> {sunset}")
        if extra:
            quote_rows.append(" · ".join(extra))

        if quote_rows:
            lines.append("<blockquote>" + "\n".join(quote_rows) + "</blockquote>")
    else:
        lines.append(f"<b>{html.escape(location_query)}</b> — <i>säätiedot eivät saatavilla</i>")

    meta_parts: list[str] = []
    if cam is not None:
        frames = get_cam_display_frames(cam)
        cam_label = (cam.station_name or location_query).strip() or location_query
        if len(frames) == 1:
            frame = frames[0]
            if cam.total_angles and cam.total_angles > 1:
                meta_parts.append(
                    f"Kamera: {html.escape(cam_label)} ({html.escape(frame.camera_id)}, "
                    f"kulma {frame.angle_number}/{cam.total_angles})"
                )
            elif frame.camera_id:
                meta_parts.append(
                    f"Kamera: {html.escape(cam_label)} ({html.escape(frame.camera_id)})"
                )
            else:
                meta_parts.append(f"Kamera: {html.escape(cam_label)}")
        elif len(frames) > 1:
            ids = ", ".join(html.escape(f.camera_id) for f in frames)
            count = (
                f"{len(frames)}/{cam.total_angles}"
                if cam.total_angles and cam.total_angles > len(frames)
                else str(len(frames))
            )
            meta_parts.append(f"Kamerat ({count}): {html.escape(cam_label)} ({ids})")
        elif cam.station_name or cam.camera_id:
            if cam.camera_id:
                meta_parts.append(
                    f"Kamera: {html.escape(cam_label)} ({html.escape(cam.camera_id)})"
                )
            else:
                meta_parts.append(f"Kamera: {html.escape(cam_label)}")

    if weather is not None:
        obs = format_observation_time(weather)
        if obs:
            meta_parts.append(f"Havainto {html.escape(obs)}")

    if meta_parts:
        lines.append(f"<i>{' · '.join(meta_parts)}</i>")

    if cam is not None:
        frames = get_cam_display_frames(cam)
        if len(frames) > 1:
            total = cam.total_angles or len(frames)
            lines.append(
                f"<i>Yksittäinen kulma: <code>!sääkuva {html.escape(location_query)} &lt;1–{total}&gt;</code></i>"
            )

    return "\n".join(lines)


# Backward-compatible alias
build_weather_fallback_text = format_weather_html
