import os
import unittest
from unittest.mock import patch

from bot.config import BotConfig


class ConfigTests(unittest.TestCase):
    def test_loads_settings_from_environment(self) -> None:
        with patch.dict(
            os.environ,
            {
                "TELEGRAM_BOT_TOKEN": "token",
                "OPENWEATHER_API_KEY": "ow-key",
                "WEATHER_API_TIMEOUT_SECONDS": "25",
                "MAX_REPLY_LENGTH": "777",
                "STEAM_CS2_RSS_URL": "https://steam.example/rss",
                "STEAM_RSS_POLL_INTERVAL_SECONDS": "123",
                "STEAM_RSS_REQUEST_TIMEOUT_SECONDS": "9",
                "NAAMA_MODEL_NAME": "custom-naama-seg.pt",
                "NAAMA_CONFIDENCE_THRESHOLD": "0.25",
                "NAAMA_MASK_THRESHOLD": "0.45",
                "NAAMA_MAX_IMAGE_BYTES": "7654321",
                "NAAMA_FACE_MODEL_NAME": "buffalo_l",
                "NAAMA_FACE_MODEL_ROOT": "/opt/faces",
                "NAAMA_FACE_DET_SIZE": "320",
                "NAAMA_FACE_DET_THRESHOLD": "0.4",
                "OLLAMA_BASE_URL": "http://ollama.example:11434",
                "OLLAMA_MODEL": "qwen2.5",
                "OLLAMA_DEFAULT_NUM_PREDICT": "150",
                "OLLAMA_MAX_NUM_PREDICT": "1500",
                "OLLAMA_NUM_CTX": "4096",
                "OLLAMA_TIMEOUT_SECONDS": "60",
                "TTS_BASE_URL": "http://tts.example:8080",
                "TTS_TIMEOUT_SECONDS": "45",
                "TTS_FORMAT": "ogg",
                "TTS_ERROR_MESSAGE": "Kustomoitu virhe",
                "TTS_LANGUAGE": "en",
                "TTS_SPEED": "1.2",
                "TTS_NUM_STEP": "24",
                "TTS_GUIDANCE_SCALE": "2.5",
                "TELKKARI_EPG_URL": "https://example.com/epg.xml",
                "TELKKARI_DEFAULT_CHANNELS": "1,2,3",
                "TELKKARI_CACHE_TIMEOUT_SECONDS": "600",
                "TELKKARI_TIMEOUT_SECONDS": "15",
                "STT_BASE_URL": "http://stt.example:8001",
                "STT_TIMEOUT_SECONDS": "90",
                "STT_BEAM_SIZE": "8",
                "STT_VAD_FILTER": "true",
                "STT_WORD_TIMESTAMPS": "true",
                "STT_INITIAL_PROMPT": "Syötä tekstiä",
                "TIIVISTA_YOLO_MODEL": "yolo26s.pt",
                "TIIVISTA_YOLO_CONFIDENCE_THRESHOLD": "0.3",
                "TIIVISTA_MAX_IMAGE_BYTES": "5000000",
                "TIIVISTA_OCR_ENABLED": "true",
                "TIIVISTA_OCR_LANGUAGE": "swe+eng",
                "TIIVISTA_OCR_TESSERACT_CMD": "/usr/local/bin/tesseract",
                "TIIVISTA_OCR_TESSDATA_DIR": "/opt/tessdata",
                "TIIVISTA_OCR_TIMEOUT_SECONDS": "45",
                "CRAFTY_BASE_URL": "https://crafty.example:8443",
                "CRAFTY_API_TOKEN": "secret-crafty-token",
                "CRAFTY_TIMEOUT_SECONDS": "15",
                "CRAFTY_VERIFY_SSL": "true",
                "CRAFTY_DEFAULT_SERVER_ID": "server-uuid-1",
            },
            clear=False,
        ):
            config = BotConfig.from_environment()

        # Domain config checks
        self.assertEqual(config.weather.openweather_api_key, "ow-key")
        self.assertEqual(config.weather.timeout_seconds, 25)
        self.assertEqual(config.cs2_rss.url, "https://steam.example/rss")
        self.assertEqual(config.cs2_rss.poll_interval_seconds, 123)
        self.assertEqual(config.cs2_rss.request_timeout_seconds, 9)
        self.assertEqual(config.naama.model_name, "custom-naama-seg.pt")
        self.assertEqual(config.naama.confidence_threshold, 0.25)
        self.assertEqual(config.naama.mask_threshold, 0.45)
        self.assertEqual(config.naama.max_image_bytes, 7654321)
        self.assertEqual(config.naama.face_model_name, "buffalo_l")
        self.assertEqual(config.naama.face_model_root, "/opt/faces")
        self.assertEqual(config.naama.face_det_size, 320)
        self.assertEqual(config.naama.face_det_threshold, 0.4)
        self.assertEqual(config.ollama.base_url, "http://ollama.example:11434")
        self.assertEqual(config.ollama.model, "qwen2.5")
        self.assertEqual(config.ollama.default_num_predict, 150)
        self.assertEqual(config.ollama.max_num_predict, 1500)
        self.assertEqual(config.ollama.num_ctx, 4096)
        self.assertEqual(config.ollama.timeout_seconds, 60)
        self.assertEqual(config.tts.base_url, "http://tts.example:8080")
        self.assertEqual(config.tts.timeout_seconds, 45)
        self.assertEqual(config.tts.format, "ogg")
        self.assertEqual(config.tts.error_message, "Kustomoitu virhe")
        self.assertEqual(config.tts.language, "en")
        self.assertEqual(config.tts.speed, 1.2)
        self.assertEqual(config.tts.num_step, 24)
        self.assertEqual(config.tts.guidance_scale, 2.5)
        self.assertEqual(config.telkkari.epg_url, "https://example.com/epg.xml")
        self.assertEqual(config.telkkari.default_channels, (1, 2, 3))
        self.assertEqual(config.telkkari.cache_timeout_seconds, 600)
        self.assertEqual(config.telkkari.timeout_seconds, 15)
        self.assertEqual(config.stt.base_url, "http://stt.example:8001")
        self.assertEqual(config.stt.timeout_seconds, 90)
        self.assertEqual(config.stt.beam_size, 8)
        self.assertTrue(config.stt.vad_filter)
        self.assertTrue(config.stt.word_timestamps)
        self.assertEqual(config.stt.initial_prompt, "Syötä tekstiä")
        self.assertEqual(config.tiivista.yolo_model, "yolo26s.pt")
        self.assertEqual(config.tiivista.yolo_confidence_threshold, 0.3)
        self.assertEqual(config.tiivista.max_image_bytes, 5000000)
        self.assertTrue(config.tiivista.ocr_enabled)
        self.assertEqual(config.tiivista.ocr_language, "swe+eng")
        self.assertEqual(config.tiivista.ocr_tesseract_cmd, "/usr/local/bin/tesseract")
        self.assertEqual(config.tiivista.ocr_tessdata_dir, "/opt/tessdata")
        self.assertEqual(config.tiivista.ocr_timeout_seconds, 45)
        self.assertEqual(config.crafty.base_url, "https://crafty.example:8443")
        self.assertEqual(config.crafty.api_token, "secret-crafty-token")
        self.assertEqual(config.crafty.timeout_seconds, 15)
        self.assertTrue(config.crafty.verify_ssl)
        self.assertEqual(config.crafty.default_server_id, "server-uuid-1")
        self.assertTrue(config.crafty.is_configured)


        # Backward compatibility property checks
        self.assertEqual(config.openweather_api_key, "ow-key")
        self.assertEqual(config.weather_api_timeout_seconds, 25)
        self.assertEqual(config.max_reply_length, 777)
        self.assertEqual(config.steam_cs2_rss_url, "https://steam.example/rss")
        self.assertEqual(config.steam_rss_poll_interval_seconds, 123)
        self.assertEqual(config.steam_rss_request_timeout_seconds, 9)
        self.assertEqual(config.naama_model_name, "custom-naama-seg.pt")
        self.assertEqual(config.naama_confidence_threshold, 0.25)
        self.assertEqual(config.naama_mask_threshold, 0.45)
        self.assertEqual(config.naama_max_image_bytes, 7654321)
        self.assertEqual(config.ollama_base_url, "http://ollama.example:11434")
        self.assertEqual(config.ollama_model, "qwen2.5")
        self.assertEqual(config.ollama_default_num_predict, 150)
        self.assertEqual(config.ollama_max_num_predict, 1500)
        self.assertEqual(config.ollama_num_ctx, 4096)
        self.assertEqual(config.ollama_timeout_seconds, 60)
        self.assertEqual(config.tts_base_url, "http://tts.example:8080")
        self.assertEqual(config.tts_timeout_seconds, 45)
        self.assertEqual(config.tts_format, "ogg")
        self.assertEqual(config.tts_error_message, "Kustomoitu virhe")
        self.assertEqual(config.tts_language, "en")
        self.assertEqual(config.tts_speed, 1.2)
        self.assertEqual(config.tts_num_step, 24)
        self.assertEqual(config.tts_guidance_scale, 2.5)
        self.assertEqual(config.stt_base_url, "http://stt.example:8001")
        self.assertEqual(config.stt_timeout_seconds, 90)
        self.assertEqual(config.stt_beam_size, 8)
        self.assertTrue(config.stt_vad_filter)
        self.assertTrue(config.stt_word_timestamps)
        self.assertEqual(config.stt_initial_prompt, "Syötä tekstiä")

    def test_invalid_stt_config_raises_error(self) -> None:
        with patch.dict(
            os.environ,
            {"TELEGRAM_BOT_TOKEN": "token", "STT_BEAM_SIZE": "0"},
            clear=False,
        ):
            with self.assertRaises(ValueError):
                BotConfig.from_environment()

        with patch.dict(
            os.environ,
            {"TELEGRAM_BOT_TOKEN": "token", "STT_TIMEOUT_SECONDS": "0"},
            clear=False,
        ):
            with self.assertRaises(ValueError):
                BotConfig.from_environment()

    def test_ollama_default_config(self) -> None:
        env = {"TELEGRAM_BOT_TOKEN": "token"}
        with patch("bot.config._load_env_file"):
            with patch.dict(os.environ, env, clear=True):
                config = BotConfig.from_environment()

        self.assertEqual(config.ollama.model, "gemma3")
        self.assertEqual(config.ollama.num_ctx, 2048)
        self.assertIn("suomeksi", config.ollama.system_prompt)

    def test_reminder_default_config(self) -> None:
        env = {"TELEGRAM_BOT_TOKEN": "token"}
        with patch("bot.config._load_env_file"):
            with patch.dict(os.environ, env, clear=True):
                config = BotConfig.from_environment()

        self.assertEqual(config.reminder.check_interval_seconds, 5)
        self.assertEqual(config.reminder.max_per_chat, 50)


    def test_invalid_tiivista_ocr_timeout_raises_error(self) -> None:
        with patch.dict(
            os.environ,
            {"TELEGRAM_BOT_TOKEN": "token", "TIIVISTA_OCR_TIMEOUT_SECONDS": "0"},
            clear=False,
        ):
            with self.assertRaises(ValueError):
                BotConfig.from_environment()

    def test_crafty_default_config(self) -> None:
        env = {"TELEGRAM_BOT_TOKEN": "token"}
        with patch("bot.config._load_env_file"):
            with patch.dict(os.environ, env, clear=True):
                config = BotConfig.from_environment()

        self.assertEqual(config.crafty.base_url, "https://localhost:8443")
        self.assertEqual(config.crafty.api_token, "")
        self.assertEqual(config.crafty.timeout_seconds, 10)
        self.assertFalse(config.crafty.verify_ssl)
        self.assertEqual(config.crafty.default_server_id, "")
        self.assertFalse(config.crafty.is_configured)

    def test_invalid_crafty_timeout_raises_error(self) -> None:
        with patch.dict(
            os.environ,
            {"TELEGRAM_BOT_TOKEN": "token", "CRAFTY_TIMEOUT_SECONDS": "0"},
            clear=False,
        ):
            with self.assertRaises(ValueError):
                BotConfig.from_environment()


    def test_rendering_default_config(self) -> None:
        env = {"TELEGRAM_BOT_TOKEN": "token"}
        with patch("bot.config._load_env_file"):
            with patch.dict(os.environ, env, clear=True):
                config = BotConfig.from_environment()

        self.assertEqual(config.rendering.theme, "xp")
        self.assertEqual(config.rendering.card_width, 960)
        self.assertEqual(config.rendering.font_family, "auto")
        self.assertTrue(config.rendering.animated)
        self.assertEqual(config.rendering.video_format, "mp4")
        self.assertEqual(config.rendering.ffmpeg_path, "ffmpeg")
        self.assertTrue(config.rendering.waifu_enabled)
        self.assertTrue(config.rendering.sound_enabled)

    def test_rendering_custom_config(self) -> None:
        env = {
            "TELEGRAM_BOT_TOKEN": "token",
            "RENDER_THEME": "light",
            "RENDER_CARD_WIDTH": "1024",
            "RENDER_FONT_FAMILY": "hack",
            "RENDER_ANIMATED": "false",
            "RENDER_VIDEO_FORMAT": "gif",
            "RENDER_FFMPEG_PATH": "/usr/local/bin/ffmpeg",
            "RENDER_WAIFU": "false",
            "RENDER_SOUND": "false",
        }
        with patch("bot.config._load_env_file"):
            with patch.dict(os.environ, env, clear=True):
                config = BotConfig.from_environment()

        self.assertEqual(config.rendering.theme, "light")
        self.assertEqual(config.rendering.card_width, 1024)
        self.assertEqual(config.rendering.font_family, "hack")
        self.assertFalse(config.rendering.animated)
        self.assertEqual(config.rendering.video_format, "gif")
        self.assertEqual(config.rendering.ffmpeg_path, "/usr/local/bin/ffmpeg")
        self.assertFalse(config.rendering.waifu_enabled)
        self.assertFalse(config.rendering.sound_enabled)

    def test_invalid_rendering_width_raises_error(self) -> None:
        for invalid_val in ["100", "5000", "not_an_int"]:
            with patch.dict(
                os.environ,
                {"TELEGRAM_BOT_TOKEN": "token", "RENDER_CARD_WIDTH": invalid_val},
                clear=False,
            ):
                with self.assertRaises(ValueError):
                    BotConfig.from_environment()

    def test_maraton_default_config(self) -> None:
        env = {"TELEGRAM_BOT_TOKEN": "token"}
        with patch("bot.config._load_env_file"):
            with patch.dict(os.environ, env, clear=True):
                config = BotConfig.from_environment()

        self.assertTrue(config.maraton.enabled)
        self.assertEqual(config.maraton.event_date, "2027-09-05")
        self.assertEqual(config.maraton.send_time, "09:00")
        self.assertEqual(config.maraton.timezone, "Europe/Helsinki")
        self.assertEqual(config.maraton.check_interval_seconds, 60)
        self.assertEqual(config.maraton.chat_ids, ())
        self.assertTrue(config.maraton.use_card)

    def test_maraton_custom_config(self) -> None:
        env = {
            "TELEGRAM_BOT_TOKEN": "token",
            "MARATON_ENABLED": "false",
            "MARATON_EVENT_DATE": "2027-09-12",
            "MARATON_SEND_TIME": "07:30",
            "MARATON_TIMEZONE": "UTC",
            "MARATON_CHECK_INTERVAL_SECONDS": "120",
            "MARATON_CHAT_IDS": "-100123456, 42",
            "MARATON_USE_CARD": "false",
        }
        with patch("bot.config._load_env_file"):
            with patch.dict(os.environ, env, clear=True):
                config = BotConfig.from_environment()

        self.assertEqual(config.telegram_bot_token, "token")
        self.assertFalse(config.maraton.enabled)
        self.assertEqual(config.maraton.event_date, "2027-09-12")
        self.assertEqual(config.maraton.send_time, "07:30")
        self.assertEqual(config.maraton.timezone, "UTC")
        self.assertEqual(config.maraton.check_interval_seconds, 120)
        self.assertEqual(config.maraton.chat_ids, (-100123456, 42))
        self.assertFalse(config.maraton.use_card)

    def test_invalid_maraton_config_raises_error(self) -> None:
        invalid_cases = [
            {"MARATON_EVENT_DATE": "05.09.2027"},
            {"MARATON_SEND_TIME": "25:00"},
            {"MARATON_SEND_TIME": "9:00"},
            {"MARATON_TIMEZONE": "Invalid/Zone_Name"},
            {"MARATON_CHECK_INTERVAL_SECONDS": "0"},
            {"MARATON_CHAT_IDS": "123,not_an_int"},
        ]
        for extra_env in invalid_cases:
            env = {"TELEGRAM_BOT_TOKEN": "token", **extra_env}
            with patch("bot.config._load_env_file"):
                with patch.dict(os.environ, env, clear=True):
                    with self.assertRaises(ValueError, msg=f"Expected ValueError for {extra_env}"):
                        BotConfig.from_environment()

    def test_niilo_default_config(self) -> None:
        env = {"TELEGRAM_BOT_TOKEN": "token"}
        with patch("bot.config._load_env_file"):
            with patch.dict(os.environ, env, clear=True):
                config = BotConfig.from_environment()

        self.assertTrue(config.niilo.enabled)
        self.assertEqual(config.niilo.person_name, "Niilo")
        self.assertTrue(config.niilo.reference_dir.endswith("niilo"))
        self.assertEqual(config.niilo.model_name, "buffalo_s")
        self.assertEqual(config.niilo.det_size, 640)
        self.assertAlmostEqual(config.niilo.det_threshold, 0.5)
        self.assertAlmostEqual(config.niilo.similarity_threshold, 0.45)
        self.assertEqual(config.niilo.max_image_bytes, 10_000_000)
        self.assertEqual(config.niilo.max_video_bytes, 20_000_000)
        self.assertAlmostEqual(config.niilo.video_sample_interval_seconds, 1.0)
        self.assertEqual(config.niilo.max_video_frames, 30)

    def test_niilo_custom_config(self) -> None:
        env = {
            "TELEGRAM_BOT_TOKEN": "token",
            "NIILO_ENABLED": "false",
            "NIILO_PERSON_NAME": "Pekka",
            "NIILO_REFERENCE_DIR": "/tmp/custom_niilo",
            "NIILO_MODEL_NAME": "buffalo_l",
            "NIILO_MODEL_ROOT": "/tmp/insightface",
            "NIILO_DET_SIZE": "320",
            "NIILO_DET_THRESHOLD": "0.6",
            "NIILO_SIMILARITY_THRESHOLD": "0.52",
            "NIILO_MAX_IMAGE_BYTES": "5000000",
            "NIILO_MAX_VIDEO_BYTES": "15000000",
            "NIILO_VIDEO_SAMPLE_INTERVAL_SECONDS": "0.5",
            "NIILO_MAX_VIDEO_FRAMES": "15",
        }
        with patch("bot.config._load_env_file"):
            with patch.dict(os.environ, env, clear=True):
                config = BotConfig.from_environment()

        self.assertFalse(config.niilo.enabled)
        self.assertEqual(config.niilo.person_name, "Pekka")
        self.assertEqual(config.niilo.reference_dir, "/tmp/custom_niilo")
        self.assertEqual(config.niilo.model_name, "buffalo_l")
        self.assertEqual(config.niilo.model_root, "/tmp/insightface")
        self.assertEqual(config.niilo.det_size, 320)
        self.assertAlmostEqual(config.niilo.det_threshold, 0.6)
        self.assertAlmostEqual(config.niilo.similarity_threshold, 0.52)
        self.assertEqual(config.niilo.max_image_bytes, 5_000_000)
        self.assertEqual(config.niilo.max_video_bytes, 15_000_000)
        self.assertAlmostEqual(config.niilo.video_sample_interval_seconds, 0.5)
        self.assertEqual(config.niilo.max_video_frames, 15)

    def test_invalid_niilo_config_raises_error(self) -> None:
        invalid_cases = [
            {"NIILO_PERSON_NAME": "   "},
            {"NIILO_REFERENCE_DIR": ""},
            {"NIILO_MODEL_NAME": ""},
            {"NIILO_DET_SIZE": "64"},
            {"NIILO_DET_THRESHOLD": "1.5"},
            {"NIILO_SIMILARITY_THRESHOLD": "-0.1"},
            {"NIILO_MAX_IMAGE_BYTES": "0"},
            {"NIILO_MAX_VIDEO_BYTES": "0"},
            {"NIILO_VIDEO_SAMPLE_INTERVAL_SECONDS": "0"},
            {"NIILO_MAX_VIDEO_FRAMES": "0"},
        ]
        for extra_env in invalid_cases:
            env = {"TELEGRAM_BOT_TOKEN": "token", **extra_env}
            with patch("bot.config._load_env_file"):
                with patch.dict(os.environ, env, clear=True):
                    with self.assertRaises(ValueError, msg=f"Expected ValueError for {extra_env}"):
                        BotConfig.from_environment()


    def test_puhekuva_custom_config(self) -> None:
        env = {
            "TELEGRAM_BOT_TOKEN": "token",
            "PUHEKUVA_FPS": "30",
            "PUHEKUVA_MAX_OUTPUT_DIMENSION": "540",
            "PUHEKUVA_MAX_DURATION_SECONDS": "20",
            "PUHEKUVA_MOUTH_SCALE": "1.4",
            "PUHEKUVA_BODY_SCALE": "0",
            "PUHEKUVA_LIMB_SCALE": "2.2",
            "PUHEKUVA_POSE_MODEL_NAME": "",
            "PUHEKUVA_FACE_MODEL_ROOT": "/opt/faces",
        }
        with patch("bot.config._load_env_file"):
            with patch.dict(os.environ, env, clear=True):
                config = BotConfig.from_environment()
        self.assertEqual(config.puhekuva.fps, 30)
        self.assertEqual(config.puhekuva.max_output_dimension, 540)
        self.assertEqual(config.puhekuva.max_duration_seconds, 20.0)
        self.assertEqual(config.puhekuva.mouth_scale, 1.4)
        self.assertEqual(config.puhekuva.face_model_root, "/opt/faces")
        self.assertEqual(config.puhekuva.face_model_name, "buffalo_s")
        self.assertEqual(config.puhekuva.body_scale, 0.0)
        self.assertEqual(config.puhekuva.limb_scale, 2.2)
        self.assertEqual(config.puhekuva.pose_model_name, "")
        self.assertEqual(config.puhekuva.pose_confidence_threshold, 0.25)

    def test_invalid_puhekuva_config_raises_error(self) -> None:
        invalid_cases = [
            {"PUHEKUVA_FPS": "0"},
            {"PUHEKUVA_MAX_OUTPUT_DIMENSION": "10"},
            {"PUHEKUVA_MAX_DURATION_SECONDS": "0"},
            {"PUHEKUVA_MOUTH_SCALE": "-1"},
            {"PUHEKUVA_BODY_SCALE": "4"},
            {"PUHEKUVA_LIMB_SCALE": "-0.1"},
            {"PUHEKUVA_LIMB_SCALE": "3.5"},
            {"PUHEKUVA_POSE_CONFIDENCE_THRESHOLD": "2"},
            {"PUHEKUVA_FACE_MODEL_NAME": " "},
            {"PUHEKUVA_FACE_DET_SIZE": "64"},
            {"PUHEKUVA_VIDEO_CRF": "60"},
            {"PUHEKUVA_MAX_IMAGE_BYTES": "0"},
        ]
        for extra_env in invalid_cases:
            env = {"TELEGRAM_BOT_TOKEN": "token", **extra_env}
            with patch("bot.config._load_env_file"):
                with patch.dict(os.environ, env, clear=True):
                    with self.assertRaises(ValueError, msg=f"Expected ValueError for {extra_env}"):
                        BotConfig.from_environment()

if __name__ == "__main__":
    unittest.main()


