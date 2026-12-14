"""Protocol operations offered by dedicated, non-chat deployments."""

NATIVE_OPERATIONS: dict[str, frozenset[str]] = {
    "openai-audio": frozenset({"transcription", "speech", "audio_translation"}),
    "openai-realtime": frozenset({"realtime", "realtime_translation", "realtime_transcription", "openai_live"}),
    "gemini-live": frozenset({"gemini_live"}),
    "deepl": frozenset({"text_translation"}),
    "google-translate": frozenset({"text_translation"}),
    "wyoming": frozenset({"wyoming_asr", "wyoming_tts", "wyoming_wake"}),
}
