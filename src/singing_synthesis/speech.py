"""Fetch spoken audio and word timings from the online TTS service."""

import asyncio

import aiohttp
import edge_tts
from edge_tts.exceptions import EdgeTTSException

TICKS_PER_SECOND = 10_000_000


def speak(text: str, voice: str) -> tuple[bytes, list[dict]]:
    """Return MP3 bytes and one timing entry per word.

    Timestamps are seconds. The list is a word segmentation, not phonemes.
    """
    if not text.strip():
        raise ValueError("Text must not be empty.")
    try:
        audio, words = asyncio.run(_collect(text, voice))
    except EdgeTTSException as error:
        raise RuntimeError(
            f"The online TTS service failed for voice {voice!r}: {error}"
        ) from error
    except aiohttp.ClientError as error:
        raise RuntimeError(
            "Could not reach the online TTS service. Check the internet connection."
        ) from error
    if not audio:
        raise RuntimeError("The online TTS service returned no audio.")
    if not words:
        raise RuntimeError("The online TTS service returned no word boundaries.")
    return audio, words


async def _collect(text: str, voice: str) -> tuple[bytes, list[dict]]:
    communicate = edge_tts.Communicate(text, voice, boundary="WordBoundary")
    audio = bytearray()
    words = []
    async for message in communicate.stream():
        if message["type"] == "audio":
            audio.extend(message["data"])
        elif message["type"] == "WordBoundary":
            start = float(message["offset"]) / TICKS_PER_SECOND
            end = float(message["offset"] + message["duration"]) / TICKS_PER_SECOND
            words.append(
                {
                    "text": message["text"],
                    "start": round(start, 4),
                    "end": round(end, 4),
                }
            )
    return bytes(audio), words
