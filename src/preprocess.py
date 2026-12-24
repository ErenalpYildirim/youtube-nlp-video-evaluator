"""Text preprocessing, timestamp extraction, spam filtering, and toxicity detection."""

from __future__ import annotations

import html
import re
from typing import Any

import emoji

URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
TIMESTAMP_PATTERN = re.compile(r"\b(?:(\d{1,2}):)?([0-5]?\d):([0-5]\d)\b")
ELONGATION_PATTERN = re.compile(r"(.)\1{3,}")
WHITESPACE_PATTERN = re.compile(r"\s+")
NON_WORD_PATTERN = re.compile(r"[^\w\sçğıöşüÇĞİÖŞÜ]", re.UNICODE)

SPAM_PATTERNS = [
    re.compile(r"\b(abone\s+ol|karşılıklı\s+abone|kanalıma\s+beklerim|kanalima\s+goz\s+at)\b", re.IGNORECASE),
    re.compile(r"\b(sub\s*4\s*sub|check\s+out\s+my\s+channel|subscribe\s+to\s+my\s+channel)\b", re.IGNORECASE),
    re.compile(r"\b(telegram|whatsapp|wa\.me|t\.me|crypto\s+profit|forex\s+signal|bahis|kumar|bonus\s+kazan)\b", re.IGNORECASE),
    re.compile(r"\b(ücretsiz\s+para|kolay\s+kazanç|günde\s+\d+\s*(tl|dolar|usd)|çekiliş\s+kazandın)\b", re.IGNORECASE),
]

# Curated Turkish + English profanity/toxicity stems for community health tracking
TOXIC_WORDS = {
    "aptal", "salak", "gerizekalı", "gerizekali", "mal", "embesil", "ahmak",
    "şerefsiz", "serefsiz", "rezil", "iğrenç", "igrenc", "çöp", "saçmalık",
    "lanet", "defol", "gebersin", "küfür", "amk", "aq", "oç", "sg", "siktir",
    "sikik", "orospu", "piç", "pic", "yavşak", "yavsak", "göt", "ibne", "puşt",
    "idiot", "stupid", "moron", "trash", "garbage", "fuck", "fucking", "shit",
    "bitch", "asshole", "bastard", "dumbass", "pathetic", "loser", "scam",
}

TOXIC_REGEX = re.compile(
    r"\b(" + "|".join(re.escape(w) for w in sorted(TOXIC_WORDS, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)


def turkish_lower(text: str) -> str:
    """Lowercase text with proper Turkish I/İ handling."""
    return text.replace("İ", "i").replace("I", "ı").lower()


def extract_timestamps(text: str) -> list[tuple[str, int]]:
    """Extract (formatted_time, total_seconds) pairs from a YouTube comment."""
    results: list[tuple[str, int]] = []
    seen_seconds: set[int] = set()

    for match in TIMESTAMP_PATTERN.finditer(text):
        hours_str, mins_str, secs_str = match.groups()
        hours = int(hours_str) if hours_str else 0
        mins = int(mins_str)
        secs = int(secs_str)

        if hours > 12 or mins >= 60 or secs >= 60:
            continue

        total_seconds = hours * 3600 + mins * 60 + secs
        if total_seconds == 0 or total_seconds in seen_seconds:
            continue

        seen_seconds.add(total_seconds)
        formatted = (
            f"{hours}:{mins:02d}:{secs:02d}" if hours > 0 else f"{mins:02d}:{secs:02d}"
        )
        results.append((formatted, total_seconds))

    return results


def clean_text_for_transformer(text: str) -> str:
    """Light cleaning that preserves emojis, casing, and sentiment cues."""
    cleaned = html.unescape(text or "")
    cleaned = HTML_TAG_PATTERN.sub(" ", cleaned)
    cleaned = URL_PATTERN.sub(" ", cleaned)
    cleaned = ELONGATION_PATTERN.sub(r"\1\1", cleaned)
    cleaned = WHITESPACE_PATTERN.sub(" ", cleaned).strip()
    return cleaned[:512]


def clean_text_for_tfidf(text: str) -> str:
    """Aggressive cleaning for TF-IDF keyword/topic extraction and word cloud."""
    cleaned = html.unescape(text or "")
    cleaned = HTML_TAG_PATTERN.sub(" ", cleaned)
    cleaned = URL_PATTERN.sub(" ", cleaned)
    cleaned = TIMESTAMP_PATTERN.sub(" ", cleaned)
    cleaned = emoji.replace_emoji(cleaned, replace=" ")
    cleaned = turkish_lower(cleaned)
    cleaned = NON_WORD_PATTERN.sub(" ", cleaned)
    cleaned = re.sub(r"\b\d+\b", " ", cleaned)
    cleaned = ELONGATION_PATTERN.sub(r"\1\1", cleaned)
    cleaned = WHITESPACE_PATTERN.sub(" ", cleaned).strip()
    return cleaned


def is_spam_comment(raw_text: str, clean_text: str, seen_fingerprints: set[str]) -> bool:
    """Rule-based spam, promotion, and copy-paste bot detector."""
    if not clean_text:
        return True

    # URL-heavy comments are usually spam
    url_count = len(URL_PATTERN.findall(raw_text or ""))
    if url_count >= 2:
        return True

    # Must contain at least 2 alphabetic characters or at least 1 emoji
    alpha_chars = re.findall(r"[A-Za-zçğıöşüÇĞİÖŞÜ]", clean_text)
    emoji_count = emoji.emoji_count(clean_text)
    if len(alpha_chars) < 2 and emoji_count == 0:
        return True

    for pattern in SPAM_PATTERNS:
        if pattern.search(raw_text or ""):
            return True

    # Duplicate copy-paste detection (for longer comments)
    fingerprint = turkish_lower(NON_WORD_PATTERN.sub("", clean_text))
    if len(fingerprint) >= 25:
        if fingerprint in seen_fingerprints:
            return True
        seen_fingerprints.add(fingerprint)

    return False


def is_toxic_comment(text: str) -> bool:
    """Detect toxic/profane language using word-boundary lexicon matching."""
    if not text:
        return False
    return bool(TOXIC_REGEX.search(turkish_lower(text)))


def preprocess_comments(raw_comments: list[dict[str, Any]]) -> dict[str, Any]:
    """Run full preprocessing pipeline on raw YouTube comments."""
    valid_comments: list[dict[str, Any]] = []
    seen_fingerprints: set[str] = set()
    spam_count = 0
    toxic_count = 0

    for item in raw_comments:
        raw_text = str(item.get("text", "") or "").strip()
        clean_text = clean_text_for_transformer(raw_text)

        if is_spam_comment(raw_text, clean_text, seen_fingerprints):
            spam_count += 1
            continue

        toxic = is_toxic_comment(clean_text)
        if toxic:
            toxic_count += 1

        valid_comments.append(
            {
                "text": raw_text,
                "clean_text": clean_text,
                "tfidf_text": clean_text_for_tfidf(raw_text),
                "likes": int(item.get("likes", 0) or 0),
                "author": item.get("author", ""),
                "date": item.get("date"),
                "timestamps": extract_timestamps(raw_text),
                "is_toxic": toxic,
            }
        )

    return {
        "total_fetched": len(raw_comments),
        "valid_comments": valid_comments,
        "spam_filtered": spam_count,
        "toxic_count": toxic_count,
    }
