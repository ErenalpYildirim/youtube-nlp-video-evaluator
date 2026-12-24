"""YouTube video metadata and comment fetcher with local JSON caching."""

from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import requests
from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_ROOT / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

VIDEO_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{11}$")


def extract_video_id(url_or_id: str) -> str:
    """Extract an 11-character YouTube video ID from a URL or raw ID."""
    if not url_or_id or not isinstance(url_or_id, str):
        raise ValueError("Please provide a valid YouTube video URL or 11-character ID.")

    candidate = url_or_id.strip()
    if VIDEO_ID_PATTERN.match(candidate):
        return candidate

    parsed = urlparse(candidate)
    host = (parsed.netloc or "").lower().replace("www.", "")
    path_parts = [p for p in parsed.path.split("/") if p]

    video_id = None
    if host in {"youtube.com", "m.youtube.com", "music.youtube.com"}:
        if parsed.path == "/watch":
            video_id = parse_qs(parsed.query).get("v", [None])[0]
        elif len(path_parts) >= 2 and path_parts[0] in {"shorts", "embed", "live", "v"}:
            video_id = path_parts[1]
    elif host == "youtu.be" and path_parts:
        video_id = path_parts[0]

    if video_id and VIDEO_ID_PATTERN.match(video_id):
        return video_id

    raise ValueError(
        "Invalid YouTube URL format. Example: https://www.youtube.com/watch?v=VIDEO_ID"
    )


def _parse_like_count(raw_votes: Any) -> int:
    """Parse vote counts like '1.2K', '3,4 B', '150', or integers into int."""
    if raw_votes is None:
        return 0
    if isinstance(raw_votes, (int, float)):
        return max(0, int(raw_votes))

    text = str(raw_votes).strip().upper().replace("\xa0", " ")
    if not text:
        return 0

    multiplier = 1
    if text.endswith("K") or text.endswith("B"):  # English K or Turkish Bin
        multiplier = 1_000
        text = text[:-1].strip()
    elif text.endswith("M"):
        multiplier = 1_000_000
        text = text[:-1].strip()

    # Handle decimal comma like "1,2" when multiplier > 1, else thousand separators
    if multiplier > 1:
        text = text.replace(",", ".")
    else:
        text = text.replace(",", "").replace(".", "")

    try:
        return max(0, int(float(text) * multiplier))
    except ValueError:
        digits = re.findall(r"\d+", text)
        return int(digits[0]) if digits else 0


def fetch_video_metadata(video_id: str, api_key: str | None = None) -> dict[str, Any]:
    """Fetch video metadata via YouTube Data API v3 if key is set, else via oEmbed."""
    key = api_key or os.getenv("YOUTUBE_API_KEY")
    url = f"https://www.youtube.com/watch?v={video_id}"
    fallback = {
        "id": video_id,
        "url": url,
        "title": f"YouTube Video ({video_id})",
        "channel": "Unknown Channel",
        "thumbnail": f"https://img.youtube.com/vi/{video_id}/hqdefault.jpg",
        "view_count": None,
        "like_count": None,
        "published_at": None,
    }

    if key:
        try:
            from googleapiclient.discovery import build

            youtube = build("youtube", "v3", developerKey=key)
            resp = youtube.videos().list(part="snippet,statistics", id=video_id).execute()
            items = resp.get("items", [])
            if items:
                snippet = items[0].get("snippet", {})
                stats = items[0].get("statistics", {})
                thumbs = snippet.get("thumbnails", {})
                thumb_url = (
                    thumbs.get("high", {}).get("url")
                    or thumbs.get("medium", {}).get("url")
                    or fallback["thumbnail"]
                )
                return {
                    "id": video_id,
                    "url": url,
                    "title": snippet.get("title", fallback["title"]),
                    "channel": snippet.get("channelTitle", fallback["channel"]),
                    "thumbnail": thumb_url,
                    "view_count": int(stats["viewCount"]) if "viewCount" in stats else None,
                    "like_count": int(stats["likeCount"]) if "likeCount" in stats else None,
                    "published_at": snippet.get("publishedAt"),
                }
        except Exception:
            pass

    # API-key-free fallback via YouTube oEmbed
    try:
        oembed_resp = requests.get(
            "https://www.youtube.com/oembed",
            params={"url": url, "format": "json"},
            timeout=10,
        )
        if oembed_resp.status_code == 200:
            data = oembed_resp.json()
            fallback["title"] = data.get("title", fallback["title"])
            fallback["channel"] = data.get("author_name", fallback["channel"])
            fallback["thumbnail"] = data.get("thumbnail_url", fallback["thumbnail"])
    except Exception:
        pass

    return fallback


def _fetch_comments_via_api(
    video_id: str, max_comments: int, api_key: str, sort_by: str
) -> list[dict[str, Any]]:
    """Fetch top-level comments using YouTube Data API v3."""
    from googleapiclient.discovery import build
    from googleapiclient.errors import HttpError

    youtube = build("youtube", "v3", developerKey=api_key)
    order = "relevance" if sort_by == "popular" else "time"
    comments: list[dict[str, Any]] = []
    next_page_token = None

    while len(comments) < max_comments:
        batch_size = min(100, max_comments - len(comments))
        try:
            resp = (
                youtube.commentThreads()
                .list(
                    part="snippet",
                    videoId=video_id,
                    maxResults=batch_size,
                    order=order,
                    textFormat="plainText",
                    pageToken=next_page_token,
                )
                .execute()
            )
        except HttpError as exc:
            err_msg = str(exc)
            if "commentsDisabled" in err_msg:
                raise RuntimeError("Comments are disabled on this video.") from exc
            raise

        for item in resp.get("items", []):
            top = item["snippet"]["topLevelComment"]["snippet"]
            published = top.get("publishedAt", "")[:10]
            comments.append(
                {
                    "text": top.get("textDisplay", ""),
                    "likes": int(top.get("likeCount", 0)),
                    "author": top.get("authorDisplayName", ""),
                    "date": published or None,
                }
            )

        next_page_token = resp.get("nextPageToken")
        if not next_page_token:
            break

    return comments


def _fetch_comments_via_downloader(
    video_id: str, max_comments: int, sort_by: str, max_retries: int = 3
) -> list[dict[str, Any]]:
    """Fetch comments without an API key using youtube-comment-downloader with retry resilience."""
    from youtube_comment_downloader import (
        SORT_BY_POPULAR,
        SORT_BY_RECENT,
        YoutubeCommentDownloader,
    )

    sort_mode = SORT_BY_POPULAR if sort_by == "popular" else SORT_BY_RECENT
    url = f"https://www.youtube.com/watch?v={video_id}"

    last_error: Exception | None = None
    best_comments: list[dict[str, Any]] = []

    for attempt in range(1, max_retries + 1):
        comments: list[dict[str, Any]] = []
        try:
            downloader = YoutubeCommentDownloader()
            generator = downloader.get_comments_from_url(url, sort_by=sort_mode, sleep=0.25)

            # Filter out nested reply threads so one heated reply chain does not skew the video sample
            top_level_gen = (raw for raw in generator if not raw.get("reply"))

            for raw in islice(top_level_gen, max_comments):
                date_str = None
                if raw.get("time_parsed"):
                    try:
                        dt = datetime.fromtimestamp(float(raw["time_parsed"]), tz=timezone.utc)
                        date_str = dt.strftime("%Y-%m-%d")
                    except (ValueError, TypeError, OSError):
                        date_str = None

                comments.append(
                    {
                        "text": raw.get("text", ""),
                        "likes": _parse_like_count(raw.get("votes")),
                        "author": raw.get("author", ""),
                        "date": date_str,
                    }
                )
            return comments
        except Exception as exc:
            last_error = exc
            if len(comments) > len(best_comments):
                best_comments = comments
            # If YouTube dropped the connection mid-stream after we already collected enough comments, use them
            if len(best_comments) >= min(25, max_comments):
                return best_comments
            if attempt < max_retries:
                time.sleep(1.5 * attempt)

    if best_comments:
        return best_comments
    raise RuntimeError(
        f"YouTube closed the connection while fetching comments after {max_retries} retries. "
        f"Please try again in a few seconds or lower Max Top-Level Comments. ({last_error})"
    ) from last_error


def fetch_comments(
    video_id: str,
    max_comments: int = 200,
    api_key: str | None = None,
    sort_by: str = "popular",
) -> list[dict[str, Any]]:
    """Fetch YouTube comments using API v3 if key is provided, else API-free downloader."""
    key = api_key or os.getenv("YOUTUBE_API_KEY")
    if key:
        try:
            return _fetch_comments_via_api(video_id, max_comments, key, sort_by)
        except RuntimeError:
            raise
        except Exception:
            # Fall back seamlessly to API-free downloader on quota/network API errors
            pass

    return _fetch_comments_via_downloader(video_id, max_comments, sort_by)


def get_cache_path(video_id: str) -> Path:
    return CACHE_DIR / f"{video_id}.json"


def load_cached_analysis(video_id: str) -> dict[str, Any] | None:
    path = get_cache_path(video_id)
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return None


def save_cached_analysis(video_id: str, payload: dict[str, Any]) -> Path:
    path = get_cache_path(video_id)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    return path


def list_cached_videos() -> list[dict[str, str]]:
    """List cached demo analyses available in cache/."""
    items: list[dict[str, str]] = []
    for path in sorted(CACHE_DIR.glob("*.json")):
        try:
            with path.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
            video = data.get("video", {})
            score = data.get("evaluation", {}).get("overall_score")
            items.append(
                {
                    "cache_key": path.stem,
                    "id": video.get("id", path.stem),
                    "title": video.get("title", path.stem),
                    "channel": video.get("channel", ""),
                    "model": data.get("model_name", "NLP Model"),
                    "score": f"{score:.1f}" if isinstance(score, (int, float)) else "-",
                }
            )
        except Exception:
            continue
    return items
