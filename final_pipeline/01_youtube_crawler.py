# -*- coding: utf-8 -*-
"""
01_youtube_crawler.py
=====================
Official YouTube Data API v3 Collector for E-Commerce Review Comments.

Collects public top-level viewer comments beneath e-commerce product and service
review videos across six retail verticals (Electronics, Fashion_Apparel,
Home_Kitchen, Beauty_Care, Digital_Services, General_Ecommerce).

Compliance & Reproducibility:
  - Uses ONLY the official YouTube Data API v3 (googleapiclient).
  - Never hardcodes API keys; reads YOUTUBE_API_KEY from a local .env file.
  - Enforces a 600-comment cap per video (replicating Moller et al., 2024).
  - Sanitizes XML-illegal characters and formula prefixes for Excel exports.

Usage:
  1. Create a .env file in your working directory containing:
       YOUTUBE_API_KEY=YOUR_OWN_GOOGLE_CLOUD_API_KEY
  2. Run:
       python 01_youtube_crawler.py

Student : Syed Moosa Raza (CIIT/SP23-BCS-136/SWL)
Course  : Marketing Research — Final Project
Advisor : Mr. Waqas | COMSATS University Islamabad, Sahiwal Campus
"""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True

import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from tqdm import tqdm

# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------
TARGET_COMMENTS = 30500       # Raw corpus target (30,500 top-level comments)
MAX_COMMENTS_PER_VIDEO = 600  # Mirrors Moller et al. (2024) per-video cap
MIN_VIDEO_COMMENTS = 250      # Ensures active discussion threads per video

# Domain-general e-commerce product & service review search queries
SEARCH_QUERIES = [
    ("Electronics", "smartphone honest review after 6 months"),
    ("Electronics", "wireless earbuds honest review don't buy"),
    ("Fashion_Apparel", "online clothing haul honest review quality"),
    ("Fashion_Apparel", "running shoes honest review pros and cons"),
    ("Home_Kitchen", "air fryer kitchen appliance honest review"),
    ("Home_Kitchen", "home gadgets online shopping honest review worth it"),
    ("Beauty_Care", "skincare product honest review waste of money"),
    ("Digital_Services", "online shopping app scam delivery review"),
    ("Digital_Services", "software subscription service honest review worth it"),
    ("General_Ecommerce", "Daraz online shopping honest review scam fake"),
]

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")


def get_youtube_client():
    """Initialize authenticated YouTube Data API v3 client from environment."""
    load_dotenv()
    api_key = os.getenv("YOUTUBE_API_KEY")
    if not api_key:
        raise ValueError(
            "Missing YOUTUBE_API_KEY environment variable. "
            "Set it in a local .env file before executing the crawler."
        )
    return build("youtube", "v3", developerKey=api_key)


def clean_for_excel(val) -> str:
    """Strip XML-illegal characters, normalize whitespace, guard formulas."""
    if pd.isna(val):
        return ""
    cleaned = ILLEGAL_CHARACTERS_RE.sub("", str(val))
    cleaned = re.sub(r"[\r\n\t]+", " ", cleaned).strip()
    if cleaned.startswith(("=", "+", "-", "@")):
        cleaned = "'" + cleaned
    return cleaned[:32000]


def discover_candidate_videos(youtube) -> dict:
    """Step 1: Discover public product/service review videos via API search."""
    candidates = {}
    print("Step 1/3: Discovering e-commerce review videos via YouTube Data API v3...")
    for domain, query in SEARCH_QUERIES:
        try:
            res = youtube.search().list(
                part="snippet",
                q=query,
                type="video",
                order="relevance",
                maxResults=25,
                relevanceLanguage="en",
            ).execute()
            for item in res.get("items", []):
                vid = item["id"]["videoId"]
                if vid not in candidates:
                    candidates[vid] = {
                        "video_id": vid,
                        "domain": domain,
                        "search_query": query,
                    }
        except HttpError as exc:
            print(f"Search warning for '{query}': {exc}")
        time.sleep(0.15)
    print(f"Found {len(candidates)} unique candidate videos.")
    return candidates


def fetch_video_metadata(youtube, candidates: dict) -> pd.DataFrame:
    """Step 2: Fetch metadata, filter kids/low-volume threads, round-robin balance."""
    print("Step 2/3: Fetching video metadata and balancing across six verticals...")
    video_ids = list(candidates.keys())
    valid_videos = []

    for i in range(0, len(video_ids), 50):
        batch = video_ids[i : i + 50]
        res = youtube.videos().list(
            part="snippet,statistics,status",
            id=",".join(batch),
        ).execute()
        for item in res.get("items", []):
            vid = item["id"]
            status = item.get("status", {})
            stats = item.get("statistics", {})
            snippet = item.get("snippet", {})
            if status.get("madeForKids", False):
                continue
            comment_count = int(stats.get("commentCount", 0))
            if comment_count < MIN_VIDEO_COMMENTS:
                continue
            valid_videos.append({
                "video_id": vid,
                "domain": candidates[vid]["domain"],
                "search_query": candidates[vid]["search_query"],
                "video_title": snippet.get("title", ""),
                "channel_title": snippet.get("channelTitle", ""),
                "video_published_at": snippet.get("publishedAt", ""),
                "video_description": snippet.get("description", "")[:1000],
                "view_count": int(stats.get("viewCount", 0)),
                "like_count": int(stats.get("likeCount", 0)),
                "total_comment_count": comment_count,
            })

    df_meta = pd.DataFrame(valid_videos)
    if df_meta.empty:
        raise RuntimeError("No eligible videos found. Lower MIN_VIDEO_COMMENTS.")

    # Round-robin ordering prevents one vertical from dominating the corpus
    df_meta = df_meta.sort_values("total_comment_count", ascending=False)
    df_meta["domain_rank"] = df_meta.groupby("domain").cumcount()
    df_meta = (
        df_meta.sort_values(["domain_rank", "total_comment_count"], ascending=[True, False])
        .drop(columns=["domain_rank"])
        .reset_index(drop=True)
    )
    print(f"Selected {len(df_meta)} eligible videos across {df_meta['domain'].nunique()} verticals.")
    return df_meta


def crawl_comments(youtube, df_meta: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Step 3: Collect up to MAX_COMMENTS_PER_VIDEO top-level comments per video."""
    print(f"Step 3/3: Crawling top-level comments (target: {TARGET_COMMENTS:,})...")
    all_comments = []
    seen_ids = set()
    used_vids = set()
    collected_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    pbar = tqdm(total=TARGET_COMMENTS, unit="comments")

    for _, row in df_meta.iterrows():
        if len(all_comments) >= TARGET_COMMENTS:
            break
        vid = row["video_id"]
        vid_count = 0
        page_token = None

        while vid_count < MAX_COMMENTS_PER_VIDEO and len(all_comments) < TARGET_COMMENTS:
            try:
                res = youtube.commentThreads().list(
                    part="snippet",
                    videoId=vid,
                    maxResults=100,
                    order="time",
                    textFormat="plainText",
                    pageToken=page_token,
                ).execute()
            except HttpError as exc:
                if "commentsDisabled" in str(exc):
                    break
                print(f"\nAPI notice on video {vid}: {exc}")
                break

            items = res.get("items", [])
            if not items:
                break

            for item in items:
                cid = item["id"]
                if cid in seen_ids:
                    continue
                seen_ids.add(cid)
                snip = item["snippet"]["topLevelComment"]["snippet"]
                text = snip.get("textDisplay", "").strip()
                if not text:
                    continue
                all_comments.append({
                    "comment_id": cid,
                    "video_id": vid,
                    "domain": row["domain"],
                    "video_title": row["video_title"],
                    "channel_title": row["channel_title"],
                    "comment_text": text,
                    "comment_published_at": snip.get("publishedAt", ""),
                    "comment_like_count": int(snip.get("likeCount", 0)),
                    "reply_count": int(item["snippet"].get("totalReplyCount", 0)),
                    "char_length": len(text),
                    "word_count": len(text.split()),
                    "collected_at_utc": collected_utc,
                })
                vid_count += 1
                pbar.update(1)
                if vid_count >= MAX_COMMENTS_PER_VIDEO or len(all_comments) >= TARGET_COMMENTS:
                    break

            page_token = res.get("nextPageToken")
            if not page_token:
                break
            time.sleep(0.05)

        if vid_count > 0:
            used_vids.add(vid)

    pbar.close()
    return df_meta[df_meta["video_id"].isin(used_vids)].copy(), pd.DataFrame(all_comments)


def export_outputs(df_meta: pd.DataFrame, df_comments: pd.DataFrame) -> None:
    """Save raw CSV corpus and metadata summary."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    raw_csv = RAW_DIR / "youtube_ecommerce_comments_raw.csv"
    meta_csv = RAW_DIR / "youtube_video_metadata.csv"
    df_comments.to_csv(raw_csv, index=False, encoding="utf-8-sig")
    df_meta.to_csv(meta_csv, index=False, encoding="utf-8-sig")
    print(f"\nCrawl complete: {len(df_comments):,} comments from {len(df_meta)} videos.")
    print(f"Saved raw corpus to: {raw_csv}")


if __name__ == "__main__":
    client = get_youtube_client()
    cands = discover_candidate_videos(client)
    meta = fetch_video_metadata(client, cands)
    used_meta, comments = crawl_comments(client, meta)
    export_outputs(used_meta, comments)
