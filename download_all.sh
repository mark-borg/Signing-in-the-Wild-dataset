#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if [ ! -d .venv ]; then
  python -m venv .venv
fi

source .venv/bin/activate

python -m pip install --upgrade pip >/dev/null 2>&1
pip install -U yt-dlp >/dev/null 2>&1

mkdir -p videos

yt-dlp -i -a "./Signing_in_the_Wild_video_urls.txt" -o "./videos/%(id)s.%(ext)s" --no-playlist --sleep-requests 2 --continue --download-archive "./downloaded_archive.txt" --extractor-args "youtube:player_client=android" -f "bv*+ba/b"

