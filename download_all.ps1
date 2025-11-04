$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not (Test-Path ".venv")) {
  py -m venv .venv
}

. .\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip | Out-Null
pip install -U yt-dlp | Out-Null

if (-not (Test-Path "videos")) {
  New-Item -ItemType Directory -Path "videos" | Out-Null
}

yt-dlp -i -a ".\Signing_in_the_Wild_video_urls.txt" -o ".\videos\%(id)s.%(ext)s" --no-playlist --sleep-requests 2 --continue --download-archive ".\downloaded_archive.txt" --extractor-args "youtube:player_client=android" -f "bv*+ba/b"

