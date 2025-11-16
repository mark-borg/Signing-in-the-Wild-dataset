@echo off
setlocal
cd /d "%~dp0"

REM Ensure venv exists
if not exist ".venv" (
    py -m venv .venv
)

REM Activate venv
call ".venv\Scripts\activate.bat"

REM Ensure tools are up to date
python -m pip install --upgrade pip >nul 2>&1
pip install -U yt-dlp >nul 2>&1

REM Ensure output dir exists
if not exist "videos" (
    mkdir "videos"
)

REM Run download (skip errors, resume, archive completed IDs)
yt-dlp -i -a "Signing_in_the_Wild_video_urls.txt" -o "videos\%%(id)s.%%(ext)s" --no-playlist --sleep-requests 2 --continue --download-archive "downloaded_archive.txt" --extractor-args "youtube:player_client=android" -f "bv*+ba/b"

endlocal

