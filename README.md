# Signing-in-the-Wild-dataset
This repository contains the **"Signing in the Wild" dataset**, created as part of a research project on sign language video detection via recurrent neural networks

Please read the paper *"Sign Language Detection 'In the Wild' with Recurrent Neural Networks"*.
Also please read the supplementary document for further information about this dataset. This is available here: https://github.com/mark-borg/sld-supp.pdf

File *candidate_video_urls.txt* contains a long list of URLs returned by YouTube in response to keyword-based queries such as 'sign language', 'signing', 'ASL', 'BSL', etc.
These URLs have not been vetted and may contain incorrect, inappropriate, and low-quality content. We have included this file here only for reasons of posterity. We intend to 
go through this list and vet the videos manually for any future enhancement of this dataset. Thus it **SHOULD NOT BE USED**.

File *Signing_in_the_Wild_video_urls.txt* contais the correct vetted list of 1120 videos for the 3 classes we are interested in. This is the list of videos which should be used and
which constitutes this dataset.

We are including the URLs only here, because the original videos are quite large in size: when downloaded, they will take up 53.4GB of disk space.
For downloading the videos, you can use the code we make available at: https://github.com/mark-borg/sign-language-detection.

File *groundtruth.txt* contains the manual annotations that we have performed on this dataset. Annotation was performed on the videos when sampled at 5Hz (5 fps).
groundtruth.txt contains space-separated data with one row per video frame. The first column is the video ID (as assigned by YouTube), the second column is the frame number,
and the thrid column is the label. The labels are as follows:

- S = signing
- P = speaking
- n = other (non-signing, non-speaking)
- ? = unlabelled frame


------
	
For any queries, please send an email to:    mborg2005@gmail.com


## Downloading the videos

You may download the videos using the vetted list `Signing_in_the_Wild_video_urls.txt`.

Option A (recommended): Use the provided scripts

- Windows CMD

  - Double‑click `download_all.cmd` or run from a terminal:

    ```
    download_all.cmd
    ```

- Windows PowerShell

  - Run from a PowerShell prompt:

    ```
    .\download_all.ps1
    ```

- Bash (Git Bash / WSL / Linux / macOS)

  - Run from a shell:

    ```
    bash download_all.sh
    ```

What the scripts do

- Create/activate a local virtual environment `.venv`.
- Install/update `yt-dlp`.
- Ensure the output directory `videos/` exists.
- Download all videos to `videos/<YouTubeID>.<ext>` with:
  - Resume of partial downloads
  - Skipping errors (e.g., private/unavailable videos)
  - Tracking of completed IDs in `downloaded_archive.txt` so re‑runs do not re‑download.

Option B: Use the Python downloader script

1. Create and activate a virtual environment, then install requirements:

    ```
    py -m venv .venv
    .\.venv\Scripts\Activate.ps1    # on PowerShell (Windows)
    # or: source .venv/bin/activate  # on Bash
    pip install -r requirements.txt
    ```

2. Run the downloader (pytube-based):

    ```
    py download_youtube_video_list.py --urls Signing_in_the_Wild_video_urls.txt --output .\videos
    ```

Notes

- The scripts (Option A) are generally more robust over time because they use `yt-dlp`.
- The Python script (Option B) skips videos that have already been fully downloaded but does not resume partial files. If you need resume support, use the scripts above.

## Landmark extraction (MediaPipe)

You can extract per-frame face mesh and upper-body pose landmarks for all videos using MediaPipe Holistic. Outputs are saved per-video as compressed `.npz` files containing arrays like `face` `[F,468,3]`, `pose` `[F,33,4]` (with visibility), presence masks, and video metadata.

1. Install dependencies (in your virtual environment):

    ```
    pip install -r requirements.txt
    ```

2. Run the extractor (processes videos in `videos/` by default and writes to `landmarks/`):

    ```
    py extract_landmarks.py --processes 4
    ```

   Optional: include hand landmarks too (left/right, 21 points each):

    ```
    py extract_landmarks.py --include-hands --processes 4
    ```

   You can change input/output directories:

    ```
    py extract_landmarks.py --input .\videos --output .\landmarks --processes 6
    ```

Output format per `.npz` file:

- `face`: float32 `[F,468,3]` normalized (x,y,z) in image coords
- `pose`: float32 `[F,33,4]` normalized (x,y,z,visibility)
- `face_present`: bool `[F]`
- `pose_present`: bool `[F]`
- `left_hand`, `right_hand`: float32 `[F,21,3]` (if `--include-hands`)
- `left_hand_present`, `right_hand_present`: bool `[F]` (if `--include-hands`)
- `width`, `height`: ints; `fps`: float; `video`: filename

### Normalized coordinates (shoulder-center)

You can also save a separate normalized file per video where the (x,y,z) coordinates are translated so that the origin is at the center of the line between the left and right shoulders, per frame. Visibility values are preserved.

Create normalized files alongside raw outputs:

```
py extract_landmarks.py --save-normalized --processes 4
```

Generate normalized files from existing `.npz` outputs without reprocessing videos:

```
py extract_landmarks.py --normalize-only --save-normalized
```

This writes `<video>.normalized.npz` with the same arrays as the base file, but coordinates are translated by the per-frame shoulder center. Metadata fields `normalized=True` and `normalization="shoulder_center"` are included.

Scale normalization by shoulder distance (size normalization):

```
# scale using shoulder distance in XY (image plane)
py extract_landmarks.py --save-normalized --normalize-scale --normalize-scale-mode xy

# scale using shoulder distance in full XYZ
py extract_landmarks.py --save-normalized --normalize-scale --normalize-scale-mode xyz

# make scaled normalized files from existing outputs only
py extract_landmarks.py --normalize-only --save-normalized --normalize-scale --normalize-scale-mode xy
```

When scaling is enabled, outputs are named `<video>.normalized.xy.npz` or `<video>.normalized.xyz.npz`. Additional metadata is included: `scaled=True`, `scale="shoulder_distance_xy|xyz"`, and per-frame `scale_factors`.