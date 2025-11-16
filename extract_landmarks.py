import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from tqdm import tqdm

# MediaPipe is reasonably heavy to import; we import inside worker to be safe with Windows spawn


VIDEO_EXTENSIONS = {".mp4", ".mkv", ".webm", ".avi", ".mov", ".m4v"}


def list_video_files(input_dir: Path) -> List[Path]:
    return sorted([p for p in input_dir.iterdir() if p.suffix.lower() in VIDEO_EXTENSIONS])


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def list_frame_dirs(input_dir: Path) -> List[Path]:
    """Return subdirectories that contain at least one image file."""
    frame_dirs: List[Path] = []
    for p in sorted([d for d in input_dir.iterdir() if d.is_dir()]):
        try:
            has_image = any((p / f).suffix.lower() in IMAGE_EXTENSIONS for f in os.listdir(p))
        except Exception:
            has_image = False
        if has_image:
            frame_dirs.append(p)
    return frame_dirs


def ensure_output_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def landmarks_to_array(landmarks, num_points: int, include_visibility: bool = False) -> Tuple[np.ndarray, bool]:
    """Convert MediaPipe landmark list to numpy array; returns (array, present_flag).

    If landmarks is None, returns (NaN array, False).
    """
    if landmarks is None:
        dims = 4 if include_visibility else 3
        return np.full((num_points, dims), np.nan, dtype=np.float32), False
    if include_visibility:
        arr = np.zeros((num_points, 4), dtype=np.float32)
        for i, lm in enumerate(landmarks.landmark):
            arr[i, 0] = lm.x
            arr[i, 1] = lm.y
            arr[i, 2] = lm.z
            arr[i, 3] = getattr(lm, "visibility", np.float32(1.0))
        return arr, True
    else:
        arr = np.zeros((num_points, 3), dtype=np.float32)
        for i, lm in enumerate(landmarks.landmark):
            arr[i, 0] = lm.x
            arr[i, 1] = lm.y
            arr[i, 2] = lm.z
        return arr, True


def process_single_video(
    video_path: Path,
    output_dir: Path,
    include_hands: bool = False,
) -> Tuple[Path, bool, Optional[str]]:
    """Process one video and save landmarks to .npz.

    Returns (output_path, success, error_message_if_any)
    """
    try:
        import mediapipe as mp  # Imported inside to play well with multiprocessing on Windows

        mp_holistic = mp.solutions.holistic

        out_path = output_dir / f"{video_path.stem}.npz"
        if out_path.exists():
            return out_path, True, None  # Skip if already processed

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return out_path, False, f"Failed to open video: {video_path}"

        # Video metadata
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS)) if cap.get(cv2.CAP_PROP_FPS) else 0.0

        face_frames: List[np.ndarray] = []  # [F, 478, 3]
        pose_frames: List[np.ndarray] = []  # [F, 33, 4]
        face_present_flags: List[bool] = []
        pose_present_flags: List[bool] = []

        lh_frames: List[np.ndarray] = []  # [F, 21, 3]
        rh_frames: List[np.ndarray] = []  # [F, 21, 3]
        lh_present_flags: List[bool] = []
        rh_present_flags: List[bool] = []

        holistic = mp_holistic.Holistic(
            static_image_mode=False,
            model_complexity=1,
            refine_face_landmarks=True,
            smooth_landmarks=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        try:
            while True:
                ok, frame_bgr = cap.read()
                if not ok:
                    break
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                # Improve performance by disabling writeable
                frame_rgb.flags.writeable = False
                results = holistic.process(frame_rgb)

                face_arr, face_present = landmarks_to_array(
                    results.face_landmarks, num_points=478, include_visibility=False
                )
                pose_arr, pose_present = landmarks_to_array(
                    results.pose_landmarks, num_points=33, include_visibility=True
                )

                face_frames.append(face_arr)
                pose_frames.append(pose_arr)
                face_present_flags.append(face_present)
                pose_present_flags.append(pose_present)

                if include_hands:
                    lh_arr, lh_present = landmarks_to_array(
                        results.left_hand_landmarks, num_points=21, include_visibility=False
                    )
                    rh_arr, rh_present = landmarks_to_array(
                        results.right_hand_landmarks, num_points=21, include_visibility=False
                    )
                    lh_frames.append(lh_arr)
                    rh_frames.append(rh_arr)
                    lh_present_flags.append(lh_present)
                    rh_present_flags.append(rh_present)
        finally:
            holistic.close()
            cap.release()

        # Stack lists into arrays
        face_np = np.stack(face_frames, axis=0) if face_frames else np.zeros((0, 478, 3), dtype=np.float32)
        pose_np = np.stack(pose_frames, axis=0) if pose_frames else np.zeros((0, 33, 4), dtype=np.float32)
        face_present_np = np.asarray(face_present_flags, dtype=np.bool_) if face_present_flags else np.zeros((0,), dtype=np.bool_)
        pose_present_np = np.asarray(pose_present_flags, dtype=np.bool_) if pose_present_flags else np.zeros((0,), dtype=np.bool_)

        save_dict: Dict[str, np.ndarray] = {
            "face": face_np,  # [F, 478, 3] (x,y,z) normalized to image
            "pose": pose_np,  # [F, 33, 4] (x,y,z,visibility) normalized, v in [0,1]
            "face_present": face_present_np,
            "pose_present": pose_present_np,
            "width": np.array(width, dtype=np.int32),
            "height": np.array(height, dtype=np.int32),
            "fps": np.array(fps, dtype=np.float32),
            "video": np.array(str(video_path.name)),
        }

        if include_hands:
            lh_np = np.stack(lh_frames, axis=0) if lh_frames else np.zeros((0, 21, 3), dtype=np.float32)
            rh_np = np.stack(rh_frames, axis=0) if rh_frames else np.zeros((0, 21, 3), dtype=np.float32)
            lh_present_np = np.asarray(lh_present_flags, dtype=np.bool_) if lh_present_flags else np.zeros((0,), dtype=np.bool_)
            rh_present_np = np.asarray(rh_present_flags, dtype=np.bool_) if rh_present_flags else np.zeros((0,), dtype=np.bool_)
            save_dict.update(
                {
                    "left_hand": lh_np,
                    "right_hand": rh_np,
                    "left_hand_present": lh_present_np,
                    "right_hand_present": rh_present_np,
                }
            )

        np.savez_compressed(out_path, **save_dict)
        return out_path, True, None
    except Exception as e:
        return output_dir / f"{video_path.stem}.npz", False, str(e)


def natural_sort_key(s: str):
    import re
    _nsre = re.compile(r"(\d+)")
    return [int(text) if text.isdigit() else text.lower() for text in re.split(_nsre, s)]


def process_single_frames(
    frames_dir: Path,
    output_dir: Path,
    include_hands: bool = False,
) -> Tuple[Path, bool, Optional[str]]:
    """Process one frames directory and save landmarks to .npz.

    The "video" metadata is set to the directory name.
    """
    try:
        import mediapipe as mp  # Imported inside to play well with multiprocessing on Windows

        mp_holistic = mp.solutions.holistic

        out_path = output_dir / f"{frames_dir.name}.npz"
        if out_path.exists():
            return out_path, True, None  # Skip if already processed

        # Collect frame files
        try:
            files = [f for f in os.listdir(frames_dir) if (frames_dir / f).suffix.lower() in IMAGE_EXTENSIONS]
        except Exception as e:
            return out_path, False, f"Failed to list frames in {frames_dir}: {e}"
        if not files:
            return out_path, False, f"No image frames found in: {frames_dir}"
        files.sort(key=natural_sort_key)

        face_frames: List[np.ndarray] = []  # [F, 478, 3]
        pose_frames: List[np.ndarray] = []  # [F, 33, 4]
        face_present_flags: List[bool] = []
        pose_present_flags: List[bool] = []

        lh_frames: List[np.ndarray] = []  # [F, 21, 3]
        rh_frames: List[np.ndarray] = []  # [F, 21, 3]
        lh_present_flags: List[bool] = []
        rh_present_flags: List[bool] = []

        width = 0
        height = 0
        fps = 0.0  # Unknown for frames; keep 0.0

        holistic = mp_holistic.Holistic(
            static_image_mode=False,
            model_complexity=1,
            refine_face_landmarks=True,
            smooth_landmarks=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        try:
            for fname in files:
                img_bgr = cv2.imread(str(frames_dir / fname), cv2.IMREAD_COLOR)
                if img_bgr is None:
                    # Record empty landmarks for this frame
                    face_arr = np.full((478, 3), np.nan, dtype=np.float32)
                    pose_arr = np.full((33, 4), np.nan, dtype=np.float32)
                    face_frames.append(face_arr)
                    pose_frames.append(pose_arr)
                    face_present_flags.append(False)
                    pose_present_flags.append(False)
                    if include_hands:
                        lh_frames.append(np.full((21, 3), np.nan, dtype=np.float32))
                        rh_frames.append(np.full((21, 3), np.nan, dtype=np.float32))
                        lh_present_flags.append(False)
                        rh_present_flags.append(False)
                    continue

                if width == 0 or height == 0:
                    height, width = img_bgr.shape[:2]

                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                img_rgb.flags.writeable = False
                results = holistic.process(img_rgb)

                face_arr, face_present = landmarks_to_array(
                    results.face_landmarks, num_points=478, include_visibility=False
                )
                pose_arr, pose_present = landmarks_to_array(
                    results.pose_landmarks, num_points=33, include_visibility=True
                )

                face_frames.append(face_arr)
                pose_frames.append(pose_arr)
                face_present_flags.append(face_present)
                pose_present_flags.append(pose_present)

                if include_hands:
                    lh_arr, lh_present = landmarks_to_array(
                        results.left_hand_landmarks, num_points=21, include_visibility=False
                    )
                    rh_arr, rh_present = landmarks_to_array(
                        results.right_hand_landmarks, num_points=21, include_visibility=False
                    )
                    lh_frames.append(lh_arr)
                    rh_frames.append(rh_arr)
                    lh_present_flags.append(lh_present)
                    rh_present_flags.append(rh_present)
        finally:
            holistic.close()

        face_np = np.stack(face_frames, axis=0) if face_frames else np.zeros((0, 478, 3), dtype=np.float32)
        pose_np = np.stack(pose_frames, axis=0) if pose_frames else np.zeros((0, 33, 4), dtype=np.float32)
        face_present_np = np.asarray(face_present_flags, dtype=np.bool_) if face_present_flags else np.zeros((0,), dtype=np.bool_)
        pose_present_np = np.asarray(pose_present_flags, dtype=np.bool_) if pose_present_flags else np.zeros((0,), dtype=np.bool_)

        save_dict: Dict[str, np.ndarray] = {
            "face": face_np,
            "pose": pose_np,
            "face_present": face_present_np,
            "pose_present": pose_present_np,
            "width": np.array(width, dtype=np.int32),
            "height": np.array(height, dtype=np.int32),
            "fps": np.array(fps, dtype=np.float32),
            "video": np.array(str(frames_dir.name)),
        }

        if include_hands:
            lh_np = np.stack(lh_frames, axis=0) if lh_frames else np.zeros((0, 21, 3), dtype=np.float32)
            rh_np = np.stack(rh_frames, axis=0) if rh_frames else np.zeros((0, 21, 3), dtype=np.float32)
            lh_present_np = np.asarray(lh_present_flags, dtype=np.bool_) if lh_present_flags else np.zeros((0,), dtype=np.bool_)
            rh_present_np = np.asarray(rh_present_flags, dtype=np.bool_) if rh_present_flags else np.zeros((0,), dtype=np.bool_)
            save_dict.update(
                {
                    "left_hand": lh_np,
                    "right_hand": rh_np,
                    "left_hand_present": lh_present_np,
                    "right_hand_present": rh_present_np,
                }
            )

        np.savez_compressed(out_path, **save_dict)
        return out_path, True, None
    except Exception as e:
        return output_dir / f"{frames_dir.name}.npz", False, str(e)


def _worker(args: Tuple[Path, Path, bool]) -> Tuple[Path, bool, Optional[str]]:
    video_path, output_dir, include_hands = args
    return process_single_video(video_path, output_dir, include_hands)


def _worker_frames(args: Tuple[Path, Path, bool]) -> Tuple[Path, bool, Optional[str]]:
    frames_dir, output_dir, include_hands = args
    return process_single_frames(frames_dir, output_dir, include_hands)


def run_parallel(
    videos: List[Path],
    output_dir: Path,
    processes: int,
    include_hands: bool,
) -> None:
    from multiprocessing import Pool, get_context

    ensure_output_dir(output_dir)
    tasks = [(v, output_dir, include_hands) for v in videos]

    # Using spawn for Windows compatibility
    with get_context("spawn").Pool(processes=processes) as pool:
        successes = 0
        errors: List[Tuple[Path, str]] = []
        for out_path, ok, err in tqdm(
            pool.imap_unordered(_worker, tasks), total=len(tasks), desc="Extracting", unit="video"
        ):
            if ok:
                successes += 1
            else:
                errors.append((out_path, err or "unknown error"))

    if errors:
        print("\nCompleted with errors on the following videos:", file=sys.stderr)
        for out_path, err in errors:
            print(f"- {out_path.name}: {err}", file=sys.stderr)
    print(f"\nSuccessfully processed {successes}/{len(videos)} videos. Outputs in: {output_dir}")


def run_parallel_frames(
    frame_dirs: List[Path],
    output_dir: Path,
    processes: int,
    include_hands: bool,
) -> None:
    from multiprocessing import Pool, get_context

    ensure_output_dir(output_dir)
    tasks = [(d, output_dir, include_hands) for d in frame_dirs]

    with get_context("spawn").Pool(processes=processes) as pool:
        successes = 0
        errors: List[Tuple[Path, str]] = []
        for out_path, ok, err in tqdm(
            pool.imap_unordered(_worker_frames, tasks), total=len(tasks), desc="Extracting (frames)", unit="video"
        ):
            if ok:
                successes += 1
            else:
                errors.append((out_path, err or "unknown error"))

    if errors:
        print("\nCompleted with errors on the following frame directories:", file=sys.stderr)
        for out_path, err in errors:
            print(f"- {out_path.name}: {err}", file=sys.stderr)
    print(f"\nSuccessfully processed {successes}/{len(frame_dirs)} sequences. Outputs in: {output_dir}")


def compute_shoulder_center(pose: np.ndarray) -> np.ndarray:
    """Compute per-frame shoulder center from pose array [F,33,4] -> [F,3] of (x,y,z).

    If either shoulder is NaN on a frame, the center for that frame is NaN.
    """
    if pose.size == 0:
        return np.zeros((0, 3), dtype=np.float32)
    left = pose[:, 11, :3]  # left shoulder (idx 11)
    right = pose[:, 12, :3]  # right shoulder (idx 12)
    center = (left + right) / 2.0
    # If either side is NaN, result becomes NaN automatically
    return center.astype(np.float32)


def normalize_landmarks_arrays(
    data: Dict[str, np.ndarray],
    translate: bool = True,
    scale_by_shoulder: bool = False,
    scale_mode: str = "xy",
) -> Dict[str, np.ndarray]:
    """Return a copy of data with coordinates normalized by shoulder-center per frame.

    Keys potentially present: face [F,468,3], pose [F,33,4], left_hand/right_hand [F,21,3].
    We subtract the shoulder center from x,y,z dims. Visibility (pose[...,3]) is kept.
    """
    out = dict(data)
    pose = data.get("pose")
    if pose is None or pose.size == 0:
        return out

    center = compute_shoulder_center(pose)
    # Mask of frames where center is finite
    finite_mask = np.all(np.isfinite(center), axis=1)
    if center.shape[0] == 0:
        return out

    if translate:
        # Translate face
        face = data.get("face")
        if face is not None and face.size > 0 and face.shape[0] == center.shape[0]:
            face_norm = face.copy()
            valid = finite_mask
            face_norm[valid, :, :3] = face_norm[valid, :, :3] - center[valid, None, :]
            out["face"] = face_norm

        # Translate pose (xyz only; preserve visibility)
        if pose is not None and pose.size > 0 and pose.shape[0] == center.shape[0]:
            pose_norm = pose.copy()
            valid = finite_mask
            pose_norm[valid, :, :3] = pose_norm[valid, :, :3] - center[valid, None, :]
            out["pose"] = pose_norm

        # Translate hands (optional)
        for hand_key in ("left_hand", "right_hand"):
            hand = data.get(hand_key)
            if hand is not None and hand.size > 0 and hand.shape[0] == center.shape[0]:
                hand_norm = hand.copy()
                valid = finite_mask
                hand_norm[valid, :, :3] = hand_norm[valid, :, :3] - center[valid, None, :]
                out[hand_key] = hand_norm

    # Optional: scale by shoulder distance per frame
    scale_factors = None
    if scale_by_shoulder:
        # Compute per-frame shoulder distance
        left = pose[:, 11, :3]
        right = pose[:, 12, :3]
        diff = left - right
        if scale_mode == "xyz":
            d = np.linalg.norm(diff, axis=1)
            scale_label = "shoulder_distance_xyz"
        else:
            d = np.linalg.norm(diff[:, :2], axis=1)
            scale_label = "shoulder_distance_xy"
        scale_factors = np.empty_like(d, dtype=np.float32)
        scale_factors[:] = np.nan
        valid_scale = np.isfinite(d) & (d > 0.0) & finite_mask
        scale_factors[valid_scale] = 1.0 / d[valid_scale]

        # Apply scaling to all coordinates (face/pose/hand) where valid
        if face is not None and face.size > 0:
            face_scaled = out["face"].copy()
            valid_idx = np.where(valid_scale)[0]
            if valid_idx.size > 0:
                s = scale_factors[valid_idx][:, None, None]
                face_scaled[valid_idx, :, :3] = face_scaled[valid_idx, :, :3] * s
            out["face"] = face_scaled

        if pose is not None and pose.size > 0:
            pose_scaled = out["pose"].copy()
            valid_idx = np.where(valid_scale)[0]
            if valid_idx.size > 0:
                s = scale_factors[valid_idx][:, None, None]
                pose_scaled[valid_idx, :, :3] = pose_scaled[valid_idx, :, :3] * s
            out["pose"] = pose_scaled

        for hand_key in ("left_hand", "right_hand"):
            hand = data.get(hand_key)
            if hand is not None and hand.size > 0:
                hand_scaled = out[hand_key].copy()
                valid_idx = np.where(valid_scale)[0]
                if valid_idx.size > 0:
                    s = scale_factors[valid_idx][:, None, None]
                    hand_scaled[valid_idx, :, :3] = hand_scaled[valid_idx, :, :3] * s
                out[hand_key] = hand_scaled

    # Add metadata
    if translate:
        out["normalized"] = np.array(True)
        out["normalization"] = np.array("shoulder_center")
    out["translated"] = np.array(bool(translate))
    out["scaled"] = np.array(bool(scale_by_shoulder))
    if scale_by_shoulder:
        out["scale"] = np.array(scale_label)
        out["scale_factors"] = scale_factors.astype(np.float32)
    return out


def save_normalized_from_npz(
    in_path: Path,
    out_path: Path,
    translate: bool = True,
    scale_by_shoulder: bool = False,
    scale_mode: str = "xy",
) -> Tuple[Path, bool, Optional[str]]:
    try:
        with np.load(in_path, allow_pickle=False) as npz:
            data = {k: npz[k] for k in npz.files}
        norm = normalize_landmarks_arrays(
            data,
            translate=bool(translate),
            scale_by_shoulder=scale_by_shoulder,
            scale_mode=scale_mode,
        )
        np.savez_compressed(out_path, **norm)
        return out_path, True, None
    except Exception as e:
        return out_path, False, str(e)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract face and upper-body landmarks from videos using MediaPipe Holistic.")
    parser.add_argument("--input", type=str, default=str(Path("videos")), help="Input directory containing videos or frame folders (with --from-frames)")
    parser.add_argument("--output", type=str, default=str(Path("landmarks")), help="Output directory for .npz files")
    parser.add_argument("--processes", type=int, default=max(1, (os.cpu_count() or 1) - 1), help="Number of parallel worker processes")
    parser.add_argument("--include-hands", action="store_true", help="Also extract left/right hand landmarks (21 points each)")
    parser.add_argument("--from-frames", action="store_true", help="Read frames from subfolders under --input instead of reading videos")
    parser.add_argument("--save-normalized", action="store_true", help="Also write <video>.normalized...npz with shoulder-center normalized coordinates")
    parser.add_argument("--normalize-only", action="store_true", help="Do not run MediaPipe; create normalized files from existing .npz outputs")
    parser.add_argument("--normalize-translate", action="store_true", help="Apply translation to shoulder center (default if --save-normalized without scale flags)")
    parser.add_argument("--normalize-scale", action="store_true", help="Scale normalized coordinates by inverse shoulder distance per frame")
    parser.add_argument(
        "--normalize-scale-mode",
        type=str,
        default="xy",
        choices=["xy", "xyz"],
        help="Distance computed in XY (image plane) or XYZ",
    )
    args = parser.parse_args()

    input_dir = Path(args.input)
    output_dir = Path(args.output)
    processes = max(1, int(args.processes))

    if not input_dir.exists() or not input_dir.is_dir():
        print(f"Input directory not found: {input_dir}", file=sys.stderr)
        sys.exit(1)

    # Frames vs videos mode
    from_frames = bool(args.from_frames)
    if from_frames:
        frame_dirs = list_frame_dirs(input_dir)
        if not frame_dirs:
            print(f"No frame directories with images found in {input_dir}", file=sys.stderr)
            sys.exit(1)
        print(f"Found {len(frame_dirs)} frame directories in {input_dir}")
        print(f"Writing outputs to {output_dir}")
        print(f"Using {processes} processes; include_hands={bool(args.include_hands)}")

        if not args.normalize_only:
            run_parallel_frames(frame_dirs, output_dir, processes, include_hands=bool(args.include_hands))
        else:
            print("Skipping extraction (--normalize-only)")

        if args.save_normalized or args.normalize_only:
            created = 0
            skipped = 0
            failed: List[Tuple[str, str]] = []
            for d in frame_dirs:
                base_npz = output_dir / f"{d.name}.npz"
                if args.normalize_scale:
                    suffix = f".normalized.{args.normalize_scale_mode}.npz"
                else:
                    suffix = ".normalized.npz"
                norm_npz = output_dir / f"{d.name}{suffix}"
                if not base_npz.exists():
                    skipped += 1
                    continue
                if norm_npz.exists():
                    skipped += 1
                    continue
                out_path, ok, err = save_normalized_from_npz(
                    base_npz,
                    norm_npz,
                    translate=bool(args.normalize_translate) or (not args.normalize_scale),
                    scale_by_shoulder=bool(args.normalize_scale),
                    scale_mode=str(args.normalize_scale_mode),
                )
                if ok:
                    created += 1
                else:
                    failed.append((out_path.name, err or "unknown error"))

            print(f"Normalized files created: {created}, skipped: {skipped}")
            if failed:
                print("Errors while creating normalized files:", file=sys.stderr)
                for name, err in failed:
                    print(f"- {name}: {err}", file=sys.stderr)
    else:
        videos = list_video_files(input_dir)
        if not videos:
            print(f"No videos found in {input_dir}", file=sys.stderr)
            sys.exit(1)

        print(f"Found {len(videos)} videos in {input_dir}")
        print(f"Writing outputs to {output_dir}")
        print(f"Using {processes} processes; include_hands={bool(args.include_hands)}")

        if not args.normalize_only:
            run_parallel(videos, output_dir, processes, include_hands=bool(args.include_hands))
        else:
            print("Skipping extraction (--normalize-only)")

        if args.save_normalized or args.normalize_only:
            # Create normalized files from existing base outputs
            created = 0
            skipped = 0
            failed: List[Tuple[str, str]] = []
            for v in videos:
                base_npz = output_dir / f"{v.stem}.npz"
                # Determine suffix based on translate/scale options
                if args.normalize_scale:
                    suffix = f".normalized.{args.normalize_scale_mode}.npz"
                else:
                    suffix = ".normalized.npz"
                norm_npz = output_dir / f"{v.stem}{suffix}"
                if not base_npz.exists():
                    # If extraction was skipped or failed, we cannot normalize this video
                    skipped += 1
                    continue
                if norm_npz.exists():
                    skipped += 1
                    continue
                out_path, ok, err = save_normalized_from_npz(
                    base_npz,
                    norm_npz,
                    translate=bool(args.normalize_translate) or (not args.normalize_scale),
                    scale_by_shoulder=bool(args.normalize_scale),
                    scale_mode=str(args.normalize_scale_mode),
                )
                if ok:
                    created += 1
                else:
                    failed.append((out_path.name, err or "unknown error"))

            print(f"Normalized files created: {created}, skipped: {skipped}")
            if failed:
                print("Errors while creating normalized files:", file=sys.stderr)
                for name, err in failed:
                    print(f"- {name}: {err}", file=sys.stderr)


if __name__ == "__main__":
    main()


