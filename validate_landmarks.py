import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

try:
    import cv2  # Optional: only needed when validating against videos
except Exception:
    cv2 = None


NPZ_COORD_KEYS = [
    "face",  # [F, 468|478, 3]
    "pose",  # [F, 33, 4]
    "left_hand",  # [F, 21, 3]
    "right_hand",  # [F, 21, 3]
]

PRESENCE_KEYS = [
    "face_present",
    "pose_present",
    "left_hand_present",
    "right_hand_present",
]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def count_source_frames(
    video_id_or_name: str,
    videos_dir: Optional[Path],
    frames_dir: Optional[Path],
) -> Optional[int]:
    """Try to determine number of frames in the source.

    Prefers frames_dir if a matching subfolder exists, otherwise tries videos_dir.
    Returns None if cannot determine.
    """
    # Frames directory mode
    if frames_dir is not None and frames_dir.exists():
        sub = frames_dir / Path(video_id_or_name).stem
        if sub.exists() and sub.is_dir():
            try:
                num = sum(1 for f in os.listdir(sub) if (sub / f).suffix.lower() in IMAGE_EXTENSIONS)
                return int(num)
            except Exception:
                pass

    # Videos directory mode
    if videos_dir is not None and videos_dir.exists() and cv2 is not None:
        # Accept any extension; pick the first matching file name (stem match)
        stem = Path(video_id_or_name).stem
        for p in videos_dir.iterdir():
            if p.is_file() and p.stem == stem:
                try:
                    cap = cv2.VideoCapture(str(p))
                    if cap.isOpened():
                        fc = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                        cap.release()
                        # Some containers report 0; fallback to None
                        return int(fc) if fc > 0 else None
                except Exception:
                    return None
                break

    return None


def get_frame_count_from_arrays(npz_data: Dict[str, np.ndarray]) -> Optional[int]:
    candidates: List[int] = []
    for key in NPZ_COORD_KEYS:
        arr = npz_data.get(key)
        if isinstance(arr, np.ndarray) and arr.ndim >= 2:
            candidates.append(int(arr.shape[0]))
    for key in PRESENCE_KEYS:
        arr = npz_data.get(key)
        if isinstance(arr, np.ndarray) and arr.ndim == 1:
            candidates.append(int(arr.shape[0]))
    if not candidates:
        return None
    # Majority or max
    try:
        return max(set(candidates), key=candidates.count)
    except Exception:
        return max(candidates)


def check_shapes(npz_data: Dict[str, np.ndarray], anomalies: List[str]) -> None:
    # Pose expected [F, 33, 4]
    pose = npz_data.get("pose")
    if pose is not None:
        if not (pose.ndim == 3 and pose.shape[1] == 33 and pose.shape[2] >= 3):
            anomalies.append(f"pose has unexpected shape {pose.shape}, expected [F,33,4]")

    # Face expected [F, 468|478, 3]
    face = npz_data.get("face")
    if face is not None:
        ok_points = face.ndim == 3 and face.shape[2] == 3 and face.shape[1] in (468, 478)
        if not ok_points:
            anomalies.append(f"face has unexpected shape {face.shape}, expected [F,468|478,3]")

    # Hands expected [F, 21, 3]
    for key in ("left_hand", "right_hand"):
        hand = npz_data.get(key)
        if hand is not None:
            if not (hand.ndim == 3 and hand.shape[1] == 21 and hand.shape[2] == 3):
                anomalies.append(f"{key} has unexpected shape {hand.shape}, expected [F,21,3]")


def check_presence_lengths(npz_data: Dict[str, np.ndarray], frames_in_npz: int, anomalies: List[str]) -> None:
    for key in PRESENCE_KEYS:
        arr = npz_data.get(key)
        if arr is not None and isinstance(arr, np.ndarray):
            if arr.ndim != 1 or int(arr.shape[0]) != int(frames_in_npz):
                anomalies.append(f"{key} length {arr.shape} != frames {frames_in_npz}")


def compute_nonempty_stats(npz_data: Dict[str, np.ndarray]) -> Dict[str, Dict[str, Union[int, float]]]:
    stats: Dict[str, Dict[str, Union[int, float]]] = {}

    def array_stats(arr: np.ndarray, dims: int) -> Dict[str, Union[int, float]]:
        # Consider only first 'dims' channels for coords (xyz), ignore visibility
        finite = np.isfinite(arr[..., :dims])
        num_finite = int(finite.sum())
        total_vals = int(np.prod(arr.shape[:-1]) * dims)
        nonzero = int(np.count_nonzero(np.nan_to_num(arr[..., :dims]) != 0))
        frac_finite = float(num_finite) / float(total_vals) if total_vals > 0 else 0.0
        frac_nonzero = float(nonzero) / float(total_vals) if total_vals > 0 else 0.0
        return {
            "finite_fraction": frac_finite,
            "nonzero_fraction": frac_nonzero,
        }

    if (face := npz_data.get("face")) is not None and face.size > 0:
        stats["face"] = array_stats(face, 3)
    if (pose := npz_data.get("pose")) is not None and pose.size > 0:
        stats["pose"] = array_stats(pose, 3)
    if (lh := npz_data.get("left_hand")) is not None and lh.size > 0:
        stats["left_hand"] = array_stats(lh, 3)
    if (rh := npz_data.get("right_hand")) is not None and rh.size > 0:
        stats["right_hand"] = array_stats(rh, 3)

    return stats


def validate_npz_file(
    npz_path: Path,
    videos_dir: Optional[Path],
    frames_dir: Optional[Path],
    tolerate_frame_diff: int = 2,
) -> Dict[str, Union[str, int, float, bool, Dict, List]]:
    result: Dict[str, Union[str, int, float, bool, Dict, List]] = {
        "file": str(npz_path),
        "ok": False,
        "anomalies": [],
    }
    anomalies: List[str] = []

    try:
        with np.load(npz_path, allow_pickle=False) as npz:
            data = {k: npz[k] for k in npz.files}
    except Exception as e:
        anomalies.append(f"failed_to_load: {e}")
        result["anomalies"] = anomalies
        return result

    # Shapes and frames
    frames_in_npz = get_frame_count_from_arrays(data) or 0
    result["frames_in_npz"] = int(frames_in_npz)

    check_shapes(data, anomalies)
    check_presence_lengths(data, frames_in_npz, anomalies)

    # Source frame count if resolvable
    video_name = data.get("video")
    source_frames: Optional[int] = None
    if isinstance(video_name, np.ndarray):
        try:
            video_name_str = str(video_name.item())
        except Exception:
            video_name_str = str(video_name)
    else:
        video_name_str = str(video_name) if video_name is not None else ""

    if video_name_str:
        source_frames = count_source_frames(video_name_str, videos_dir, frames_dir)
    result["frames_in_source"] = int(source_frames) if isinstance(source_frames, int) else None

    if isinstance(source_frames, int):
        if abs(int(frames_in_npz) - int(source_frames)) > int(tolerate_frame_diff):
            anomalies.append(
                f"frame_mismatch: npz={frames_in_npz} vs source={source_frames} (> {tolerate_frame_diff})"
            )

    # Non-empty statistics
    stats = compute_nonempty_stats(data)
    result["stats"] = stats

    # Heuristic anomalies for emptiness
    for key, st in stats.items():
        finite_fraction = float(st.get("finite_fraction", 0.0))
        nonzero_fraction = float(st.get("nonzero_fraction", 0.0))
        if finite_fraction < 0.05:
            anomalies.append(f"{key}: very low finite fraction ({finite_fraction:.3f})")
        if nonzero_fraction < 0.001:
            anomalies.append(f"{key}: nearly all zeros ({nonzero_fraction:.5f})")

    result["anomalies"] = anomalies
    result["ok"] = len(anomalies) == 0
    return result


def collect_npz_files(path: Path) -> List[Path]:
    if path.is_file() and path.suffix.lower() == ".npz":
        return [path]
    if path.is_dir():
        return sorted([p for p in path.iterdir() if p.is_file() and p.suffix.lower() == ".npz"])
    return []


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate landmark .npz files for shape and frame consistency")
    parser.add_argument("--input", required=True, help="Path to a .npz file or a directory of .npz files")
    parser.add_argument("--videos", type=str, default=str(Path("videos")), help="Optional path to videos directory for frame count check")
    parser.add_argument("--frames", type=str, default=str(Path("frames_native")), help="Optional path to frames root for frame count check")
    parser.add_argument("--tolerance", type=int, default=2, help="Allowed frame count difference vs source")
    parser.add_argument("--json", action="store_true", help="Output JSON report")
    args = parser.parse_args()

    input_path = Path(args.input)
    videos_dir = Path(args.videos) if args.videos else None
    frames_dir = Path(args.frames) if args.frames else None

    files = collect_npz_files(input_path)
    if not files:
        print(f"No .npz files found for input: {input_path}")
        return

    reports: List[Dict] = []
    for f in files:
        rep = validate_npz_file(f, videos_dir, frames_dir, tolerate_frame_diff=int(args.tolerance))
        reports.append(rep)

    if args.json:
        print(json.dumps(reports if len(reports) > 1 else reports[0], indent=2))
    else:
        for rep in reports:
            print(f"\nFile: {rep['file']}")
            print(f"  ok: {rep['ok']}")
            print(f"  frames_in_npz: {rep.get('frames_in_npz')}")
            print(f"  frames_in_source: {rep.get('frames_in_source')}")
            print(f"  anomalies: {rep.get('anomalies')}")
            print(f"  stats: {rep.get('stats')}")


if __name__ == "__main__":
    main()


