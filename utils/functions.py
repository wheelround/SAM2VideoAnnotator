import colorsys
import os
import random
import shutil
import subprocess

import cv2
import numpy as np


def generate_distinct_color():
    """
    Generate a bright, visually distinct RGB color.
    Uses HSV space to avoid dark/gray colors.
    """
    h = random.random()                  # Hue: [0, 1]
    s = random.uniform(0.6, 0.9)          # Saturation
    v = random.uniform(0.7, 0.95)         # Value (brightness)

    r, g, b = colorsys.hsv_to_rgb(h, s, v)
    return int(r * 255), int(g * 255), int(b * 255)


def _extract_frames(video_path: str, fps: int = 5, output_dir: str = "temp_frames") -> None:
    """Extract frames from a video using ffmpeg at a specified fps.
    Args:
        `video_path` (str): Path to the input video file.
        `fps` (int, optional): Frames per second to extract. Defaults to 5.
        `output_dir` (str, optional): Directory to save extracted frames. Defaults to "temp_frames".
    Returns:
        None
    """
    _clean_temp_frames(output_dir)
    # Create output directory if it doesn't exist
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    # Extract frames using ffmpeg
    command = (
        f"ffmpeg -i {video_path} -q:v 2 -start_number 0 "
        f"-vf fps={fps} {output_dir}/%05d.jpg"
    )
    # Run the command
    subprocess.run(command, shell=True)
    print(f"Frames extracted to: {output_dir}")
    print(f"Total frames: {len(os.listdir(output_dir))}")


def _load_frames(frames_dir: str) -> list[np.ndarray]:
    """
    Load extracted frames into memory.
    """
    frame_files = sorted(os.listdir(frames_dir))
    frames = []
    for fname in frame_files:
        img = cv2.imread(os.path.join(frames_dir, fname))
        frames.append(img)
    return frames


def _clean_temp_frames(temp_dir: str) -> None:
    """Remove temporary frames directory.
    Args:
        `temp_dir` (str): Path to the temporary frames directory.
    Returns:
        None
    """
    if os.path.exists(temp_dir):
        shutil.rmtree(temp_dir)
        print(f"Removed temporary directory: {temp_dir}")
