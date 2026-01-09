import json
from pathlib import Path
import cv2
import numpy as np
import pycocotools.mask as mask_utils
from dataclasses import dataclass, field
from typing import Optional

from tqdm import tqdm
from .functions import generate_distinct_color


@dataclass
class PromptPoint:
    """A point prompt for segmentation."""
    x: int  # x coordinate
    y: int  # y coordinate
    is_positive: bool  # True for positive point, False for negative


@dataclass
class Track:
    """A segmented object within a single frame."""
    track_id: int  # Unique track ID
    sam_obj_id: int  # Corresponding SAM object ID
    prompts: list[PromptPoint] = field(default_factory=list)  # List of prompt points
    mask: Optional[np.ndarray] = None  # Current mask for the track
    bbox: Optional[tuple[int, int, int, int]] = None  # Bounding box for the track
    area: Optional[float] = None  # Area of the segmented region
    segmentation: Optional[dict] = None  # Segmentation data (e.g., RLE or polygon)


@dataclass
class TrackMeta:
    """Metadata for a track."""
    track_id: int  # Unique track ID
    label: str  # Label for the track
    color: tuple[int, int, int]  # Color for visualization


@dataclass
class FrameAnnotation:
    """Annotations for a single frame."""
    frame_idx: int  # Frame index
    tracks: dict[int, Track] = field(default_factory=dict)  # Tracks in the frame
    width: Optional[int] = None  # width of the frame
    height: Optional[int] = None  # height of the frame
    file_name: Optional[str] = None  # name of the frame file, e.g., "000123.jpg"

    def add_track(self, track_id: int, sam_obj_id: int):  # , label: str, color: tuple):
        """Add a new track to the frame."""
        self.tracks[track_id] = Track(track_id, sam_obj_id)  # Create new track
        print(f"[DEBUG] Track {track_id} added to frame {self.frame_idx}")


@dataclass
class AnnotationStore:
    """Store for video annotations."""
    frames: dict[int, FrameAnnotation] = field(default_factory=dict)  # Frame annotations
    _next_track_id: int = 1  # Next available track ID
    _next_sam_obj_id: int = 1  # Next available SAM object ID
    sam_to_track: dict[int, int] = field(default_factory=dict)  # Mapping from SAM object ID to track ID
    tracks_meta: dict[int, TrackMeta] = field(default_factory=dict)  # Global track metadata
    frame_width: Optional[int] = None  # width of frames
    frame_height: Optional[int] = None  # height of frames
    frame_file_pattern: Optional[str] = None  # pattern for frame file names, e.g., "{:05d}.jpg"

    def get_frame(self, frame_idx: int) -> FrameAnnotation:
        """Retrieve or create FrameAnnotation for a given frame index."""
        if frame_idx not in self.frames:
            frame = FrameAnnotation(frame_idx)
            if self.frame_width is not None:
                frame.width = self.frame_width
                frame.height = self.frame_height
                frame.file_name = self.frame_file_pattern.format(frame_idx)
            self.frames[frame_idx] = frame
        return self.frames[frame_idx]

    def new_track(self, frame_idx: int, label: str = "object") -> tuple[int, int]:
        """Create a new track in the specified frame."""
        # Assign unique IDs
        track_id = self._next_track_id
        self._next_track_id += 1
        # Assign SAM object ID
        sam_obj_id = self._next_sam_obj_id
        self._next_sam_obj_id += 1
        self.sam_to_track[sam_obj_id] = track_id
        # Add track to frame
        color = generate_distinct_color()
        self.tracks_meta[track_id] = TrackMeta(track_id, label, color)  # Global track metadata
        self.frames[frame_idx].add_track(track_id, sam_obj_id)  # Create track

        return track_id, sam_obj_id

    def set_frame_dimensions(self, frames_dir: str):
        """Set frame dimensions based on actual image files in frames_dir."""
        frame_files = sorted(Path(frames_dir).glob("*.[jJ][pP][gG]"))  # jpg, jpeg
        if not frame_files:
            raise ValueError(f"{frames_dir} doesn't contain any jpg images.")

        # Take the first frame to get dimensions
        first_frame = cv2.imread(str(frame_files[0]))
        if first_frame is None:
            raise ValueError("Failed to read the first frame")

        w, h = first_frame.shape[1], first_frame.shape[0]

        # Set global frame dimensions
        self.frame_width = w
        self.frame_height = h
        self.frame_file_pattern = "{:05d}.jpg"

        print(f"[INFO] Set frame dimensions: {w}x{h}")

    def to_coco_annotations(self) -> dict:
        """
        Convert annotations to COCO format.
        """
        images = []
        annotations = []
        categories = []
        category_name_to_id = {}
        ann_id = 1

        # Gather categories
        for track_id, meta in self.tracks_meta.items():
            label = meta.label
            if label not in category_name_to_id:
                cat_id = len(category_name_to_id) + 1
                category_name_to_id[label] = cat_id
                categories.append({
                    "id": cat_id,
                    "name": label,
                    "supercategory": "object",
                })

        # Gather images and annotations
        total_frames = len(self.frames)
        pbar = tqdm(sorted(self.frames.items()), total=total_frames, desc="Processing frames")

        for frame_idx, frame in pbar:

            image_id = frame_idx
            images.append({
                "id": image_id,
                "file_name": frame.file_name or f"{frame_idx:05d}.jpg",
                "width": frame.width,
                "height": frame.height,
            })

            # Annotations by tracks
            for track_id, track in frame.tracks.items():
                if track.mask is None or track.bbox is None:
                    continue

                cat_id = category_name_to_id[self.tracks_meta[track_id].label]
                x_min, y_min, x_max, y_max = track.bbox
                bbox_coco = [float(x_min), float(y_min), float(x_max - x_min), float(y_max - y_min)]

                # Mask -> RLE
                mask = track.mask.astype(np.uint8)
                rle = mask_utils.encode(np.asfortranarray(mask))
                rle["counts"] = rle["counts"].decode("ascii")

                # Refresh Track for future calls
                track.segmentation = rle
                track.area = float(np.sum(mask))

                annotations.append({
                    "id": ann_id,
                    "image_id": image_id,
                    "category_id": cat_id,
                    "bbox": bbox_coco,
                    "area": track.area,
                    "iscrowd": 0,
                    "segmentation": rle,
                    "track_id": track_id,  # Custom field for track ID
                })
                ann_id += 1

        return {
            "info": {"description": "Annotations", "version": "1.0"},
            "licenses": [],
            "images": images,
            "annotations": annotations,
            "categories": categories,
        }

    def save_coco(self, output_path: str):
        """Save annotations in COCO format to a JSON file."""
        coco_data = self.to_coco_annotations()
        Path(output_path).write_text(json.dumps(coco_data, indent=2), encoding="utf-8")
        print(f"[INFO] COCO saved: {output_path}")
