import os
import torch

from .classes import AnnotationStore, PromptPoint, Track
import numpy as np
from typing import Optional

from sam2.build_sam import build_sam2_video_predictor


class SAM2VideoAnnotator:
    def __init__(self, cfg, checkpoint, device='cuda') -> None:
        self.device = device
        # Set video path
        self.video_path: Optional[str] = None
        self.output_path: Optional[str] = None

        # Enable bfloat16 and TF32 for faster inference on compatible GPUs
        if device == 'cuda':
            # Enable bfloat16
            torch.autocast(device_type="cuda", dtype=torch.bfloat16).__enter__()
            # Enable TF32 for matmuls and convolutions (Ampere+ GPUs)
            if torch.cuda.get_device_properties(0).major >= 8:
                # Enable TF32
                torch.backends.cuda.matmul.allow_tf32 = True
                # Enable TF32 for cuDNN
                torch.backends.cudnn.allow_tf32 = True
            print("[INFO] bfloat16 + TF32 enabled for SAM2")

        # Build SAM2 video predictor
        self.predictor = build_sam2_video_predictor(cfg, checkpoint, device=device)
        # Initialize state
        self.state = None
        # Initialize annotation store
        self.annotation_store: AnnotationStore = AnnotationStore()

    def init_video(self, frames_dir: str):
        # Set frame dimensions in annotation store
        self.annotation_store.set_frame_dimensions(frames_dir)
        # Initialize video predictor with frames from the specified directory
        self.state = self.predictor.init_state(frames_dir)

    def add_point(self, frame_idx: int, track_id: int, point: PromptPoint):
        """
        Add a prompt point to a specific track on a specific frame and update mask.
        """
        frame = self.annotation_store.get_frame(frame_idx)
        print(f"[DEBUG] Frame {frame_idx}: Adding point ({point.x}, {point.y}) to track {track_id}")

        # Auto-create track in frame if it doesn't exist
        if track_id not in frame.tracks:
            # Find corresponding SAM object ID
            sam_obj_id = next(obj_id for obj_id, tid in self.annotation_store.sam_to_track.items() if tid == track_id)
            frame.add_track(track_id, sam_obj_id)
            print(f"[DEBUG] Auto-created track {track_id} in frame {frame_idx}")

        track = frame.tracks[track_id]
        track.prompts.append(point)

        points = np.array([[p.x, p.y] for p in track.prompts], dtype=np.float32)
        labels = np.array([1 if p.is_positive else 0 for p in track.prompts], dtype=np.int32)

        _, out_obj_ids, out_mask_logits = self.predictor.add_new_points_or_box(
            inference_state=self.state,
            frame_idx=frame_idx,
            obj_id=track.sam_obj_id,
            points=points,
            labels=labels,
        )

        for obj_id, mask_logits in zip(out_obj_ids, out_mask_logits):
            print(f"[DEBUG] Frame {frame_idx}: Received mask for SAM object ID {obj_id}")
            if obj_id != track.sam_obj_id:
                continue

            if mask_logits.ndim == 3:
                mask_logits = mask_logits[0]

            track.mask = (mask_logits > 0).cpu().numpy()
            track.bbox = self.find_box(track.mask)

            # Update segmentation and area for the track
            if track.mask is not None:
                track.area = float(np.sum(track.mask))

    def find_box(self, mask: Optional[np.ndarray]):
        """Find bounding box for a mask.
        :param mask: mask in which to find the bounding box
        :return: Tuple of 4 values for top-left and bottom-right points. (x_min, y_min, x_max, y_max). Or None if mask contains no segmented region.
        """
        if mask is None:
            return None
        coords = np.argwhere(mask)

        # If no coordinates found, return None
        if coords.size == 0:
            return None

        # Find bounding box
        y_min, x_min = coords.min(axis=0)
        y_max, x_max = coords.max(axis=0)

        return int(x_min), int(y_min), int(x_max), int(y_max)

    def create_track(self, frame_idx: int, label: str = "object") -> int:
        """
        Create a new track in the specified frame.
        """
        track_id, sam_obj_id = self.annotation_store.new_track(frame_idx, label)
        return track_id

    def remove_track_from_frame(self, frame_idx: int, track_id: int):
        """
        Remove track annotations from a specific frame (local only).
        """
        frame = self.annotation_store.frames.get(frame_idx)
        if frame and track_id in frame.tracks:
            del frame.tracks[track_id]

    def propagate(self):
        """
        Propagate masks over the entire video.
        """
        for frame_idx, out_obj_ids, out_mask_logits in self.predictor.propagate_in_video(self.state):
            frame = self.annotation_store.get_frame(frame_idx)

            for obj_id, mask_logits in zip(out_obj_ids, out_mask_logits):
                print(f"[DEBUG] Frame {frame_idx}: Propagated mask for SAM object ID {obj_id}")
                track_id = self.annotation_store.sam_to_track.get(obj_id)
                if track_id is None:
                    continue

                if mask_logits.ndim == 3:
                    mask_logits = mask_logits[0]

                mask = (mask_logits > 0).cpu().numpy()
                bbox = self.find_box(mask)

                if track_id not in frame.tracks:
                    # Create per-frame Track
                    frame.tracks[track_id] = Track(
                        track_id=track_id,
                        sam_obj_id=obj_id,
                        prompts=[],  # no prompts on propagated frames
                        mask=mask,
                        bbox=bbox
                    )
                else:
                    # Update existing Track
                    existing_track = frame.tracks[track_id]
                    existing_track.mask = mask
                    existing_track.bbox = bbox

                # COCO fields
                track = frame.tracks[track_id]
                if mask is not None:
                    track.area = float(np.sum(mask))

        if self.output_path is not None:
            self.save_coco(os.path.join(self.output_path, "annotations.json"))

    def re_propagate(self):
        """Full reannotation: reset state → re-add all points → propagate"""
        # Reset predictor state
        self.predictor.reset_state(self.state)
        print("[INFO] State reset")

        # Go through all frames and re-add points for each object
        for frame_idx in range(len(self.annotation_store.frames)):
            frame = self.annotation_store.get_frame(frame_idx)
            for track_id, track in frame.tracks.items():
                # Re-add all points for the track
                if track.prompts:
                    print(f"[DEBUG] Re-adding points for track {track_id} on frame {frame_idx}")

                    points = np.array([[p.x, p.y] for p in track.prompts], dtype=np.float32)
                    labels = np.array([1 if p.is_positive else 0 for p in track.prompts], dtype=np.int32)

                    self.predictor.add_new_points_or_box(
                        inference_state=self.state,
                        frame_idx=frame_idx,
                        obj_id=track.sam_obj_id,
                        points=points,
                        labels=labels,
                    )

        # Propagate with clean state + all points
        self.propagate()

    def save_coco(self, output_json: str):
        """Save annotations in COCO format to a JSON file."""
        self.annotation_store.save_coco(output_json)
