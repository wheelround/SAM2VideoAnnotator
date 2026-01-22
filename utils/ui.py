import os
import shutil
from tkinter import Tk, Toplevel, Listbox, SINGLE, END, filedialog, ttk, Label, StringVar, Button
from tkinter.simpledialog import askstring
import cv2
import numpy as np
from typing import Optional

from tqdm import tqdm
from .annotator import SAM2VideoAnnotator
from .classes import AnnotationStore, PromptPoint, Track
from .functions import _extract_frames, _load_frames


WINDOW_NAME = "SAM2 Video Annotator"
WINDOW_WIDTH = 1920
WINDOW_HEIGHT = 1080

FPS = 5

POINT_SIZE = 5
POINT_DELETE_RADIUS = 3

OUTPUT_DIR = "./output"

PPE_ITEMS = [
    {"label": "person", "en": "Person", "ru": "Человек"},
    {"label": "helmet", "en": "Helmet", "ru": "Каска"},
    {"label": "cap", "en": "Cap", "ru": "Кепка"},
    {"label": "hood", "en": "Hood", "ru": "Колпак"},
    {"label": "safety_glasses_open", "en": "Safety Glasses (Open)", "ru": "Очки защитные открытые"},
    {"label": "safety_goggles_closed", "en": "Safety Goggles (Closed)", "ru": "Очки защитные закрытые"},
    {"label": "face_shield", "en": "Face Shield", "ru": "Щиток защитный лицевой"},
    {"label": "face_shield_helmet_mount", "en": "Helmet-Mounted Face Shield", "ru": "Щиток защитный лицевой с креплением на каску"},
    {"label": "half_mask_anti_aerosol", "en": "Anti-Aerosol Half Mask", "ru": "Полумаска противоаэрозольная"},
    {"label": "half_mask_with_filter", "en": "Half Mask with Filter Cartridge", "ru": "Полумаска с фильтрующим патроном"},
    {"label": "full_face_mask_with_filters", "en": "Full Face Mask with Filter Cartridges", "ru": "Маска полнолицевая с фильтрующими патронами"},
    {"label": "gloves", "en": "Gloves", "ru": "Перчатки"},
    {"label": "workwear", "en": "Workwear", "ru": "Спецодежда"},
    {"label": "mask", "en": "Mask", "ru": "Маска"},
    {"label": "car", "en": "Car", "ru": "Машина"}
]


class UI:
    """
    UI class for SAM2 video annotation.

    A tkinter-based graphical user interface for annotating video frames using the SAM2 video annotator.
    Provides functionality for:
    - Loading and displaying video frames
    - Creating and managing object tracks across frames
    - Adding positive/negative point prompts for segmentation
    - Visualizing masks and bounding boxes
    - Propagating annotations across frames
    - Saving annotated videos and COCO format annotations

    Attributes:
        annotator (SAM2VideoAnnotator): The underlying video annotator instance.
        frames (list[np.ndarray]): List of extracted video frames.
        frame_idx (int): Current frame index being displayed.
        active_track_id (Optional[int]): ID of the currently selected track for annotation.
        annotation_mode (bool): Whether annotation mode is active.
        mouse_x (int | None): Current mouse X coordinate.
        mouse_y (int | None): Current mouse Y coordinate.
        tk_root (Tk): Root tkinter window (hidden).
        loaded (bool): Whether a video has been successfully loaded.
        track_win (Toplevel): Track selection window.
        track_list (Listbox): Listbox widget displaying available tracks.
        video_name (str): Name of the currently loaded video.
        video_dir (str): Directory of the currently loaded video.

    Keyboard Controls:
        ESC: Exit application
        'o': Open video file
        'd': Previous frame
        'f': Next frame
        'a': First frame
        'g': Last frame
        'n': Toggle annotation mode
        't': Create new track
        'l': Open track selector
        'e': Reset active track
        'r': Rename active track
        'c': Clear current frame annotations
        'p': Propagate masks across video
        's': Save annotations as COCO JSON
        'v': Save annotated video as MP4

    Mouse Controls (in annotation mode):
        Left Click: Add positive point prompt
        Right Click: Remove point near cursor or add negative point prompt
        """
    def __init__(self, annotator: SAM2VideoAnnotator):
        """
        Args:
            annotator (SAM2VideoAnnotator): SAM2 video annotator.
            annotation_store (AnnotationStore): Annotation storage.
        """
        self.annotator: SAM2VideoAnnotator = annotator

        self.frames: list[np.ndarray] = []
        self.frame_idx: int = 0

        self.zoom = 1.0

        self.active_track_id: Optional[int] = None
        self.annotation_mode: bool = False

        self.mouse_x: int | None = None
        self.mouse_y: int | None = None

        self.tk_root = Tk()
        self.tk_root.withdraw()

        self.loaded = False
        self.propagated = False

        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL)
        cv2.resizeWindow(WINDOW_NAME, WINDOW_WIDTH, WINDOW_HEIGHT)

        screen_w = self.tk_root.winfo_screenwidth()
        screen_h = self.tk_root.winfo_screenheight()
        x = (screen_w - WINDOW_WIDTH) // 2
        y = (screen_h - WINDOW_HEIGHT) // 2
        cv2.moveWindow(WINDOW_NAME, x, y)

        cv2.setMouseCallback(WINDOW_NAME, self._on_mouse)

    def _open_video(self):
        """
        Open file dialog and extract frames.
        """
        if self.loaded:
            print("[INFO] Video already loaded, reloading will erase current annotations and state.")
            self.annotator.annotation_store = AnnotationStore()
            self.frames: list[np.ndarray] = []
            self.frame_idx: int = 0
            self.active_track_id: Optional[int] = None
            self.annotation_mode: bool = False
            self.propagated = False
        self.video_path = filedialog.askopenfilename(
            title="Select video file",
            filetypes=[("Video files", "*.mp4 *.avi *.mov")]
        )
        if not self.video_path:
            return
        self.video_name = self.video_path.split("/")[-1].split(".")[0]
        self.video_dir = os.path.dirname(self.video_path).split("/")[-1]
        self.annotator.video_path = self.video_path
        self.annotator.output_path = os.path.join(OUTPUT_DIR, self.video_dir, self.video_name)
        print(f"[INFO] Loading video: {self.video_name}")
        _extract_frames(self.video_path, fps=FPS, output_dir=self.annotator.output_path)

        self.frames = _load_frames(self.annotator.output_path)
        self.frame_idx = 0

        self.annotator.init_video(self.annotator.output_path)

        self.loaded = True

        print(f"[INFO] Loaded {len(self.frames)} frames")

    def _save_annotated_video(self, fps: int = 5) -> None:
        """Gather annotated frames and save as video."""
        if not self.frames:
            print("[INFO] Data frames are empty, nothing to save.")
            return

        if not self.annotator.output_path:
            print("[INFO] Output path is not specified, cannot save video.")
            return

        output_path = os.path.join(self.annotator.output_path, f"{self.video_name}_annotated.mp4")

        print("[INFO] Collecting annotated frames into video...")

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')

        # Get frame dimensions
        h, w = self.frames[0].shape[:2]
        out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

        total_frames = len(self.frames)

        for i in tqdm(range(total_frames), desc="Writing frames", total=total_frames):
            frame = self.frames[i]
            vis = self._draw_overlay(frame, frame_idx=i, _save=True)
            out.write(vis)

        out.release()
        print(f"[INFO] Video saved: {output_path}")

    def _on_mouse(self, event, x, y, flags, param):
        """
        Handle mouse clicks for point annotation.
        """
        self.mouse_x = x
        self.mouse_y = y

        if not self.annotation_mode or self.active_track_id is None:
            return

        if event == cv2.EVENT_LBUTTONDOWN:
            self._add_point(is_positive=True)

        elif event == cv2.EVENT_RBUTTONDOWN:
            if not self._reset_point():
                self._add_point(is_positive=False)

        elif event == cv2.EVENT_MOUSEWHEEL:
            if flags > 0:
                self.zoom = min(self.zoom * 1.1, 5.0)
            else:
                self.zoom = max(self.zoom / 1.1, 0.2)
            return

    def _add_point(self, is_positive: bool):
        """
        Create PromptPoint and pass it to annotator.
        """
        if self.active_track_id is None:
            return

        if self.mouse_x is None or self.mouse_y is None:
            return

        prompt = PromptPoint(
            x=self.mouse_x,
            y=self.mouse_y,
            is_positive=is_positive
        )
        self.annotator.add_point(self.frame_idx, self.active_track_id, prompt)

    def _find_track_under_cursor(self) -> int | None:
        """
        Return track_id whose mask contains the current cursor position.
        If multiple masks overlap, the first match is returned.
        """
        if self.mouse_x is None or self.mouse_y is None:
            return None

        frame = self.annotator.annotation_store.get_frame(self.frame_idx)

        x, y = self.mouse_x, self.mouse_y

        for track_id, track in frame.tracks.items():
            if track.mask is None:
                continue

            # Bounds check (safety)
            if y < 0 or y >= track.mask.shape[0]:
                continue
            if x < 0 or x >= track.mask.shape[1]:
                continue

            if track.mask[y, x]:
                return track_id

        return None

    def _find_point_near(self, track: Track, x: int, y: int, frame_idx: int):
        for point in track.prompts:
            if (point.x - x) ** 2 + (point.y - y) ** 2 <= POINT_DELETE_RADIUS ** 2:
                return point
        return None

    def _blend_mask(self, vis: np.ndarray, mask: np.ndarray, color: tuple, alpha: float):
        """
        Alpha-blend a color into vis where mask is True.
        Safe against invalid or missing masks.
        """

        # Defensive checks
        if mask is None:
            return vis

        if not isinstance(mask, np.ndarray):
            return vis

        if mask.dtype != np.bool_:
            return vis

        if mask.shape != vis.shape[:2]:
            return vis

        if not mask.any():
            return vis

        # Create color overlay
        overlay = np.zeros_like(vis, dtype=np.uint8)
        overlay[:] = color

        # Blend only masked pixels
        vis[mask] = cv2.addWeighted(
            vis[mask], 1.0 - alpha,
            overlay[mask], alpha,
            0
        )

        return vis

    def _create_track_with_dropdown(self):
        """Create a new track with label selected from dropdown"""
        dialog = Toplevel(self.tk_root)
        dialog.title("Select PPE Label")
        w, h = 350, 150
        # размеры экрана
        dialog.update_idletasks()
        sw = dialog.winfo_screenwidth()
        sh = dialog.winfo_screenheight()
        x = (sw - w) // 2
        y = (sh - h) // 2
        dialog.geometry(f"{w}x{h}+{x}+{y}")
        dialog.attributes('-topmost', True)

        Label(dialog, text="Select PPE Label:", font=("Arial", 11)).pack(pady=10)
        selected_label = StringVar()

        # List of labels with both Russian and English
        label_to_value = {f"{item['en']}": item['label'] for item in PPE_ITEMS}
        combo = ttk.Combobox(dialog, values=list(label_to_value.keys()), textvariable=selected_label, width=40, state="readonly")
        combo.pack(pady=10)
        combo.current(0)

        def confirm(event=None):
            choice = selected_label.get()
            label_value = label_to_value[choice]
            dialog.destroy()
            track_id = self.annotator.create_track(self.frame_idx, label=label_value)
            self.active_track_id = track_id
            self.annotation_mode = True
            print(f"[INFO] New track {track_id} → {label_value}")

        Button(dialog, text="OK", command=confirm).pack(pady=10)
        dialog.bind("<Return>", lambda e: confirm())
        dialog.bind("<space>", lambda e: confirm())

        combo.focus_set()

        dialog.wait_window(dialog)

    def _open_track_selector(self):
        """Open track selection window"""
        if hasattr(self, 'track_win'):
            self.track_win.destroy()

        self.track_win = Toplevel(self.tk_root)
        self.track_win.title("Tracks")
        self.track_win.geometry("280x500")

        # Position window to the right of the main window
        self.track_win.geometry(f"+{WINDOW_WIDTH + 10}+50")
        self.track_win.attributes('-topmost', True)

        self.track_list = Listbox(self.track_win, selectmode=SINGLE, height=20)
        self.track_list.pack(fill="both", expand=True, padx=5, pady=5)

        self.track_list.bind("<<ListboxSelect>>", self._on_track_select)
        self._update_track_list()

    def _update_track_list(self):
        """Update track listbox contents (every 500ms)"""
        self.track_list.delete(0, END)

        for track_id, meta in self.annotator.annotation_store.tracks_meta.items():
            self.track_list.insert(END, f"#{track_id} {meta.label} rgb{meta.color}")

            # Highlight active track
            if track_id == self.active_track_id:
                self.track_list.selection_set(self.track_list.size() - 1)

        # Recursive update
        self.track_win.after(500, self._update_track_list)

    def _on_track_select(self, event):
        """"Choose active track from the listbox"""
        sel = self.track_list.curselection()
        if sel:
            track_id = int(self.track_list.get(sel[0]).split('#')[1].split()[0])
            self.active_track_id = track_id
            self.annotation_mode = True
            print(f"[INFO] Active track: {track_id}")

    def _rename_track(self):
        """Rename selected track"""
        sel = self.track_list.curselection()
        if sel and self.active_track_id:
            new_name = askstring("Rename", "New label:", initialvalue=self.annotator.annotation_store.tracks_meta[self.active_track_id].label)
            if new_name:
                self.annotator.annotation_store.tracks_meta[self.active_track_id].label = new_name

    def _draw_overlay(self, frame: np.ndarray, frame_idx: Optional[int] = None, _save: bool = False) -> np.ndarray:
        """
        Draw points, masks and UI overlay.
        """
        if frame_idx is None:
            frame_idx = self.frame_idx
        vis = frame.copy()
        aframe = self.annotator.annotation_store.get_frame(frame_idx)

        # Draw frame counter
        cv2.putText(
            vis,
            f"Frame: {frame_idx + 1}/{len(self.frames)}",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            2,
            (0, 255, 0),
            10
        )
        # Find hovered track
        hovered_track_id = self._find_track_under_cursor()

        # Draw tracks
        for track_id, track in aframe.tracks.items():
            base_color = self.annotator.annotation_store.tracks_meta[track_id].color

            if not _save and (track_id != self.active_track_id and self.annotation_mode):
                continue

            if track_id == self.active_track_id:
                alpha = 0.8
            elif track_id == hovered_track_id:
                alpha = 0.6
            else:
                alpha = 0.35

            # Draw points
            if self.annotation_mode and track_id == self.active_track_id and not _save:
                for p in track.prompts:
                    c = (0, 255, 0) if p.is_positive else (0, 0, 255)
                    cv2.circle(vis, (p.x, p.y), min(POINT_SIZE, max(1, int(POINT_SIZE / self.zoom))), c, -1)

            # Draw mask
            if track.mask is not None:
                vis = self._blend_mask(vis, track.mask, base_color, alpha)
                if track.bbox is not None:
                    x1, y1, x2, y2 = track.bbox
                    cv2.rectangle(vis, (x1, y1), (x2, y2), base_color, 2)

        return vis

    def run(self):
        """
        Main UI loop.
        """
        while True:
            if not self.frames:
                blank = np.zeros((WINDOW_HEIGHT, WINDOW_WIDTH, 3), dtype=np.uint8)
                cv2.imshow(WINDOW_NAME, blank)
            else:
                frame = self.frames[self.frame_idx]
                vis = self._draw_overlay(frame)
                cv2.imshow(WINDOW_NAME, vis)

            self.tk_root.update_idletasks()
            self.tk_root.update()

            key = cv2.waitKey(30) & 0xFF

            if key == 27:  # ESC
                break

            elif key == ord('o'):
                self._open_video()

            elif key == ord('d') and self.frames:
                self.frame_idx = max(0, self.frame_idx - 1)

            elif key == ord('f') and self.frames:
                self.frame_idx = min(len(self.frames) - 1, self.frame_idx + 1)

            elif key == ord('a') and self.frames:
                self.frame_idx = 0

            elif key == ord('g') and self.frames:
                self.frame_idx = len(self.frames) - 1

            elif key == ord('n'):
                self.annotation_mode = not self.annotation_mode
                if not self.annotation_mode:
                    self.active_track_id = None
                print(f"[INFO] Annotation mode: {self.annotation_mode}")

            elif key == ord('t'):
                self._create_track_with_dropdown()

            elif key == ord('l'):
                self._open_track_selector()

            elif key == ord('e'):
                self._reset_track()

            elif key == ord('r'):
                self._rename_track()

            elif key == ord('c'):
                self._reset_frame()

            elif key == ord('p'):
                self._propagate()
                self._save_annotated_video(fps=FPS)

            elif key == ord('s'):
                if self.annotator.output_path is not None:
                    self.annotator.save_coco(os.path.join(self.annotator.output_path, "annotations.json"))
                    self._save_annotated_video(fps=FPS)

            elif key == ord('v'):
                self._save_annotated_video(fps=FPS)

            elif key == ord('m'):
                parent_path = os.path.dirname(self.video_path).split("/")[:-1]
                new_dir = "annotated_" + os.path.dirname(self.video_path).split("/")[-1]
                move_path = os.path.join("/".join(parent_path), new_dir)
                if not os.path.exists(move_path):
                    os.makedirs(move_path)
                shutil.move(self.video_path, os.path.join(move_path, os.path.basename(self.video_path)))

            self.tk_root.update_idletasks()
            self.tk_root.update()

        cv2.destroyAllWindows()

    def _reset_point(self):
        """
        Remove point prompt near cursor from active track.
        """
        if self.active_track_id is None:
            return False

        frame = self.annotator.annotation_store.get_frame(self.frame_idx)
        track = frame.tracks[self.active_track_id]

        if track is None:
            return False

        if self.mouse_x is None or self.mouse_y is None:
            return False

        point = self._find_point_near(
            track,
            self.mouse_x,
            self.mouse_y,
            self.frame_idx
        )

        if point is None:
            return False

        track.prompts.remove(point)
        print(f"[INFO] Removed point ({point.x}, {point.y}) from track {self.active_track_id}")
        return True

    def _reset_track(self):
        """
        Remove all prompts and masks for a single track.
        """
        if self.active_track_id is None:
            return

        frame = self.annotator.annotation_store.get_frame(self.frame_idx)
        track = frame.tracks[self.active_track_id]

        if track is None:
            return

        track.prompts.clear()
        track.mask = None
        print(f"[INFO] Reset track {self.active_track_id}")

    def _reset_frame(self):
        """
        Remove all prompts and masks for current frame.
        """
        frame = self.annotator.annotation_store.get_frame(self.frame_idx)
        frame.tracks.clear()
        print(f"[INFO] Reset frame {self.frame_idx}")

    def _propagate(self):
        """
        Trigger mask propagation over the video.
        """
        if self.loaded:
            if not self.propagated:
                print("[INFO] Propagation started")
                self.propagated = True
                self.annotator.propagate()
            else:
                print("[INFO] Re-propagation started")
                self.annotator.re_propagate()
