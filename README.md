# SAM2 Video Annotator

SAM2 Video Annotator is a graphical user interface (GUI) tool designed to assist in video annotation. It uses OpenCV, NumPy, and Tkinter to create an interactive environment where users can annotate video frames with object tracks, positive/negative point prompts for segmentation, and masks.

## Table of Contents
1. [Features](#features)
2. [Installation](#installation)
3. [Usage](#usage)
4. [Keyboard Controls](#keyboard-controls)
5. [Mouse Controls](#mouse-controls)
6. [Contributing](#contributing)
7. [License](#license)

## Features
- **Video Loading:** Open and load video files.
- **Frame Navigation:** Navigate through video frames using keyboard shortcuts.
- **Annotation Mode:** Toggle annotation mode to add points and manage tracks.
- **Track Management:** Create, rename, and reset tracks with a dropdown menu.
- **Mask Propagation:** Propagate annotated masks across the entire video.
- **Video Save:** Save annotated videos and COCO format annotations.

## Installation
To install the required dependencies, follow these steps:

1. Clone the repository:
   ```bash
   https://github.com/wheelround/SAM2VideoAnnotator.git
   cd SAM2VideoAnnotator
   ```

2. Install the necessary Python packages:
   ```bash
   pip install -r requirements.txt
   ```

3. Download the necessary SAM2.1 checkpoints:
   ```bash
   cd checkpoints
   source download_ckpts.sh
   cd ..
   ```

## Usage
To start using SAM2 Video Annotator, simply run the script:

```bash
python main.py
```

### Keyboard Controls
- **ESC:** Exit application.
- **'o':** Open video file.
- **'d':** Go to previous frame.
- **'f':** Go to next frame.
- **'a':** Go to first frame.
- **'g':** Go to last frame.
- **'n':** Toggle annotation mode.
- **'t':** Create new track.
- **'l':** Open track selector.
- **'e':** Reset active track.
- **'r':** Rename active track.
- **'c':** Clear current frame annotations.
- **'p':** Propagate masks across video.
- **'s':** Save annotations as COCO JSON.
- **'v':** Save annotated video as MP4.

### Mouse Controls
- **Left Click:** Add positive point prompt.
- **Right Click:** Remove point near cursor or add negative point prompt.
- **Mouse Wheel:** Zoom in/out (only in annotation mode).

## Contributing
Contributions are welcome! If you have any bug reports, feature suggestions, or improvements, please open an issue or submit a pull request.

## License
This project is licensed under the Apache 2.0 License - see the [LICENSE](LICENSE) file for details.