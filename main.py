from utils.ui import UI
from utils.annotator import SAM2VideoAnnotator


cfg_path = "configs/sam2.1/sam2.1_hiera_l.yaml"
checkpoint_path = "checkpoints/sam2.1_hiera_large.pt"
annotator = SAM2VideoAnnotator(cfg_path, checkpoint_path, device='cuda')
ui = UI(annotator)
ui.run()
