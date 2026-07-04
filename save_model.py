
from huggingface_hub import hf_hub_download

path = hf_hub_download(
    repo_id="arnabdhar/YOLOv8-nano-weapon-detection",
    filename="weights/best.pt"
)
import shutil
shutil.copy(path, "weapon_best.pt")
print("✅ Downloaded: weapon_best.pt")