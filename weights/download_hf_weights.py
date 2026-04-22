# Requires: pip install huggingface-hub
from huggingface_hub import hf_hub_download
hf_hub_download(repo_id="dorstein0909/ClipPepPI", filename="weights/clipPepPI_weights.pt", repo_type="dataset")
