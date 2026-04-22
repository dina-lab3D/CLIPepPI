# Requires: pip install huggingface-hub
from huggingface_hub import snapshot_download
snapshot_download(repo_id="dorstein0909/ClipPepPI", repo_type="dataset", allow_patterns="data/*")
