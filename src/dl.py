from huggingface_hub import snapshot_download, HfApi
import os
R=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for m in ['microsoft/mdeberta-v3-base','jhu-clsp/mmBERT-base','FacebookAI/xlm-roberta-large']:
    fs=HfApi().list_repo_files(m); st=any(f.endswith('.safetensors') for f in fs)
    ig=['*.onnx*','onnx/*','*.h5','*.msgpack','*.ot','rust*','optimizer*','checkpoint*','*generator*']+(['*.bin'] if st else [])
    p=snapshot_download(m,local_dir=f'{R}/models/{m.split("/")[1]}',ignore_patterns=ig); print(m,st,sorted(os.listdir(p)),flush=True)
