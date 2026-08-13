import os
import sys
import argparse
import subprocess
import zipfile

# Dictionary mapping model keys to ModelScope / HuggingFace repository IDs
MODEL_REPOS = {
    "CosyVoice-300M": "iic/CosyVoice-300M",
    "CosyVoice-300M-SFT": "iic/CosyVoice-300M-SFT",
    "CosyVoice-300M-Instruct": "iic/CosyVoice-300M-Instruct",
    "CosyVoice2-0.5B": "iic/CosyVoice2-0.5B",
    "Fun-CosyVoice3-0.5B": "iic/Fun-CosyVoice3-0.5B",
    "CosyVoice-ttsfrd": "iic/CosyVoice-ttsfrd"
}

def download_model(model_name, target_dir="pretrained_models"):
    if model_name not in MODEL_REPOS:
        print(f"Error: Unknown model '{model_name}'. Available options: {list(MODEL_REPOS.keys())}")
        return False
    
    repo_id = MODEL_REPOS[model_name]
    save_path = os.path.join(target_dir, model_name)
    os.makedirs(save_path, exist_ok=True)
    
    print(f"Downloading {model_name} from ModelScope ({repo_id}) -> {save_path}...")
    
    try:
        from modelscope import snapshot_download
        snapshot_download(repo_id, local_dir=save_path)
        print(f"✓ Downloaded {model_name} to {save_path}")
        return True
    except Exception as e:
        print(f"Warning: ModelScope download failed ({e}). Trying HuggingFace...")
        try:
            from huggingface_hub import snapshot_download as hf_download
            # HuggingFace repo mapping fallback
            hf_repo = f"FunAudioLLM/{model_name}" if "CosyVoice" in model_name else repo_id
            hf_download(repo_id=hf_repo, local_dir=save_path)
            print(f"✓ Downloaded {model_name} from HuggingFace to {save_path}")
            return True
        except Exception as hf_e:
            print(f"Error: Failed to download {model_name}: {hf_e}")
            return False

def setup_ttsfrd(target_dir="pretrained_models"):
    print("\n=== Setting up CosyVoice-ttsfrd (Text Normalization Frontend) ===")
    ttsfrd_dir = os.path.join(target_dir, "CosyVoice-ttsfrd")
    
    if not os.path.exists(ttsfrd_dir):
        success = download_model("CosyVoice-ttsfrd", target_dir)
        if not success:
            print("Failed to download CosyVoice-ttsfrd resource.")
            return

    # Extract resource.zip if present
    zip_path = os.path.join(ttsfrd_dir, "resource.zip")
    if os.path.exists(zip_path):
        print("Extracting resource.zip in ttsfrd directory...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(ttsfrd_dir)
        print("✓ Extracted resource.zip")

    # Install wheels if available
    python_ver = f"cp{sys.version_info.major}{sys.version_info.minor}"
    print(f"Detecting python wheel for {python_ver} in {ttsfrd_dir}...")
    
    # Install dependency wheel first
    for f in os.listdir(ttsfrd_dir):
        if f.startswith("ttsfrd_dependency") and f.endswith(".whl"):
            whl_path = os.path.join(ttsfrd_dir, f)
            print(f"Installing {whl_path}...")
            subprocess.run([sys.executable, "-m", "pip", "install", whl_path], check=False)

    # Install matching ttsfrd wheel
    installed_whl = False
    for f in os.listdir(ttsfrd_dir):
        if f.startswith("ttsfrd") and not f.startswith("ttsfrd_dependency") and f.endswith(".whl"):
            if python_ver in f or "any" in f:
                whl_path = os.path.join(ttsfrd_dir, f)
                print(f"Installing {whl_path}...")
                res = subprocess.run([sys.executable, "-m", "pip", "install", whl_path])
                if res.returncode == 0:
                    installed_whl = True
                    print("✓ ttsfrd installed successfully!")
                    break

    if not installed_whl:
        print("Note: No exact wheel matched Python version or install skipped. Fallback WeTextProcessing will be used.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download pre-trained CosyVoice models and setup ttsfrd")
    parser.add_argument("--models", nargs="+", default=["CosyVoice-300M"], 
                        help="Model names to download (CosyVoice-300M, CosyVoice-300M-SFT, CosyVoice-300M-Instruct, CosyVoice2-0.5B, Fun-CosyVoice3-0.5B, all)")
    parser.add_argument("--setup_ttsfrd", action="store_true", help="Download and install ttsfrd text frontend resource")
    parser.add_argument("--target_dir", type=str, default="pretrained_models", help="Directory to store downloaded models")
    args = parser.parse_args()

    models_to_download = args.models
    if "all" in models_to_download:
        models_to_download = ["CosyVoice-300M", "CosyVoice-300M-SFT", "CosyVoice-300M-Instruct", "CosyVoice2-0.5B"]

    print(f"Selected models for download: {models_to_download}")
    for m in models_to_download:
        download_model(m, args.target_dir)

    if args.setup_ttsfrd or "CosyVoice-ttsfrd" in models_to_download:
        setup_ttsfrd(args.target_dir)

    print("\n✓ Model download process complete!")
