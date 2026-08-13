import os
import sys
import argparse
import torchaudio

# Add CosyVoice and Matcha-TTS to Python path
sys.path.append('CosyVoice')
sys.path.append('CosyVoice/third_party/Matcha-TTS')

def test_generation(model_dir, text, speaker_name, prompt_wav=None, prompt_text=None, output_dir="output"):
    os.makedirs(output_dir, exist_ok=True)
    
    if not os.path.exists(model_dir):
        print(f"Error: Model directory '{model_dir}' does not exist!")
        print("Please check if training is complete and exp/cosyvoice/exported/ is generated.")
        sys.exit(1)

    print(f"Loading CosyVoice model from: {model_dir}...")
    try:
        from cosyvoice.cli.cosyvoice import AutoModel
        from cosyvoice.utils.file_utils import load_wav
    except ImportError as e:
        print(f"Error importing CosyVoice: {e}")
        print("Ensure you cloned CosyVoice repository in current working directory.")
        sys.exit(1)

    cosyvoice = AutoModel(model_dir=model_dir)
    print("✓ Model loaded successfully!")

    print(f"\nGenerating speech for text: '{text}'...")
    
    if prompt_wav and os.path.exists(prompt_wav):
        print(f"Using Zero-Shot mode with prompt audio: {prompt_wav}...")
        output = cosyvoice.inference_zero_shot(text, prompt_text or "", prompt_wav)
    else:
        print(f"Using SFT mode with speaker: '{speaker_name}'...")
        output = cosyvoice.inference_sft(text, speaker_name)

    saved_files = []
    for i, res in enumerate(output):
        out_path = os.path.join(output_dir, f"sft_result_{i+1}.wav")
        torchaudio.save(out_path, res['tts_speech'], cosyvoice.sample_rate)
        saved_files.append(out_path)
        print(f"✓ Saved audio: {out_path} (Sample rate: {cosyvoice.sample_rate}Hz)")

    print(f"\n🎉 Voice generation complete! Generated {len(saved_files)} audio file(s) in '{output_dir}/'")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test voice generation with fine-tuned CosyVoice model")
    parser.add_argument("--model_dir", type=str, default="exp/cosyvoice/exported", help="Path to exported model directory")
    parser.add_argument("--text", type=str, default="Привет! Это тестовая генерация голоса с помощью обученной модели.", help="Text to synthesize")
    parser.add_argument("--speaker_name", type=str, default="spk1", help="Speaker ID for SFT mode")
    parser.add_argument("--prompt_wav", type=str, default=None, help="Optional prompt wav for zero-shot cloning")
    parser.add_argument("--prompt_text", type=str, default=None, help="Optional prompt text for zero-shot cloning")
    parser.add_argument("--output_dir", type=str, default="output", help="Directory to save generated audio")
    args = parser.parse_args()

    test_generation(
        model_dir=args.model_dir,
        text=args.text,
        speaker_name=args.speaker_name,
        prompt_wav=args.prompt_wav,
        prompt_text=args.prompt_text,
        output_dir=args.output_dir
    )
