import os
import argparse
import sys
from pydub import AudioSegment
from pydub.silence import split_on_silence
import tqdm

def prepare_dataset(input_wav, output_dir, speaker_name="spk1", whisper_model_name="large-v3", language="ru"):
    os.makedirs(output_dir, exist_ok=True)
    wav_dir = os.path.join(output_dir, "wav")
    os.makedirs(wav_dir, exist_ok=True)

    if not os.path.exists(input_wav):
        print(f"Error: Input audio file {input_wav} does not exist!")
        sys.exit(1)

    print(f"Loading input audio: {input_wav}...")
    audio = AudioSegment.from_wav(input_wav)
    
    # Ensure 16kHz mono (CosyVoice requirement)
    audio = audio.set_frame_rate(16000).set_channels(1)

    print("Splitting audio on silence (min_silence_len=500ms, threshold=-16 dBFS, padding=300ms)...")
    chunks = split_on_silence(
        audio, 
        min_silence_len=500,
        silence_thresh=audio.dBFS - 16,
        keep_silence=300
    )

    print(f"Found {len(chunks)} audio chunks. Filtering by duration...")
    
    # Preferred duration: 3.0s to 10.0s for optimal TTS alignment
    valid_chunks = []
    for chunk in chunks:
        length_sec = len(chunk) / 1000.0
        if 3.0 <= length_sec <= 10.0:
            valid_chunks.append(chunk)
            
    # Fallback duration filter: 2.0s to 12.0s
    if len(valid_chunks) == 0:
        print("Warning: No chunks between 3.0s and 10.0s found. Expanding filter to 2.0s - 12.0s.")
        for chunk in chunks:
            length_sec = len(chunk) / 1000.0
            if 2.0 <= length_sec <= 12.0:
                valid_chunks.append(chunk)

    if len(valid_chunks) == 0:
        print("Warning: Still no chunks found after filtering. Keeping all non-empty chunks.")
        valid_chunks = [c for c in chunks if len(c) >= 1000]

    print(f"Retained {len(valid_chunks)} valid chunks for training dataset.")

    # Import and initialize Faster-Whisper with GPU fallback logic
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        print("Error: faster-whisper package is not installed. Please run: pip install faster-whisper")
        sys.exit(1)

    print(f"Checking availability of Whisper model: '{whisper_model_name}'...")
    
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"
    
    print(f"Initializing Faster-Whisper ({whisper_model_name}) on device={device} (compute_type={compute_type})...")
    try:
        model = WhisperModel(whisper_model_name, device=device, compute_type=compute_type)
        print(f"✓ Successfully loaded Whisper model: {whisper_model_name}")
    except Exception as e:
        print(f"Warning: Failed to load with float16 ({e}). Retrying with float32/int8...")
        compute_type = "float32" if device == "cuda" else "int8"
        model = WhisperModel(whisper_model_name, device=device, compute_type=compute_type)
        print(f"✓ Loaded Whisper model ({whisper_model_name}) with compute_type={compute_type}")

    wav_scp_lines = []
    text_lines = []
    utt2spk_lines = []
    
    print(f"Processing and transcribing {len(valid_chunks)} chunks (language={language})...")
    for i, chunk in enumerate(tqdm.tqdm(valid_chunks)):
        chunk_id = f"{speaker_name}_{i:04d}"
        chunk_path = os.path.join(wav_dir, f"{chunk_id}.wav")
        chunk.export(chunk_path, format="wav")
        
        # Transcribe audio segment
        segments, info = model.transcribe(chunk_path, language=language, beam_size=5)
        raw_text = " ".join([segment.text for segment in segments]).strip()
        
        # Clean text from newlines and redundant spaces
        clean_text = " ".join(raw_text.split())

        # Form Kaldi entry if non-empty text
        if clean_text:
            abs_chunk_path = os.path.abspath(chunk_path)
            wav_scp_lines.append(f"{chunk_id} {abs_chunk_path}\n")
            text_lines.append(f"{chunk_id} {clean_text}\n")
            utt2spk_lines.append(f"{chunk_id} {speaker_name}\n")

    if len(text_lines) == 0:
        print("Error: No audio chunks produced valid transcriptions!")
        sys.exit(1)

    # Write Kaldi files
    with open(os.path.join(output_dir, "wav.scp"), "w", encoding="utf-8") as f:
        f.writelines(wav_scp_lines)
        
    with open(os.path.join(output_dir, "text"), "w", encoding="utf-8") as f:
        f.writelines(text_lines)
        
    with open(os.path.join(output_dir, "utt2spk"), "w", encoding="utf-8") as f:
        f.writelines(utt2spk_lines)
        
    with open(os.path.join(output_dir, "spk2utt"), "w", encoding="utf-8") as f:
        utt_list = " ".join([line.split()[0] for line in utt2spk_lines])
        f.write(f"{speaker_name} {utt_list}\n")
        
    print(f"\n✓ Dataset preparation complete! Output saved to: {output_dir}")
    print(f"Generated {len(text_lines)} audio-text pairs in Kaldi format (wav.scp, text, utt2spk, spk2utt).")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare dataset for CosyVoice SFT with Whisper large-v3")
    parser.add_argument("--input_wav", type=str, required=True, help="Path to input wav file")
    parser.add_argument("--output_dir", type=str, required=True, help="Path to output Kaldi format directory")
    parser.add_argument("--speaker_name", type=str, default="spk1", help="Name of the speaker")
    parser.add_argument("--whisper_model", type=str, default="large-v3", help="Whisper model size (default: large-v3)")
    parser.add_argument("--language", type=str, default="ru", help="Audio language (default: ru)")
    args = parser.parse_args()
    
    prepare_dataset(
        input_wav=args.input_wav,
        output_dir=args.output_dir,
        speaker_name=args.speaker_name,
        whisper_model_name=args.whisper_model,
        language=args.language
    )
