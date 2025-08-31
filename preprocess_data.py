#!/usr/bin/env python3
"""
Preprocess audio data for DiffRhythm training.
This script converts your music files into the required format:
- Latent representations using VAE
- Style embeddings using MuQ-MuLan  
- Lyrics with timing information
"""

import os
import torch
import torchaudio
import json
import argparse
from pathlib import Path
from tqdm import tqdm
from huggingface_hub import hf_hub_download

# Import utilities from the project
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from infer.infer_utils import (
    prepare_audio, normalize_audio, encode_audio, 
    get_style_prompt, vae_sample
)
from muq import MuQMuLan
from g2p.g2p_generation import chn_eng_g2p


def load_models(device):
    """Load VAE and MuQ-MuLan models"""
    print("Loading models...")
    
    # Load VAE
    vae_ckpt_path = hf_hub_download(
        repo_id="ASLP-lab/DiffRhythm-vae",
        filename="vae_model.pt",
        cache_dir="./pretrained",
    )
    vae = torch.jit.load(vae_ckpt_path, map_location="cpu").to(device)
    
    # Load MuQ-MuLan
    muq = MuQMuLan.from_pretrained("OpenMuQ/MuQ-MuLan-large", cache_dir="./pretrained")
    muq = muq.to(device).eval()
    
    # Load tokenizer
    with open("./g2p/g2p/vocab.json", "r", encoding='utf-8') as file:
        phone2id = json.load(file)["vocab"]
    
    print("Models loaded successfully!")
    return vae, muq, phone2id


def parse_lrc_file(lrc_path):
    """Parse LRC file to extract lyrics with timing"""
    lyrics_with_time = []
    
    with open(lrc_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
                
            # Parse LRC format: [mm:ss.xx]lyrics
            if line.startswith('[') and ']' in line:
                time_part = line[1:line.index(']')]
                lyrics_part = line[line.index(']')+1:].strip()
                
                # Convert time to seconds
                try:
                    parts = time_part.split(':')
                    minutes = int(parts[0])
                    seconds = float(parts[1])
                    total_seconds = minutes * 60 + seconds
                    
                    if lyrics_part:  # Only add non-empty lyrics
                        lyrics_with_time.append((total_seconds, lyrics_part))
                except:
                    print(f"Warning: Could not parse time from line: {line}")
                    
    return lyrics_with_time


def process_lyrics(lyrics_with_time, tokenizer_fn, phone2id):
    """Convert lyrics to token format"""
    processed_lyrics = []
    
    for time, text in lyrics_with_time:
        # Use the g2p tokenizer
        phone, tokens = tokenizer_fn(text)
        # Adjust token indices (1-indexed)
        tokens = [x + 1 for x in tokens]
        processed_lyrics.append((time, tokens))
        
    return processed_lyrics


def process_audio_file(audio_path, lrc_path, output_dir, vae, muq, phone2id, tokenizer_fn, device):
    """Process a single audio file"""
    
    # Create output paths
    audio_id = Path(audio_path).stem
    latent_path = os.path.join(output_dir, "latent", f"{audio_id}.pt")
    style_path = os.path.join(output_dir, "style", f"{audio_id}.pt")
    lrc_token_path = os.path.join(output_dir, "lrc", f"{audio_id}.pt")
    
    # Skip if already processed
    if os.path.exists(latent_path) and os.path.exists(style_path) and os.path.exists(lrc_token_path):
        print(f"Skipping {audio_id} - already processed")
        return audio_id, lrc_token_path, latent_path, style_path
    
    print(f"\nProcessing: {audio_id}")
    
    # Load and prepare audio
    audio, sr = torchaudio.load(audio_path)
    audio = prepare_audio(
        audio, 
        in_sr=sr, 
        target_sr=44100,  # DiffRhythm uses 44.1kHz
        target_length=None,
        target_channels=2,  # Stereo
        device=device
    )
    audio = normalize_audio(audio, target_dbfs=-6)
    
    # 1. Encode audio to latent representation
    print("  - Encoding audio to latent...")
    with torch.no_grad():
        latent = encode_audio(audio, vae, chunked=True)
        mean, scale = latent.chunk(2, dim=1)
        latent_sample, _ = vae_sample(mean, scale)
    
    # Save latent
    torch.save(latent_sample, latent_path)
    
    # 2. Extract style embedding
    print("  - Extracting style embedding...")
    style_prompt = get_style_prompt(muq, wav_path=audio_path)
    
    # Save style embedding
    torch.save(style_prompt, style_path)
    
    # 3. Process lyrics if LRC file exists
    if lrc_path and os.path.exists(lrc_path):
        print("  - Processing lyrics...")
        lyrics_with_time = parse_lrc_file(lrc_path)
        processed_lyrics = process_lyrics(lyrics_with_time, tokenizer_fn, phone2id)
        
        # Extract times and tokens
        times = [t for t, _ in processed_lyrics]
        tokens = [tok for _, tok in processed_lyrics]
        
        lrc_data = {
            'time': times,
            'lrc': tokens
        }
    else:
        print("  - No lyrics file found, creating empty lyrics...")
        lrc_data = {
            'time': [],
            'lrc': []
        }
    
    # Save lyrics data
    torch.save(lrc_data, lrc_token_path)
    
    print(f"  ✓ Completed processing {audio_id}")
    
    return audio_id, lrc_token_path, latent_path, style_path


def main():
    parser = argparse.ArgumentParser(description="Preprocess audio data for DiffRhythm training")
    parser.add_argument("--audio-dir", type=str, required=True, 
                        help="Directory containing audio files (mp3, wav, flac)")
    parser.add_argument("--lrc-dir", type=str, default=None,
                        help="Directory containing LRC files (optional)")
    parser.add_argument("--output-dir", type=str, default="dataset",
                        help="Output directory for processed data")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Device to use for processing")
    args = parser.parse_args()
    
    # Create output directories
    os.makedirs(os.path.join(args.output_dir, "latent"), exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, "style"), exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, "lrc"), exist_ok=True)
    
    # Load models
    device = torch.device(args.device)
    vae, muq, phone2id = load_models(device)
    
    # Initialize tokenizer
    tokenizer_fn = chn_eng_g2p
    
    # Find all audio files
    audio_extensions = ['.mp3', '.wav', '.flac']
    audio_files = []
    for ext in audio_extensions:
        audio_files.extend(Path(args.audio_dir).glob(f"*{ext}"))
    
    print(f"Found {len(audio_files)} audio files")
    
    # Process each audio file
    train_entries = []
    
    for audio_path in tqdm(audio_files, desc="Processing audio files"):
        audio_id = audio_path.stem
        
        # Look for corresponding LRC file
        lrc_path = None
        if args.lrc_dir:
            lrc_file = Path(args.lrc_dir) / f"{audio_id}.lrc"
            if lrc_file.exists():
                lrc_path = str(lrc_file)
        
        try:
            utt_id, lrc_token_path, latent_path, style_path = process_audio_file(
                str(audio_path), lrc_path, args.output_dir, 
                vae, muq, phone2id, tokenizer_fn, device
            )
            
            # Add to training list
            train_entries.append(f"{utt_id}|{lrc_token_path}|{latent_path}|{style_path}")
            
        except Exception as e:
            print(f"Error processing {audio_path}: {e}")
            continue
    
    # Write train.scp file
    train_scp_path = os.path.join(args.output_dir, "train.scp")
    with open(train_scp_path, 'w') as f:
        for entry in train_entries:
            f.write(entry + '\n')
    
    print(f"\nPreprocessing complete!")
    print(f"Processed {len(train_entries)} files")
    print(f"Training index saved to: {train_scp_path}")


if __name__ == "__main__":
    main() 