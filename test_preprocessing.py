#!/usr/bin/env python3
"""
Test script to verify preprocessing setup and process a single audio file.
Use this to test your installation before processing your entire dataset.
"""

import os
import sys
import torch
import torchaudio
from pathlib import Path

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def test_imports():
    """Test if all required imports work"""
    print("Testing imports...")
    try:
        from infer.infer_utils import prepare_audio, normalize_audio, encode_audio, get_style_prompt, vae_sample
        print("✓ infer_utils imports successful")
    except Exception as e:
        print(f"✗ Error importing infer_utils: {e}")
        return False
        
    try:
        from muq import MuQMuLan
        print("✓ MuQ-MuLan import successful")
    except Exception as e:
        print(f"✗ Error importing MuQ-MuLan: {e}")
        return False
        
    try:
        from g2p.g2p_generation import chn_eng_g2p
        print("✓ g2p import successful")
    except Exception as e:
        print(f"✗ Error importing g2p: {e}")
        return False
        
    try:
        import phonemizer
        print("✓ phonemizer import successful")
    except Exception as e:
        print(f"✗ Error importing phonemizer: {e}")
        print("  Make sure espeak-ng is installed and phonemizer is installed")
        return False
        
    return True


def test_single_file(audio_path, lrc_path=None):
    """Test preprocessing on a single file"""
    from preprocess_data import load_models, process_audio_file, parse_lrc_file
    from g2p.g2p_generation import chn_eng_g2p
    
    print(f"\nTesting preprocessing on: {audio_path}")
    
    # Check device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create temp output dir
    output_dir = "test_output"
    os.makedirs(os.path.join(output_dir, "latent"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "style"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "lrc"), exist_ok=True)
    
    try:
        # Load models
        print("\nLoading models (this may take a few minutes on first run)...")
        vae, muq, phone2id = load_models(device)
        print("✓ Models loaded successfully")
        
        # Test LRC parsing if provided
        if lrc_path and os.path.exists(lrc_path):
            print(f"\nTesting LRC parsing: {lrc_path}")
            lyrics = parse_lrc_file(lrc_path)
            print(f"✓ Parsed {len(lyrics)} lines from LRC file")
            if lyrics:
                print(f"  First line: {lyrics[0][0]:.2f}s - {lyrics[0][1]}")
        
        # Process audio
        print("\nProcessing audio file...")
        tokenizer_fn = chn_eng_g2p
        utt_id, lrc_token_path, latent_path, style_path = process_audio_file(
            audio_path, lrc_path, output_dir, 
            vae, muq, phone2id, tokenizer_fn, device
        )
        
        # Verify outputs
        print("\nVerifying outputs:")
        
        # Check latent
        latent = torch.load(latent_path, map_location='cpu')
        print(f"✓ Latent shape: {latent.shape} (should be [128, time_frames])")
        
        # Check style
        style = torch.load(style_path, map_location='cpu')
        print(f"✓ Style embedding shape: {style.shape} (should be [1, 512])")
        
        # Check lyrics
        lrc_data = torch.load(lrc_token_path, map_location='cpu')
        print(f"✓ Lyrics data: {len(lrc_data['time'])} timestamped lines")
        
        print("\n✅ Preprocessing test successful!")
        print(f"Output files saved in: {output_dir}/")
        
        return True
        
    except Exception as e:
        print(f"\n❌ Error during preprocessing: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Test DiffRhythm preprocessing setup")
    parser.add_argument("--audio", type=str, help="Path to test audio file")
    parser.add_argument("--lrc", type=str, help="Path to test LRC file (optional)")
    args = parser.parse_args()
    
    print("=" * 50)
    print("DiffRhythm Preprocessing Test")
    print("=" * 50)
    
    # Test imports first
    if not test_imports():
        print("\n❌ Import test failed. Please check your installation.")
        return
    
    print("\n✅ All imports successful!")
    
    # If audio file provided, test preprocessing
    if args.audio:
        if not os.path.exists(args.audio):
            print(f"\n❌ Audio file not found: {args.audio}")
            return
            
        success = test_single_file(args.audio, args.lrc)
        if success:
            print("\n🎉 Everything is working! You can now preprocess your full dataset.")
            print("\nRun: python preprocess_data.py --help")
    else:
        print("\n✅ Import test passed!")
        print("\nTo test preprocessing on a file:")
        print("  python test_preprocessing.py --audio path/to/audio.mp3")
        print("  python test_preprocessing.py --audio path/to/audio.mp3 --lrc path/to/lyrics.lrc")


if __name__ == "__main__":
    main() 