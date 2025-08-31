# Training DiffRhythm on Your Own Music

This guide explains how to train DiffRhythm on your own music dataset.

## Prerequisites

1. **Hardware Requirements**
   - GPU with at least 16GB VRAM (24GB+ recommended for larger batch sizes)
   - 100GB+ free disk space for preprocessed data
   - Multi-core CPU for data preprocessing

2. **Software Requirements**
   - Python 3.10+
   - CUDA-compatible GPU drivers
   - espeak-ng installed (see main README)

## Step 1: Prepare Your Music Data

### Audio Files
- Supported formats: MP3, WAV, FLAC
- Recommended: 44.1kHz sample rate (will be resampled if different)
- Any duration (will be chunked during training)

### Lyrics (Optional but Recommended)
- LRC format (synchronized lyrics)
- UTF-8 encoding
- Example LRC format:
```
[00:12.34]First line of lyrics
[00:18.50]Second line of lyrics
[00:25.00]Third line of lyrics
```

You can:
- Use the [HuggingFace tool](https://huggingface.co/spaces/ASLP-lab/DiffRhythm) to generate LRC files
- Create LRC files manually using tools like [LRC Maker](https://lrcmaker.com/)
- Train without lyrics for instrumental music

### Directory Structure
Organize your data as follows:
```
your_music_data/
├── audio/
│   ├── song1.mp3
│   ├── song2.wav
│   └── song3.flac
└── lyrics/
    ├── song1.lrc
    ├── song2.lrc
    └── song3.lrc
```

## Step 2: Preprocess Your Data

I've created a preprocessing script that converts your music into the required format:

```bash
# Basic usage - audio only (for instrumental music)
python preprocess_data.py --audio-dir your_music_data/audio/

# With lyrics
python preprocess_data.py \
    --audio-dir your_music_data/audio/ \
    --lrc-dir your_music_data/lyrics/ \
    --output-dir dataset_custom

# Use CPU if GPU memory is limited
python preprocess_data.py \
    --audio-dir your_music_data/audio/ \
    --lrc-dir your_music_data/lyrics/ \
    --device cpu
```

This will create:
```
dataset_custom/
├── latent/     # VAE-encoded audio representations
├── style/      # MuQ-MuLan style embeddings
├── lrc/        # Tokenized lyrics with timing
└── train.scp   # Training index file
```

**Note**: Preprocessing may take several hours depending on your dataset size. Each song takes ~30-60 seconds to process.

## Step 3: Configure Training

### 3.1 Modify Training Configuration

Edit `config/default.ini` or create a new config:

```ini
# Recommended settings for custom training
batch_size = 4  # Reduce if GPU memory is limited
max_frames = 2048  # ~95 seconds of audio
min_frames = 512   # ~24 seconds minimum

# Dropout probabilities for conditioning
audio_drop_prob = 0.3
style_drop_prob = 0.2
lrc_drop_prob = 0.2  # Set to 1.0 for instrumental music

# Training parameters
learning_rate = 7.5e-5
epochs = 100  # Adjust based on dataset size
num_warmup_updates = 1000

# Checkpointing
save_per_updates = 5000
checkpoint_every = 10000

# Your custom dataset path
file_path = "dataset_custom/train.scp"
```

### 3.2 Update Training Script

Modify `scripts/train.sh` to point to your dataset:

```bash
export PYTHONPATH=$PYTHONPATH:$PWD

accelerate launch --config-file config/accelerate_config.yaml \
    train/train.py \
    --model-config config/diffrhythm-1b.json \
    --batch-size 4 \
    --max-frames 2048 \
    --min-frames 512 \
    --cond-drop-prob 0.2 \
    --style-drop-prob 0.2 \
    --lrc-drop-prob 0.2 \
    --audio-drop-prob 0.3 \
    --epochs 100 \
    --exp-name my_custom_diffrhythm \
    --file-path "dataset_custom/train.scp"
```

## Step 4: Start Training

### 4.1 Initialize from Pretrained Model (Recommended)

Download the pretrained model to start from:
```bash
# This will be done automatically when you start training
# The model will be cached in ./pretrained/
```

### 4.2 Launch Training

```bash
# Make sure you're in the conda environment
conda activate diffrhythm

# Start training
bash scripts/train.sh
```

### 4.3 Monitor Training

Training logs will show:
- Loss values (should decrease over time)
- Learning rate
- Steps/second

Checkpoints are saved to: `ckpts/my_custom_diffrhythm/`

## Step 5: Resume Training (if interrupted)

To resume from a checkpoint:

```bash
# Edit train/train.py to add checkpoint path
# Or pass it as an argument
python train/train.py \
    --ckpt-path ckpts/my_custom_diffrhythm/model_50000.pt \
    ... # other arguments
```

## Training Tips

### Dataset Size
- Minimum recommended: 50-100 songs
- Ideal: 500+ songs for good generalization
- More diverse styles = better style transfer

### Memory Optimization
If you run out of GPU memory:
1. Reduce `batch_size` (minimum 1)
2. Enable gradient checkpointing: `--grad-ckpt 1`
3. Reduce `max_frames` to 1024 (47 seconds)
4. Use gradient accumulation: `--grad-accumulation-steps 4`

### Training Time Estimates
- 100 songs: ~1-2 days on single GPU
- 1000 songs: ~1-2 weeks on single GPU
- Can use multiple GPUs with accelerate

### Quality Monitoring
- Listen to generated samples periodically
- Loss < 0.5 usually indicates good convergence
- Style preservation improves after 50k+ steps

## Step 6: Generate Music with Your Model

After training, use your checkpoint for inference:

```bash
# Modify inference scripts to use your checkpoint
python infer/infer.py \
    --model-ckpt ckpts/my_custom_diffrhythm/model_best.pt \
    --lrc-path "path/to/lyrics.lrc" \
    --ref-audio-path "path/to/reference.mp3" \
    --output-dir "output/"
```

## Troubleshooting

### Common Issues

1. **"CUDA out of memory"**
   - Reduce batch_size
   - Enable --chunked for inference
   - Use gradient accumulation

2. **"No module named 'phonemizer'"**
   - Install espeak-ng first
   - Then: `pip install phonemizer`

3. **Slow preprocessing**
   - Use --device cpu if GPU is causing issues
   - Process in batches

4. **Poor generation quality**
   - Train for more epochs
   - Check dataset quality
   - Ensure diverse training data

### Data Quality Checklist
- [ ] Audio files are not corrupted
- [ ] LRC timing matches audio accurately
- [ ] At least 10 seconds per audio file
- [ ] Consistent audio quality across dataset

## Advanced Training Options

### Fine-tuning for Specific Styles
```bash
# Use higher learning rate for faster adaptation
--learning-rate 1e-4 \
--epochs 50
```

### Training from Scratch
```bash
# Remove pretrained loading
# Set higher epochs
--epochs 1000 \
--learning-rate 1e-4
```

### Multi-GPU Training
```bash
# Configure accelerate
accelerate config

# Launch with multiple GPUs
accelerate launch --multi_gpu train/train.py ...
```

For more details, check the training code in `train/train.py` and model architecture in `model/`. 