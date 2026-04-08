#!/bin/bash
# Run this once after Homebrew + Python + ffmpeg are installed

echo "Installing Python dependencies for Clip Agent..."
pip3 install -r "$(dirname "$0")/requirements.txt"
echo ""
echo "Setup complete! Usage:"
echo "  python3 ~/clip_agent/clip_agent.py /path/to/your/podcast.mp4"
echo ""
echo "Set your Anthropic API key first:"
echo "  export ANTHROPIC_API_KEY=your_key_here"
echo "  (Add that line to ~/.zprofile to make it permanent)"
