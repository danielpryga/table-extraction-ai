#!/bin/sh
# Convert the Playwright demo recording (frontend/test-results/demo/**/video.webm) to docs/demo/demo.gif.
# Needs ffmpeg. Usage: scripts/make_demo_gif.sh
set -eu
root="$(cd "$(dirname "$0")/.." && pwd)"
video="$(find "$root/frontend/test-results/demo" -name '*.webm' | head -n 1)"
[ -n "$video" ] || { echo "no recording found: run 'npm run demo' in frontend/ first" >&2; exit 1; }
mkdir -p "$root/docs/demo"
palette="$(mktemp -d)/palette.png"
filters="fps=8,scale=960:-1:flags=lanczos"
ffmpeg -y -loglevel error -i "$video" -vf "$filters,palettegen=max_colors=96" "$palette"
ffmpeg -y -loglevel error -i "$video" -i "$palette" -lavfi "$filters [x]; [x][1:v] paletteuse=dither=bayer:bayer_scale=4" "$root/docs/demo/demo.gif"
cp "$video" "$root/docs/demo/demo.webm"
ls -la "$root/docs/demo"
