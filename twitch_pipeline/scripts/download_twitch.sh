#!/usr/bin/env bash
set -euo pipefail
mkdir -p data/raw
curl -L https://snap.stanford.edu/data/twitch.zip -o data/raw/twitch.zip
unzip -o data/raw/twitch.zip -d data/raw/twitch
