#!/usr/bin/env bash
# Third-party files that SoLO builds on, downloaded from the locations published by the
# PULSE authors (https://github.com/ZhengyiLuo/PULSE). They are not redistributed here.
set -euo pipefail
mkdir -p sample_data output/HumanoidIm/pulse_vae_iclr

# AMASS-derived files read by the simulation environment: body shapes and the motion file
gdown https://drive.google.com/uc?id=1bLp4SNIZROMB7Sxgt0Mh4-4BLOPGV9_U -O sample_data/
gdown https://drive.google.com/uc?id=1arpCsue3Knqttj75Nt9Mwo32TKC4TYDx -O sample_data/
gdown https://drive.google.com/uc?id=1BDUJ3nlub9tv1fF0UMANVUryJo1h5-lo -O sample_data/
# Frozen PULSE latent decoder
gdown https://drive.google.com/uc?id=1ztyljPCzeRwQEJqtlME90gZwMXLhGTOQ -O output/HumanoidIm/pulse_vae_iclr/
