#!/usr/bin/env bash
set -euo pipefail
mkdir -p training/downloads
curl -L --fail --retry 3 "https://s3.amazonaws.com/ifashionist-dataset/images/train2020.zip" -o training/downloads/train2020.zip
curl -L --fail --retry 3 "https://s3.amazonaws.com/ifashionist-dataset/annotations/instances_attributes_train2020.json" -o training/downloads/instances_attributes_train2020.json
python training/prepare_fashionpedia.py --images-zip training/downloads/train2020.zip --annotations training/downloads/instances_attributes_train2020.json --output training/data
