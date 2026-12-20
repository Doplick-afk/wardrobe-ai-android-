FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/opt/wardrobe-shims:/opt/fashn-vton/src \
    FASHN_WEIGHTS_DIR=/opt/weights \
    FASHN_DEVICE=cuda

WORKDIR /opt
RUN apt-get update && apt-get install -y --no-install-recommends git libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*

# Pin the upstream source revision so the patch is reproducible.
RUN git clone https://github.com/fashn-AI/fashn-vton-1.5.git /opt/fashn-vton \
    && cd /opt/fashn-vton \
    && git checkout 194a30deb69ebf9acc445a13a8695a0d85aa16ea

COPY server/vton/requirements.txt /opt/requirements.txt
RUN pip install -r /opt/requirements.txt
# Install FASHN's Apache-2.0 package without its non-commercial parser dependency.
RUN pip install --no-deps -e /opt/fashn-vton

COPY server/vton/fashn_parser_compat /opt/wardrobe-shims/fashn_human_parser
COPY server/vton/patch_fashn_runtime.py /opt/patch_fashn_runtime.py
RUN python /opt/patch_fashn_runtime.py

# Download only the FASHN try-on weights and DWPose/YOLOX ONNX files.
RUN mkdir -p /opt/weights \
    && python /opt/fashn-vton/scripts/download_weights.py --weights-dir /opt/weights

COPY server/vton/app.py /opt/wardrobe_vton_app.py
EXPOSE 8080
CMD ["uvicorn", "wardrobe_vton_app:app", "--app-dir", "/opt", "--host", "0.0.0.0", "--port", "8080"]
