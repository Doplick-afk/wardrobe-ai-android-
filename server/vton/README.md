# WARDROBE AI — FASHN VTON inference service

This service wraps FASHN VTON v1.5 for remote GPU inference. It is not an Android on-device model.

## License-safe integration profile

- FASHN VTON v1.5 source and weights: Apache-2.0; preserve upstream notices and mark modifications.
- DWPose and YOLOX: Apache-2.0.
- The FASHN Human Parser package/checkpoint is intentionally excluded because its model inherits NVIDIA's SegFormer source-code license, which is not cleared for commercial deployment.
- To avoid that dependency, this service only accepts **segmentation-free person input + flat-lay garment input**. The API forces both settings. Model-worn catalog photos are not supported by this parser-free integration.
- A small compatibility shim supplies only public label constants imported by upstream code; it does not contain model weights or execute a parser.
- The upstream pipeline is patched at container build time. Modified upstream files carry WARDROBE AI modification comments.

This is an engineering interpretation of the published licenses, not legal advice. Audit the full dependency and model-weight chain before commercial launch.

## Build and run

Requires an NVIDIA GPU with CUDA support and enough VRAM for FASHN v1.5 (the model card reports about 8 GB for inference).

```bash
docker build -f server/vton/Dockerfile -t wardrobe-vton .
docker run --gpus all -p 8080:8080 \
  -e WARDROBE_VTON_API_KEY='replace-with-a-long-random-secret' \
  wardrobe-vton
```

The image build downloads roughly 2 GB of try-on weights plus pose models. Do not commit weights or API keys to Git.

## API

`GET /health` reports readiness.

`POST /v1/try-on` multipart fields:
- `person`: user's full-body photo.
- `garment`: isolated flat-lay garment image (not a person wearing it).
- `category`: `tops`, `bottoms`, or `one-pieces`.
- Header `X-API-Key`: service secret.

Returns a PNG. Input images are decoded in memory; this service does not persist them. Use HTTPS, access controls, short request timeouts, rate limits, and an explicit consent/privacy notice in production.

## Current limitations

- No cloud GPU provider is provisioned by this repository.
- No trained WARDROBE AI fine-tune or custom checkpoint exists yet.
- This is a remote inference backend, not offline Android inference.
- Published model output is 576×864; published inference guidance is about 8 GB VRAM and a dedicated GPU.
- The model may leave traces of original clothing during difficult garment transitions. Evaluate before presenting results as reliable.
