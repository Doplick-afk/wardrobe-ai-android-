# Android VTON model selection — offline and commercial constraints

Checked: 2026-12-20

## Non-negotiable requirements

- Inference runs on the Android phone itself.
- No internet connection is required after install.
- No external API, hosted model, or remote GPU server.
- Commercial use and redistribution of code AND weights must be permitted.
- Human photos and garment photos remain in app-private storage.
- The APK must not claim try-on is ready until a physical-device test passes.

## Candidate comparison

| Candidate | License / commercial status | Mobile suitability | Decision |
|---|---|---|---|
| Mobile-VTON (CVPR 2026) | Public code/model card currently show CC BY-NC-SA 4.0 | Designed for mobile NPU; paper reports 415M parameters and on-device pipeline | Best mobile research reference, but do not ship commercially without a separate written license |
| FASHN VTON 1.5 | Core code and weights Apache-2.0; parser dependency has separate restrictive terms | 972M parameters, about 2 GB weights, published guidance around 8 GB GPU VRAM; not an Android package | Commercially promising reference, but not a proven phone runtime |
| Leffa | Code and model card declare MIT; supporting checkpoints, parsers and training datasets need separate audit | Heavy diffusion stack; upstream demo uses A100-class GPU timing; not a ready Android package | Not selected for mobile deployment |

## Sources

- Mobile-VTON paper/project: https://zhenchenwan.github.io/Mobile-VTON/
- Mobile-VTON Hugging Face model card and license: https://huggingface.co/AndrewChoyCS/Mobile-VTON
- FASHN VTON model card: https://huggingface.co/fashn-ai/fashn-vton-1.5
- FASHN technical overview: https://fashn.ai/research/vton-1-5
- Leffa code: https://github.com/franciszzj/Leffa
- Leffa model card: https://huggingface.co/franciszzj/Leffa

## Engineering conclusion

As of this review, no candidate has been validated as both (a) commercially shippable with all required code, weights and preprocessing components, and (b) efficient and reliable on the target Android phone.

Do not silently substitute Mobile-VTON weights because its mobile design is attractive: the current published license is non-commercial. Do not silently substitute a cloud API because it is easy. Keep the try-on UI explicitly disabled until a lawful on-device model is selected and benchmarked.

## Next technical path

1. Request a commercial license from Mobile-VTON authors, or independently train/reimplement a mobile architecture using commercially cleared data and components.
2. Keep FASHN as a quality reference; attempt Android export only if the MMDiT operator graph can be supported by a tested mobile runtime.
3. Build a minimal native runtime benchmark on the target phone before integrating model weights: supported operators, NPU/CPU delegation, peak RAM, latency, thermal throttling and output quality.
4. Bundle signed/versioned weights and a manifest in the app or provide a one-time user-controlled local import. Once installed, all inference must work in airplane mode.

## Status

- [x] Remote VTON API and server implementation removed from this repository.
- [x] Android offline capability gate added; reports not-ready until model package is validated.
- [x] Fitting-room UI no longer requests server URL, API key, or photo-upload consent.
- [ ] Select commercially cleared mobile model/architecture.
- [ ] Implement real Android inference.
- [ ] Validate on physical device in airplane mode.
