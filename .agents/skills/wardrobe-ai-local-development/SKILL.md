---
name: wardrobe-ai-local-development
description: Build, validate, and prepare WARDROBE AI Android releases with fully offline on-device virtual try-on. Use whenever continuing this project, choosing models, changing Android inference, training/exporting models, or preparing a test APK.
---

# WARDROBE AI — Local-first delivery skill

## Mission

Deliver an Android application the user can install and personally test. The defining requirement is **fully local, offline virtual try-on on the Android phone**. Do not silently substitute cloud inference, Colab runtime inference, a paid API, or a remote GPU server. Training may use external compute only when necessary and explicitly separated from runtime; the installed app must perform inference on-device without a network connection.

## Work autonomously

- Make reasonable technical and product decisions independently. Do not interrupt the user for routine choices, progress updates, debugging, package versions, or implementation details.
- Inspect the repository and current branch before editing. Reuse existing work; avoid needless notebook/version churn.
- Work through implementation, builds, automated tests, emulator checks, artifact generation, and validation before asking the user to test.
- Ask the user only when a genuinely unavoidable user-side action or a material product decision blocks progress (for example, access to a physical device for a test that cannot be simulated).
- Never claim background work continues after the response. Never claim a build, inference, benchmark, or device test succeeded unless its result was actually observed.
- Report blockers plainly and request only the single action that is truly necessary.

## Product and architecture constraints

- Primary target: Android phone, offline, on-device inference.
- No mandatory server, cloud API, Colab runtime, or recurring inference fee.
- Prefer Android-supported runtimes such as ONNX Runtime Mobile or LiteRT/TFLite, depending on measured operator and hardware support.
- Evaluate the complete pipeline, not just the generator: person parsing/segmentation, pose or geometry guidance where needed, garment preprocessing, try-on generation, compositing/postprocessing, memory, latency, thermal load, and APK size.
- Optimize for realistic outputs while preserving the person's identity, pose, body proportions, garment shape, prints, logos, and fabric details.
- Quantization, distillation, pruning, lower resolution, and staged inference are options only after measuring their effect on visual quality.
- A model is not suitable merely because its paper reports mobile speed. Verify weights, license, model dependencies, preprocessing, runtime operators, memory, latency, and visual quality.
- Check licenses for code, checkpoints, base models, preprocessors, and datasets separately. Non-commercial or unclear rights are not approved for a commercial app without written permission.
- Do not use a model's demo screenshot or reported metrics as proof of WARDROBE AI quality.

## Current repository facts to preserve

- The Android app is a Capacitor/WebView wrapper with local wardrobe data and local photo storage.
- On-device garment category detection exists via an ONNX fashion model, but its decoder/preprocessing still needs real-device validation.
- Virtual try-on generation is currently not implemented in the app; the fitting room must not display a fabricated/synthetic placeholder as a real result.
- The previous original conditional diffusion prototype is not a validated production VTON model. Its training/inference schedule and Android ONNX interface were not yet proven compatible. Do not present it as complete or spend more time merely increasing epochs without fixing the architecture and evaluation.
- The Leffa Colab attempt was blocked by exhausted GPU allocation / missing NVIDIA driver. Do not keep changing CUDA packages or producing new notebooks when no GPU is allocated.
- Mobile-VTON (CVPR 2026) was inspected as a research reference, but its code/checkpoints declare CC BY-NC-SA 4.0 and are not cleared for commercial use without separate written permission. Do not integrate those weights as if commercially approved.
- FASHN VTON 1.5 may be a research candidate, but it is a server-class model unless a practical mobile conversion is demonstrated; do not assume Android compatibility.

## Required delivery workflow

1. **Audit:** inspect current branch, README, app/native bridge, model assets, build workflows, licenses, and existing tests. Identify the actual end-to-end gap.
2. **Choose:** shortlist only candidates with accessible pretrained weights, compatible commercial rights (or clearly mark permission required), and a plausible on-device execution path. Prefer small, mobile-designed models.
3. **Prototype:** implement one coherent end-to-end path. Keep preprocessing, tensor names/shapes, normalization, model outputs, and postprocessing documented and versioned together.
4. **Validate locally:** add deterministic smoke tests, tensor-contract tests, model-load tests, and representative image tests. Test failure paths and low-memory behavior.
5. **Measure:** record APK/model size, peak RAM, inference latency, output resolution, device/runtime used, and whether the test was on emulator or physical phone. Never conflate these.
6. **Visual QA:** evaluate diverse real photos and garment types. Inspect output for blur, identity drift, body distortion, garment leakage, incorrect occlusion, missing limbs, and lost garment details. Compare against input and a documented baseline.
7. **Android integration:** wire the real native inference into the fitting-room UI. Make offline behavior explicit; do not leave a cloud fallback. Show progress, errors, and generated output honestly.
8. **Release gate:** run clean CI build, unit/instrumentation tests, emulator install/launch, model asset integrity checks, offline-mode test, and available end-to-end image test. Confirm APK artifact exists and can be retrieved.
9. **Handoff:** only when the app is genuinely ready for meaningful user testing, provide the APK/artifact link, exact install steps, tested capabilities, known limitations, and what specifically needs user validation.

## Stop conditions

Do not ask the user to test a placeholder, a build that cannot launch, or a try-on pipeline that does not generate an actual image. Do not call a project "ready" while the core offline try-on feature is absent. If physical-device validation is the only remaining gate, finish all other work first, then ask for one concise device-side check.

## Communication

Be concise, factual, and action-oriented. State what was actually changed and tested, what failed, and the next concrete blocker. Avoid repeated progress narration and avoid making the user perform routine engineering work.
