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

## Parallel research while builds and tests run

- Never spend build, emulator, training, or test wait time idle. While a CI job is running, independently investigate a different useful part of the project: alternative VTON architectures, mobile runtimes, quantization/distillation, preprocessing, data rights, model/checkpoint provenance, and deployment constraints.
- Prefer evidence from primary sources (official repositories, model cards, papers, license files, benchmark methodology). Verify the actual model/checkpoint and every required pipeline dependency separately; do not infer commercial rights from the main repository license alone.
- For every candidate, record: model/checkpoint license, dataset and dependency licenses, parameter/weight size, actual tested device and runtime, memory, latency, output resolution, supported garment categories, and known visual limitations. Clearly distinguish paper claims, third-party reports, desktop GPU results, emulator results, and physical-phone measurements.
- Reject or clearly quarantine non-commercial / unclear-license candidates for a commercial product unless separate written permission is obtained. A small checkpoint or high FPS on a desktop GPU is not proof of Android suitability.
- Keep a concise research log and update this skill or project quality documentation with actionable conclusions and the next experiment. Do not start redundant training or repeat failed setup attempts without a new technical reason.
- Protect active validation: avoid pushing commits to a branch that has a running workflow with cancel-in-progress concurrency. Stage documentation changes on a separate branch or wait until the active build/emulator run completes, then integrate them.
- Continue to be accurate about what is running and what has passed. A successful APK build is not equivalent to a successful emulator launch, real-device test, or acceptable virtual try-on quality.

## Research findings added 2026-12-22

- Mobile-VTON (CVPR 2026) reports fully offline inference on a Xiaomi 17 Pro Max / Snapdragon 8 Gen 5 in airplane mode, around 80 seconds for a 1024x768 result with INT8 on the NPU. Its code/checkpoints are CC BY-NC-SA 4.0, so it is a research reference, not cleared for commercial integration without separate permission.
- DM-VTON reports 37 MB and 40 FPS on an NVIDIA Tesla T4, not on a phone. The inspected repository LICENSE is CC BY-NC-SA 4.0; do not treat its server-GPU benchmark as Android performance or use it commercially without permission.
- FASHN VTON 1.5 main generator is Apache-2.0 and approximately 972M parameters / 2 GB weights, but the published pipeline unconditionally loads FashnHumanParser. That parser inherits NVIDIA's SegFormer license, which restricts the work and derivatives to non-commercial research/evaluation. A commercial path therefore needs a separately licensed replacement parser or written permission; the main generator's Apache license alone is insufficient. The Python/PyTorch pipeline is not an Android deployment by itself.
- The current in-repo VTON v3 real-photo outputs were visibly blurred colored torso blocks; do not continue spending epochs on that untrained prototype without fixing model initialization/training data/architecture and proving perceptual quality.


## Parallel research result: Google Tensor TPU / LiteRT (2026-12-22)

- The known target test handset is Pixel 10 Pro XL with Google Tensor G5. Google documents public Beta support for Tensor G5 and Pixel 10-family TPU deployment through the Google Tensor SDK + LiteRT. This is a credible device-specific acceleration route, not a generic promise that every Android phone will use an NPU.
- Google recommends LiteRT 2.x `CompiledModel` for accelerated on-device inference. Its QNN accelerator is for Qualcomm devices; for this Pixel target, use the Google Tensor SDK path, not QNN.
- Tensor SDK setup requires Beta access/sign-up, Linux x86_64 workstation, Ubuntu 22.04, Bazel 7.4.1, Android SDK/NDK, and at least 16 GB workstation RAM (64 GB recommended for larger models). Pixel 10 does not require the remote-device GCP access prerequisite. Do not assume GitHub-hosted CI runners or exhausted Colab GPU quotas satisfy these requirements.
- LiteRT Torch converts supported PyTorch models through `torch.export()` to `.tflite`; it is Beta and operator/model coverage must be tested. The existing app's current VTON bridge loads an ONNX file using ONNX Runtime. No verified direct ONNX-to-Tensor-TPU route has been established. Do not claim the existing ONNX model can simply be dropped into LiteRT or the TPU.
- Therefore treat LiteRT/Tensor G5 as a **new deployment track to prototype**, not an immediate runtime swap. First obtain SDK Beta access, then select a commercially cleared pretrained PyTorch/TFLite VTON candidate, verify converter coverage and TPU op placement, compile AOT for Tensor_G5, and benchmark on the actual Pixel 10 Pro XL. Compare output quality against the same CPU/GPU baseline; partial CPU fallback may erase the speed advantage.
- Required measurements: compile report / TPU op coverage, end-to-end latency (including preprocessing and postprocessing), peak RAM, energy/thermal behavior, model and runtime delivery size, offline behavior, and visual QA. A successful sample segmentation model or SDK setup is not proof that a full VTON generator fits or accelerates.
- Official references reviewed: Google Tensor SDK documentation (G5 support and workstation prerequisites), LiteRT overview / CompiledModel guidance, and LiteRT Torch repository (PyTorch conversion path and Beta status). Re-check SDK terms, supported model ops, and release notes before implementation.
