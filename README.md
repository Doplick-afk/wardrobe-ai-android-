# WARDROBE AI — Android test build

Private Android wrapper for the WARDROBE AI Dark Luxury web prototype.

## Build
GitHub Actions builds a debug APK on every push to main or manually from Actions → Build WARDROBE AI Android APK. Download the `wardrobe-ai-debug-apk` artifact.

## Current scope
This first Android package wraps the existing responsive web prototype in a Capacitor WebView. Wardrobe metadata is stored locally; clothing and personal photos are stored in IndexedDB on the device. Existing wardrobe photo data is migrated locally. No cloud account, backend, on-device recognition model, or virtual try-on generation is included yet. Treat this as a test build, not a production release.
