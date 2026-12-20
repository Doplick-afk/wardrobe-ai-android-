# WARDROBE AI — Android test build

Private Android wrapper for the WARDROBE AI Dark Luxury web prototype.

## Build
GitHub Actions builds a debug APK on every push to main or manually from Actions → Build WARDROBE AI Android APK. Download the `wardrobe-ai-debug-apk` artifact.

## Current scope
This first Android package wraps the existing responsive web prototype in a Capacitor WebView. Wardrobe data remains local to the app/browser storage. No cloud account, backend, or production AI image recognition is included yet. Treat this as a test build, not a production release.
