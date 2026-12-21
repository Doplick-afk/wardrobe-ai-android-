#!/usr/bin/env bash
set -euo pipefail

adb wait-for-device
adb install -r android/app/build/outputs/apk/debug/app-debug.apk
adb logcat -c
adb shell am force-stop com.wardrobeai.app || true
adb shell monkey -p com.wardrobeai.app 1 || true

APP_PID=""
for attempt in $(seq 1 8); do
  sleep 5
  APP_PID="$(adb shell pidof com.wardrobeai.app 2>/dev/null | tr -d '\r' || true)"
  if [[ -n "$APP_PID" ]]; then
    break
  fi
  adb shell am start -n com.wardrobeai.app/.MainActivity || true
done

if [[ -z "$APP_PID" ]]; then
  echo "Android app process did not start." >&2
  adb shell dumpsys package com.wardrobeai.app | tail -100 || true
  adb logcat -d -t 500 || true
  exit 1
fi

echo "Android app process is alive in emulator (PID: $APP_PID)."
if adb logcat -d -t 2000 | grep -E 'FATAL EXCEPTION|Process: com\.wardrobeai\.app'; then
  echo "Android app crashed during emulator launch." >&2
  exit 1
fi
echo "Android emulator launch smoke-test passed."
