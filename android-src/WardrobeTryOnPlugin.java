package com.wardrobeai.app;

import com.getcapacitor.JSObject;
import com.getcapacitor.Plugin;
import com.getcapacitor.PluginCall;
import com.getcapacitor.PluginMethod;
import com.getcapacitor.annotation.CapacitorPlugin;
import java.io.InputStream;

/**
 * Offline virtual try-on capability gate.
 *
 * This plugin deliberately does not call a network service. It reports whether
 * a verified, packaged on-device VTON model manifest is present. Inference is
 * not exposed until a compatible Android runtime and model have been validated.
 */
@CapacitorPlugin(name = "WardrobeTryOn")
public class WardrobeTryOnPlugin extends Plugin {
    @PluginMethod
    public void getStatus(PluginCall call) {
        boolean manifestPresent = false;
        try (InputStream ignored = getContext().getAssets().open("vton/model-manifest.json")) {
            manifestPresent = true;
        } catch (Exception ignored) {
            // Expected until a licensed Android model package is added.
        }

        JSObject result = new JSObject();
        result.put("ready", false);
        result.put("modelManifestPresent", manifestPresent);
        result.put("runtime", "android-on-device");
        result.put("networkRequired", false);
        result.put("message", manifestPresent
            ? "Локальный пакет модели найден, но runtime ещё не прошёл проверку."
            : "Локальная модель виртуальной примерки ещё не установлена.");
        call.resolve(result);
    }
}
