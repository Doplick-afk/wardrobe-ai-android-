package com.wardrobeai.app;

import com.getcapacitor.JSObject;
import com.getcapacitor.Plugin;
import com.getcapacitor.PluginCall;
import com.getcapacitor.PluginMethod;
import com.getcapacitor.annotation.CapacitorPlugin;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;
import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.util.Set;

/**
 * Offline VTON runtime probe.
 *
 * The trained ONNX file must be packaged at assets/vton/wardrobe-tryon-v3.onnx.
 * This status method verifies that Android ONNX Runtime can actually open the
 * graph. It intentionally does not claim try-on is ready: person-agnostic image
 * and garment-mask preprocessing still need to be supplied by the app.
 */
@CapacitorPlugin(name = "WardrobeTryOn")
public class WardrobeTryOnPlugin extends Plugin {
    private static final String MODEL_ASSET = "vton/wardrobe-tryon-v3.onnx";
    private static final String MODEL_FILE = "wardrobe-tryon-v3.onnx";

    @PluginMethod
    public void getStatus(PluginCall call) {
        JSObject result = new JSObject();
        result.put("ready", false);
        result.put("runtime", "onnxruntime-android");
        result.put("networkRequired", false);
        result.put("modelPackaged", false);
        result.put("runtimeVerified", false);
        result.put("preprocessingReady", false);

        File modelFile = new File(getContext().getFilesDir(), MODEL_FILE);
        try {
            if (!modelFile.exists()) {
                try (InputStream input = getContext().getAssets().open(MODEL_ASSET);
                     FileOutputStream output = new FileOutputStream(modelFile)) {
                    byte[] buffer = new byte[1024 * 1024];
                    int count;
                    while ((count = input.read(buffer)) != -1) {
                        output.write(buffer, 0, count);
                    }
                    output.getFD().sync();
                }
            }

            result.put("modelPackaged", true);
            result.put("modelBytes", modelFile.length());
            try (OrtSession session = OrtEnvironment.getEnvironment().createSession(
                    modelFile.getAbsolutePath(), new OrtSession.SessionOptions())) {
                Set<String> inputs = session.getInputNames();
                Set<String> outputs = session.getOutputNames();
                result.put("runtimeVerified", true);
                result.put("inputNames", new org.json.JSONArray(inputs));
                result.put("outputNames", new org.json.JSONArray(outputs));
                result.put("message", "ONNX Runtime открыл модель. Для примерки ещё нужна локальная подготовка person_agnostic и garment_mask.");
            }
        } catch (Exception error) {
            result.put("error", error.getClass().getSimpleName() + ": " + String.valueOf(error.getMessage()));
            result.put("message", "Локальная модель пока не прошла проверку Android ONNX Runtime.");
        }
        call.resolve(result);
    }
}
