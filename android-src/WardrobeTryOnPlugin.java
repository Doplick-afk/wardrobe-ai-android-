package com.wardrobeai.app;

import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.util.Base64;
import com.getcapacitor.JSObject;
import com.getcapacitor.Plugin;
import com.getcapacitor.PluginCall;
import com.getcapacitor.PluginMethod;
import com.getcapacitor.annotation.CapacitorPlugin;
import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;
import ai.onnxruntime.TensorInfo;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.lang.reflect.Array;
import java.nio.FloatBuffer;
import java.util.HashMap;
import java.util.Map;
import java.util.Set;

@CapacitorPlugin(name = "WardrobeTryOn")
public class WardrobeTryOnPlugin extends Plugin {
    private static final String MODEL_ASSET = "vton/wardrobe-tryon-v3.onnx";
    private static final String MODEL_FILE = "wardrobe-tryon-v3.onnx";
    private static final int SIZE = 256;

    @PluginMethod
    public void getStatus(PluginCall call) {
        JSObject result = new JSObject();
        result.put("ready", false);
        result.put("runtime", "onnxruntime-android");
        result.put("networkRequired", false);
        result.put("modelPackaged", false);
        result.put("runtimeVerified", false);
        result.put("preprocessingReady", true);
        try {
            File modelFile = ensureModel();
            result.put("modelPackaged", true);
            result.put("modelBytes", modelFile.length());
            try (OrtSession session = OrtEnvironment.getEnvironment().createSession(
                    modelFile.getAbsolutePath(), new OrtSession.SessionOptions())) {
                Set<String> inputs = session.getInputNames();
                Set<String> outputs = session.getOutputNames();
                boolean compatible = inputs.contains("person_agnostic") &&
                    inputs.contains("garment") && inputs.contains("garment_mask") &&
                    outputs.contains("tryon_image");
                result.put("runtimeVerified", true);
                result.put("graphCompatible", compatible);
                result.put("inputNames", new org.json.JSONArray(inputs));
                result.put("outputNames", new org.json.JSONArray(outputs));
                result.put("ready", compatible);
                result.put("message", compatible
                    ? "Локальная модель примерки загружена и готова к пробному запуску."
                    : "Входы ONNX-модели не совпадают с ожидаемой схемой WARDROBE AI.");
            }
        } catch (Exception error) {
            result.put("error", error.getClass().getSimpleName() + ": " + String.valueOf(error.getMessage()));
            result.put("message", "Локальная модель не прошла проверку Android ONNX Runtime.");
        }
        call.resolve(result);
    }

    @PluginMethod
    public void tryOn(PluginCall call) {
        String person = call.getString("personBase64");
        String garment = call.getString("garmentBase64");
        String mask = call.getString("maskBase64");
        if (person == null || garment == null || mask == null) {
            call.reject("Нужны фото человека, фото вещи и маска области одежды.");
            return;
        }
        new Thread(() -> runTryOn(call, person, garment, mask)).start();
    }

    private void runTryOn(PluginCall call, String personData, String garmentData, String maskData) {
        Bitmap person = null, garment = null, mask = null;
        OnnxTensor personTensor = null, garmentTensor = null, maskTensor = null;
        OrtSession.Result outputs = null;
        try {
            person = decode(personData);
            garment = decode(garmentData);
            mask = decode(maskData);
            if (person == null || garment == null || mask == null) throw new IllegalArgumentException("Не удалось прочитать одно из изображений.");
            Bitmap p = Bitmap.createScaledBitmap(person, SIZE, SIZE, true);
            Bitmap g = Bitmap.createScaledBitmap(garment, SIZE, SIZE, true);
            Bitmap m = Bitmap.createScaledBitmap(mask, SIZE, SIZE, true);
            try {
                float[] maskValues = new float[SIZE * SIZE];
                int[] maskPixels = new int[SIZE * SIZE];
                m.getPixels(maskPixels, 0, SIZE, 0, 0, SIZE, SIZE);
                for (int i = 0; i < maskPixels.length; i++) maskValues[i] = Color.alpha(maskPixels[i]) == 0 ? 0f : Color.red(maskPixels[i]) / 255f;

                Bitmap blurred = boxBlur(p, 9);
                int[] originalPixels = new int[SIZE * SIZE], blurPixels = new int[SIZE * SIZE];
                p.getPixels(originalPixels, 0, SIZE, 0, 0, SIZE, SIZE);
                blurred.getPixels(blurPixels, 0, SIZE, 0, 0, SIZE, SIZE);
                float[] personValues = new float[3 * SIZE * SIZE];
                float[] garmentValues = new float[3 * SIZE * SIZE];
                int[] garmentPixels = new int[SIZE * SIZE];
                g.getPixels(garmentPixels, 0, SIZE, 0, 0, SIZE, SIZE);
                for (int i = 0; i < SIZE * SIZE; i++) {
                    int pc = maskValues[i] > 0.5f ? blurPixels[i] : originalPixels[i];
                    int gc = garmentPixels[i];
                    int ga = Color.alpha(gc);
                    int gr = (Color.red(gc) * ga + 245 * (255 - ga)) / 255;
                    int ggreen = (Color.green(gc) * ga + 245 * (255 - ga)) / 255;
                    int gb = (Color.blue(gc) * ga + 245 * (255 - ga)) / 255;
                    personValues[i] = Color.red(pc) / 127.5f - 1f;
                    personValues[SIZE * SIZE + i] = Color.green(pc) / 127.5f - 1f;
                    personValues[2 * SIZE * SIZE + i] = Color.blue(pc) / 127.5f - 1f;
                    garmentValues[i] = gr / 127.5f - 1f;
                    garmentValues[SIZE * SIZE + i] = ggreen / 127.5f - 1f;
                    garmentValues[2 * SIZE * SIZE + i] = gb / 127.5f - 1f;
                }
                OrtEnvironment env = OrtEnvironment.getEnvironment();
                personTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(personValues), new long[]{1,3,SIZE,SIZE});
                garmentTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(garmentValues), new long[]{1,3,SIZE,SIZE});
                maskTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(maskValues), new long[]{1,1,SIZE,SIZE});
                File modelFile = ensureModel();
                try (OrtSession session = env.createSession(modelFile.getAbsolutePath(), new OrtSession.SessionOptions())) {
                    Map<String, OnnxTensor> inputs = new HashMap<>();
                    inputs.put("person_agnostic", personTensor);
                    inputs.put("garment", garmentTensor);
                    inputs.put("garment_mask", maskTensor);
                    outputs = session.run(inputs);
                    Object raw = outputs.get("tryon_image").get().getValue();
                    float[] values = new float[3 * SIZE * SIZE];
                    flatten(raw, values, new int[]{0});
                    Bitmap resultBitmap = Bitmap.createBitmap(SIZE, SIZE, Bitmap.Config.ARGB_8888);
                    int[] resultPixels = new int[SIZE * SIZE];
                    for (int i = 0; i < resultPixels.length; i++) {
                        int r = toByte(values[i]), gg = toByte(values[SIZE * SIZE + i]), b = toByte(values[2 * SIZE * SIZE + i]);
                        resultPixels[i] = Color.rgb(r, gg, b);
                    }
                    resultBitmap.setPixels(resultPixels, 0, SIZE, 0, 0, SIZE, SIZE);
                    ByteArrayOutputStream stream = new ByteArrayOutputStream();
                    resultBitmap.compress(Bitmap.CompressFormat.PNG, 100, stream);
                    resultBitmap.recycle();
                    JSObject response = new JSObject();
                    response.put("imageBase64", Base64.encodeToString(stream.toByteArray(), Base64.NO_WRAP));
                    response.put("width", SIZE);
                    response.put("height", SIZE);
                    response.put("runtime", "onnxruntime-android");
                    response.put("networkRequired", false);
                    response.put("experimental", true);
                    response.put("message", "Экспериментальная локальная примерка завершена. Качество результата требует проверки.");
                    call.resolve(response);
                }
                blurred.recycle();
            } finally {
                p.recycle(); g.recycle(); m.recycle();
            }
        } catch (Exception error) {
            call.reject("Ошибка локальной ИИ-примерки: " + error.getClass().getSimpleName() + ": " + String.valueOf(error.getMessage()), error);
        } finally {
            if (outputs != null) outputs.close();
            if (personTensor != null) personTensor.close();
            if (garmentTensor != null) garmentTensor.close();
            if (maskTensor != null) maskTensor.close();
            if (person != null) person.recycle();
            if (garment != null) garment.recycle();
            if (mask != null) mask.recycle();
        }
    }

    private File ensureModel() throws Exception {
        File modelFile = new File(getContext().getFilesDir(), MODEL_FILE);
        if (!modelFile.exists()) {
            try (InputStream input = getContext().getAssets().open(MODEL_ASSET);
                 FileOutputStream output = new FileOutputStream(modelFile)) {
                byte[] buffer = new byte[1024 * 1024];
                int count;
                while ((count = input.read(buffer)) != -1) output.write(buffer, 0, count);
                output.getFD().sync();
            }
        }
        if (modelFile.length() < 1000000) throw new IllegalStateException("ONNX-файл модели отсутствует или повреждён.");
        return modelFile;
    }

    private Bitmap decode(String data) {
        String clean = data.contains(",") ? data.substring(data.indexOf(',') + 1) : data;
        byte[] bytes = Base64.decode(clean, Base64.DEFAULT);
        return BitmapFactory.decodeByteArray(bytes, 0, bytes.length);
    }

    private Bitmap boxBlur(Bitmap source, int radius) {
        int[] pixels = new int[SIZE * SIZE], out = new int[SIZE * SIZE];
        source.getPixels(pixels, 0, SIZE, 0, 0, SIZE, SIZE);
        for (int y = 0; y < SIZE; y++) for (int x = 0; x < SIZE; x++) {
            long r=0,g=0,b=0,n=0;
            for (int yy=Math.max(0,y-radius); yy<=Math.min(SIZE-1,y+radius); yy+=2)
                for (int xx=Math.max(0,x-radius); xx<=Math.min(SIZE-1,x+radius); xx+=2) {
                    int c=pixels[yy*SIZE+xx]; r+=Color.red(c); g+=Color.green(c); b+=Color.blue(c); n++;
                }
            out[y*SIZE+x]=Color.rgb((int)(r/n),(int)(g/n),(int)(b/n));
        }
        Bitmap result=Bitmap.createBitmap(SIZE,SIZE,Bitmap.Config.ARGB_8888);
        result.setPixels(out,0,SIZE,0,0,SIZE,SIZE);
        return result;
    }

    private int toByte(float value) { return Math.max(0, Math.min(255, Math.round((value + 1f) * 127.5f))); }
    private void flatten(Object value, float[] out, int[] position) {
        if (value instanceof Number) { if (position[0] < out.length) out[position[0]++] = ((Number)value).floatValue(); return; }
        if (value != null && value.getClass().isArray())
            for (int i=0;i<Array.getLength(value);i++) flatten(Array.get(value,i),out,position);
    }
}
