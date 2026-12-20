package com.wardrobeai.app;

import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.util.Base64;
import com.getcapacitor.JSArray;
import com.getcapacitor.JSObject;
import com.getcapacitor.Plugin;
import com.getcapacitor.PluginCall;
import com.getcapacitor.PluginMethod;
import com.getcapacitor.annotation.CapacitorPlugin;
import com.google.mlkit.vision.common.InputImage;
import com.google.mlkit.vision.label.ImageLabel;
import com.google.mlkit.vision.label.ImageLabeler;
import com.google.mlkit.vision.label.ImageLabeling;
import com.google.mlkit.vision.label.defaults.ImageLabelerOptions;
import java.util.List;

@CapacitorPlugin(name = "WardrobeVision")
public class WardrobeVisionPlugin extends Plugin {
    @PluginMethod
    public void analyzeImage(PluginCall call) {
        String encoded = call.getString("imageBase64");
        if (encoded == null || encoded.isEmpty()) {
            call.reject("Не передано изображение");
            return;
        }
        Bitmap bitmap = null;
        ImageLabeler labeler = null;
        try {
            byte[] bytes = Base64.decode(encoded, Base64.DEFAULT);
            bitmap = BitmapFactory.decodeByteArray(bytes, 0, bytes.length);
            if (bitmap == null) {
                call.reject("Не удалось прочитать изображение");
                return;
            }
            InputImage input = InputImage.fromBitmap(bitmap, 0);
            ImageLabelerOptions options = new ImageLabelerOptions.Builder()
                .setConfidenceThreshold(0.30f)
                .build();
            labeler = ImageLabeling.getClient(options);
            final Bitmap imageBitmap = bitmap;
            final ImageLabeler imageLabeler = labeler;
            imageLabeler.process(input)
                .addOnSuccessListener(labels -> {
                    JSArray array = new JSArray();
                    for (ImageLabel label : labels) {
                        JSObject item = new JSObject();
                        item.put("text", label.getText());
                        item.put("confidence", label.getConfidence());
                        item.put("index", label.getIndex());
                        array.put(item);
                    }
                    JSObject result = new JSObject();
                    result.put("labels", array);
                    call.resolve(result);
                    imageLabeler.close();
                    imageBitmap.recycle();
                })
                .addOnFailureListener(error -> {
                    call.reject("Ошибка локального распознавания: " + error.getMessage(), error);
                    imageLabeler.close();
                    imageBitmap.recycle();
                });
        } catch (Exception error) {
            if (labeler != null) labeler.close();
            if (bitmap != null && !bitmap.isRecycled()) bitmap.recycle();
            call.reject("Не удалось запустить локальное распознавание: " + error.getMessage(), error);
        }
    }
}