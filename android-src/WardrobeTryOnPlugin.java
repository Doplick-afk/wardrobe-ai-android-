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
import com.google.mlkit.vision.common.InputImage;
import com.google.mlkit.vision.face.Face;
import com.google.mlkit.vision.face.FaceDetection;
import com.google.mlkit.vision.face.FaceDetector;
import com.google.mlkit.vision.face.FaceDetectorOptions;
import com.google.android.gms.tasks.Tasks;
import android.graphics.Rect;
import java.util.List;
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
    private static final int MAX_OUTPUT_SIDE = 1600;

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
                    ? "Локальная модель примерки загружена. Экспериментальная примерка доступна."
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
        Bitmap personRaw=null, garmentRaw=null, maskRaw=null, person=null, garment=null, personMask=null, garmentMask=null;
        Bitmap personFit=null, garmentFit=null, personMaskFit=null, garmentMaskFit=null, blurred=null, resultSquare=null, crop=null, generated=null, outputBitmap=null;
        OnnxTensor personTensor=null, garmentTensor=null, maskTensor=null;
        OrtSession.Result outputs=null;
        String stage="decode-input-images";
        try {
            personRaw=decode(personData);garmentRaw=decode(garmentData);maskRaw=decode(maskData);
            if(personRaw==null||garmentRaw==null||maskRaw==null)throw new IllegalArgumentException("Не удалось прочитать одно из изображений.");
            stage="resize-person-and-garment";
            person=limitSize(personRaw,MAX_OUTPUT_SIDE);
            personMask=Bitmap.createScaledBitmap(maskRaw,person.getWidth(),person.getHeight(),true);
            stage="protect-face-region";
            Bitmap faceSafeMask=protectFaceRegion(person,personMask);
            recycle(personMask);personMask=faceSafeMask;

            // The garment photo must be a true transparent segmentation cutout. Crop its
            // transparent margins so the complete garment, not a random sleeve/empty frame,
            // fills the model input. The garment mask is distinct from the person's mask.
            Rect garmentBounds=alphaBounds(garmentRaw);
            if(garmentBounds==null)throw new IllegalArgumentException("Фото вещи не содержит прозрачной маски. Повтори локальное распознавание вещи и сохрани выделенный контур.");
            garment=Bitmap.createBitmap(garmentRaw,garmentBounds.left,garmentBounds.top,garmentBounds.width(),garmentBounds.height());
            garmentMask=alphaMask(garment);
            garment=limitSize(garment,1200);
            garmentMask=Bitmap.createScaledBitmap(garmentMask,garment.getWidth(),garment.getHeight(),true);

            stage="prepare-model-inputs";
            Fit pFit=fitSquare(person,Color.rgb(114,114,114));
            Fit gFit=fitSquare(garment,Color.rgb(245,245,245));
            Fit pmFit=fitSquare(personMask,Color.BLACK);
            Fit gmFit=fitSquare(garmentMask,Color.BLACK);
            personFit=pFit.bitmap;garmentFit=gFit.bitmap;personMaskFit=pmFit.bitmap;garmentMaskFit=gmFit.bitmap;

            float[] maskValues=new float[SIZE*SIZE],personMaskValues=new float[SIZE*SIZE];
            int[] maskPixels=new int[SIZE*SIZE],personMaskPixels=new int[SIZE*SIZE];
            garmentMaskFit.getPixels(maskPixels,0,SIZE,0,0,SIZE,SIZE);
            personMaskFit.getPixels(personMaskPixels,0,SIZE,0,0,SIZE,SIZE);
            for(int i=0;i<maskPixels.length;i++){maskValues[i]=Color.red(maskPixels[i])/255f;personMaskValues[i]=Color.red(personMaskPixels[i])/255f;}

            blurred=boxBlur(personFit,8);
            int[] originalPixels=new int[SIZE*SIZE],blurPixels=new int[SIZE*SIZE],garmentPixels=new int[SIZE*SIZE];
            personFit.getPixels(originalPixels,0,SIZE,0,0,SIZE,SIZE);
            blurred.getPixels(blurPixels,0,SIZE,0,0,SIZE,SIZE);
            garmentFit.getPixels(garmentPixels,0,SIZE,0,0,SIZE,SIZE);
            float[] personValues=new float[3*SIZE*SIZE],garmentValues=new float[3*SIZE*SIZE];
            for(int i=0;i<SIZE*SIZE;i++){
                int pc=personMaskValues[i]>0.5f?blurPixels[i]:originalPixels[i];
                int gc=garmentPixels[i],ga=Color.alpha(gc);
                int gr=(Color.red(gc)*ga+245*(255-ga))/255;
                int ggreen=(Color.green(gc)*ga+245*(255-ga))/255;
                int gb=(Color.blue(gc)*ga+245*(255-ga))/255;
                personValues[i]=Color.red(pc)/127.5f-1f;
                personValues[SIZE*SIZE+i]=Color.green(pc)/127.5f-1f;
                personValues[2*SIZE*SIZE+i]=Color.blue(pc)/127.5f-1f;
                garmentValues[i]=gr/127.5f-1f;
                garmentValues[SIZE*SIZE+i]=ggreen/127.5f-1f;
                garmentValues[2*SIZE*SIZE+i]=gb/127.5f-1f;
            }

            stage="create-onnx-tensors";
            OrtEnvironment env=OrtEnvironment.getEnvironment();
            personTensor=OnnxTensor.createTensor(env,FloatBuffer.wrap(personValues),new long[]{1,3,SIZE,SIZE});
            garmentTensor=OnnxTensor.createTensor(env,FloatBuffer.wrap(garmentValues),new long[]{1,3,SIZE,SIZE});
            maskTensor=OnnxTensor.createTensor(env,FloatBuffer.wrap(maskValues),new long[]{1,1,SIZE,SIZE});
            stage="load-vton-onnx-model";
            File modelFile=ensureModel();
            try(OrtSession session=env.createSession(modelFile.getAbsolutePath(),new OrtSession.SessionOptions())){
                Map<String,OnnxTensor> inputs=new HashMap<>();
                inputs.put("person_agnostic",personTensor);inputs.put("garment",garmentTensor);inputs.put("garment_mask",maskTensor);
                stage="run-vton-onnx-inference";
                outputs=session.run(inputs);
                stage="read-vton-output";
                if(outputs.get("tryon_image").isEmpty())throw new IllegalStateException("ONNX output tryon_image отсутствует; доступны: "+session.getOutputNames());
                Object raw=outputs.get("tryon_image").get().getValue();
                float[] values=new float[3*SIZE*SIZE];flatten(raw,values,new int[]{0});
                resultSquare=Bitmap.createBitmap(SIZE,SIZE,Bitmap.Config.ARGB_8888);
                int[] resultPixels=new int[SIZE*SIZE];
                for(int i=0;i<resultPixels.length;i++)resultPixels[i]=Color.rgb(toByte(values[i]),toByte(values[SIZE*SIZE+i]),toByte(values[2*SIZE*SIZE+i]));
                resultSquare.setPixels(resultPixels,0,SIZE,0,0,SIZE,SIZE);
            }

            stage="restore-original-photo-size";
            // Remove letterbox padding and restore the original photo aspect ratio.
            crop=Bitmap.createBitmap(resultSquare,pFit.left,pFit.top,pFit.width,pFit.height);
            generated=Bitmap.createScaledBitmap(crop,person.getWidth(),person.getHeight(),true);
            outputBitmap=Bitmap.createBitmap(person.getWidth(),person.getHeight(),Bitmap.Config.ARGB_8888);
            int count=person.getWidth()*person.getHeight();
            int[] basePixels=new int[count],generatedPixels=new int[count],fullMask=new int[count],finalPixels=new int[count];
            person.getPixels(basePixels,0,person.getWidth(),0,0,person.getWidth(),person.getHeight());
            generated.getPixels(generatedPixels,0,person.getWidth(),0,0,person.getWidth(),person.getHeight());
            personMask.getPixels(fullMask,0,person.getWidth(),0,0,person.getWidth(),person.getHeight());
            for(int i=0;i<count;i++){
                float alpha=Color.red(fullMask[i])/255f;
                int r=Math.round(Color.red(basePixels[i])*(1-alpha)+Color.red(generatedPixels[i])*alpha);
                int g=Math.round(Color.green(basePixels[i])*(1-alpha)+Color.green(generatedPixels[i])*alpha);
                int b=Math.round(Color.blue(basePixels[i])*(1-alpha)+Color.blue(generatedPixels[i])*alpha);
                finalPixels[i]=Color.rgb(r,g,b);
            }
            outputBitmap.setPixels(finalPixels,0,person.getWidth(),0,0,person.getWidth(),person.getHeight());
            ByteArrayOutputStream stream=new ByteArrayOutputStream();
            outputBitmap.compress(Bitmap.CompressFormat.PNG,100,stream);
            JSObject response=new JSObject();
            response.put("imageBase64",Base64.encodeToString(stream.toByteArray(),Base64.NO_WRAP));
            response.put("width",person.getWidth());response.put("height",person.getHeight());
            response.put("runtime","onnxruntime-android");response.put("networkRequired",false);
            response.put("experimental",true);response.put("faceProtection","Original photo pixels are retained outside the detected clothing mask.");
            response.put("message","Экспериментальная примерка завершена; исходное фото сохранено вне маски одежды.");
            call.resolve(response);
        }catch(Exception error){
            android.util.Log.e("WardrobeTryOn","Try-on failed at stage: "+stage,error);
            call.reject("Ошибка локальной ИИ-примерки ["+stage+"]: "+error.getClass().getSimpleName()+": "+String.valueOf(error.getMessage())+" / "+error.toString(),error);
        }finally{
            if(outputs!=null)outputs.close();
            if(personTensor!=null)personTensor.close();if(garmentTensor!=null)garmentTensor.close();if(maskTensor!=null)maskTensor.close();
            recycle(personRaw);recycle(garmentRaw);recycle(maskRaw);recycle(person);recycle(garment);recycle(personMask);recycle(garmentMask);
            recycle(personFit);recycle(garmentFit);recycle(personMaskFit);recycle(garmentMaskFit);recycle(blurred);recycle(resultSquare);recycle(crop);recycle(generated);recycle(outputBitmap);
        }
    }


    // On-device face detection removes the complete head/face region from the editable clothing mask.
    // Face detection is a best-effort safety layer. If ML Kit is unavailable or
    // fails on a device, keep a conservative upper-head exclusion instead of aborting try-on.
    private Bitmap protectFaceRegion(Bitmap person,Bitmap sourceMask) {
        Bitmap safe=Bitmap.createBitmap(sourceMask);
        int width=safe.getWidth(),height=safe.getHeight();
        int[] pixels=new int[width*height];
        safe.getPixels(pixels,0,width,0,0,width,height);
        int fallbackBottom=Math.max(1,(int)(height*0.19f));
        for(int y=0;y<fallbackBottom;y++)for(int x=0;x<width;x++)pixels[y*width+x]=Color.BLACK;
        FaceDetector detector=null;
        try {
            FaceDetectorOptions options=new FaceDetectorOptions.Builder()
                .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_ACCURATE)
                .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_NONE)
                .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_NONE)
                .build();
            detector=FaceDetection.getClient(options);
            List<Face> faces=Tasks.await(detector.process(InputImage.fromBitmap(person,0)));
            for(Face face:faces){
                Rect b=face.getBoundingBox();
                int padX=Math.max(8,(int)(b.width()*0.32f));
                int padTop=Math.max(12,(int)(b.height()*0.45f));
                int padBottom=Math.max(12,(int)(b.height()*0.30f));
                int left=Math.max(0,b.left-padX),right=Math.min(width,b.right+padX);
                int top=Math.max(0,b.top-padTop),bottom=Math.min(height,b.bottom+padBottom);
                for(int y=top;y<bottom;y++)for(int x=left;x<right;x++)pixels[y*width+x]=Color.BLACK;
            }
        } catch(Exception error) {
            android.util.Log.w("WardrobeTryOn","Face detector unavailable; using conservative head protection",error);
        } finally {
            if(detector!=null)try{detector.close();}catch(Exception closeError){
                android.util.Log.w("WardrobeTryOn","Face detector close failed",closeError);
            }
        }
        safe.setPixels(pixels,0,width,0,0,width,height);
        return safe;
    }
    private Rect alphaBounds(Bitmap source){
        int w=source.getWidth(),h=source.getHeight();int[] px=new int[w*h];source.getPixels(px,0,w,0,0,w,h);
        int left=w,top=h,right=-1,bottom=-1;
        for(int y=0;y<h;y++)for(int x=0;x<w;x++)if(Color.alpha(px[y*w+x])>24){left=Math.min(left,x);top=Math.min(top,y);right=Math.max(right,x);bottom=Math.max(bottom,y);}
        if(right<left||bottom<top)return null;
        int pad=Math.max(2,Math.round(Math.max(right-left+1,bottom-top+1)*0.015f));
        return new Rect(Math.max(0,left-pad),Math.max(0,top-pad),Math.min(w,right+pad+1),Math.min(h,bottom+pad+1));
    }
    private Bitmap alphaMask(Bitmap source){
        int w=source.getWidth(),h=source.getHeight();int[] px=new int[w*h],out=new int[w*h];source.getPixels(px,0,w,0,0,w,h);
        for(int i=0;i<px.length;i++){int a=Color.alpha(px[i]);out[i]=Color.rgb(a,a,a);}
        Bitmap mask=Bitmap.createBitmap(w,h,Bitmap.Config.ARGB_8888);mask.setPixels(out,0,w,0,0,w,h);return mask;
    }
    private Fit fitSquare(Bitmap source,int background){
        float scale=Math.min(SIZE/(float)source.getWidth(),SIZE/(float)source.getHeight());
        int width=Math.max(1,Math.min(SIZE,Math.round(source.getWidth()*scale)));
        int height=Math.max(1,Math.min(SIZE,Math.round(source.getHeight()*scale)));
        int left=(SIZE-width)/2,top=(SIZE-height)/2;
        Bitmap bitmap=Bitmap.createBitmap(SIZE,SIZE,Bitmap.Config.ARGB_8888);
        Canvas canvas=new Canvas(bitmap);canvas.drawColor(background);
        Paint paint=new Paint(Paint.FILTER_BITMAP_FLAG|Paint.ANTI_ALIAS_FLAG);
        canvas.drawBitmap(source,null,new android.graphics.Rect(left,top,left+width,top+height),paint);
        return new Fit(bitmap,left,top,width,height);
    }

    private Bitmap limitSize(Bitmap source,int maxSide){
        int longest=Math.max(source.getWidth(),source.getHeight());
        if(longest<=maxSide)return Bitmap.createBitmap(source);
        float scale=maxSide/(float)longest;
        return Bitmap.createScaledBitmap(source,Math.max(1,Math.round(source.getWidth()*scale)),Math.max(1,Math.round(source.getHeight()*scale)),true);
    }
    private void recycle(Bitmap bitmap){if(bitmap!=null&&!bitmap.isRecycled())bitmap.recycle();}
    private File ensureModel() throws Exception {
        File modelFile=new File(getContext().getFilesDir(),MODEL_FILE);
        if(!modelFile.exists()){
            try(InputStream input=getContext().getAssets().open(MODEL_ASSET);FileOutputStream output=new FileOutputStream(modelFile)){
                byte[] buffer=new byte[1024*1024];int count;while((count=input.read(buffer))!=-1)output.write(buffer,0,count);output.getFD().sync();
            }
        }
        if(modelFile.length()<1000000)throw new IllegalStateException("ONNX-файл модели отсутствует или повреждён.");
        return modelFile;
    }
    private Bitmap decode(String data){
        String clean=data.contains(",")?data.substring(data.indexOf(',')+1):data;
        byte[] bytes=Base64.decode(clean,Base64.DEFAULT);
        return BitmapFactory.decodeByteArray(bytes,0,bytes.length);
    }
    private Bitmap boxBlur(Bitmap source,int radius){
        int[] pixels=new int[SIZE*SIZE],out=new int[SIZE*SIZE];source.getPixels(pixels,0,SIZE,0,0,SIZE,SIZE);
        for(int y=0;y<SIZE;y++)for(int x=0;x<SIZE;x++){
            long r=0,g=0,b=0,n=0;
            for(int yy=Math.max(0,y-radius);yy<=Math.min(SIZE-1,y+radius);yy+=2)
                for(int xx=Math.max(0,x-radius);xx<=Math.min(SIZE-1,x+radius);xx+=2){
                    int c=pixels[yy*SIZE+xx];r+=Color.red(c);g+=Color.green(c);b+=Color.blue(c);n++;
                }
            out[y*SIZE+x]=Color.rgb((int)(r/n),(int)(g/n),(int)(b/n));
        }
        Bitmap result=Bitmap.createBitmap(SIZE,SIZE,Bitmap.Config.ARGB_8888);
        result.setPixels(out,0,SIZE,0,0,SIZE,SIZE);return result;
    }
    private int toByte(float value){return Math.max(0,Math.min(255,Math.round((value+1f)*127.5f)));}
    private void flatten(Object value,float[] out,int[] position){
        if(value instanceof Number){if(position[0]<out.length)out[position[0]++]=((Number)value).floatValue();return;}
        if(value!=null&&value.getClass().isArray())for(int i=0;i<Array.getLength(value);i++)flatten(Array.get(value,i),out,position);
    }
    private static class Fit{final Bitmap bitmap;final int left,top,width,height;Fit(Bitmap b,int l,int t,int w,int h){bitmap=b;left=l;top=t;width=w;height=h;}}
}
