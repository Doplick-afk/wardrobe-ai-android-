package com.wardrobeai.app;

import android.graphics.Bitmap;
import android.graphics.Color;
import android.util.Base64;
import com.getcapacitor.JSArray;
import com.getcapacitor.JSObject;
import com.getcapacitor.Plugin;
import com.getcapacitor.PluginCall;
import com.getcapacitor.PluginMethod;
import com.getcapacitor.annotation.CapacitorPlugin;
import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;
import ai.onnxruntime.TensorInfo;
import java.io.File;
import java.io.FileOutputStream;
import java.lang.reflect.Array;
import java.nio.FloatBuffer;
import java.util.Collections;

@CapacitorPlugin(name = "WardrobeVision")
public class WardrobeVisionPlugin extends Plugin {
    private static final String[] CLASSES = {"short_sleeve_top","long_sleeve_top","short_sleeve_outwear","long_sleeve_outwear","vest","sling","shorts","trousers","skirt","short_sleeve_dress","long_sleeve_dress","vest_dress","sling_dress"};
    private static final int SIZE=416;
    @PluginMethod public void analyzeImage(PluginCall call) {
        String encoded=call.getString("imageBase64");
        if(encoded==null||encoded.isEmpty()){call.reject("Не передано изображение");return;}
        new Thread(()->runFashionModel(call,encoded)).start();
    }
    private void runFashionModel(PluginCall call,String encoded) {
        Bitmap source=null,inputBitmap=null; OnnxTensor tensor=null; OrtSession.Result outputs=null;
        try {
            byte[] bytes=Base64.decode(encoded,Base64.DEFAULT);
            source=android.graphics.BitmapFactory.decodeByteArray(bytes,0,bytes.length);
            if(source==null)throw new IllegalArgumentException("Не удалось прочитать изображение");
            OrtEnvironment env=OrtEnvironment.getEnvironment();
            File model=new File(getContext().getFilesDir(),"wardrobe-fashion.onnx");
            if(!model.exists())try(java.io.InputStream in=getContext().getAssets().open("wardrobe-fashion.onnx");FileOutputStream out=new FileOutputStream(model)){
                byte[] buffer=new byte[8192];int n;while((n=in.read(buffer))>0)out.write(buffer,0,n);
            }
            try(OrtSession.SessionOptions options=new OrtSession.SessionOptions();OrtSession session=env.createSession(model.getAbsolutePath(),options)){
                String inputName=session.getInputNames().iterator().next();
                long[] modelShape=((TensorInfo)session.getInputInfo().get(inputName).getInfo()).getShape();
                int targetH=modelShape.length>2&&modelShape[2]>0?(int)modelShape[2]:640;
                int targetW=modelShape.length>3&&modelShape[3]>0?(int)modelShape[3]:640;
                inputBitmap=Bitmap.createScaledBitmap(source,targetW,targetH,true);
                float[] input=new float[3*targetH*targetW];
                for(int y=0;y<targetH;y++)for(int x=0;x<targetW;x++){
                    int c=inputBitmap.getPixel(x,y),p=y*targetW+x;
                    input[p]=Color.red(c)/255f;input[targetH*targetW+p]=Color.green(c)/255f;input[2*targetH*targetW+p]=Color.blue(c)/255f;
                }
                tensor=OnnxTensor.createTensor(env,FloatBuffer.wrap(input),new long[]{1,3,targetH,targetW});
                outputs=session.run(Collections.singletonMap(inputName,tensor));
                JSArray detections=new JSArray(),shapes=new JSArray();
                for(int oi=0;oi<outputs.size();oi++){
                    OnnxTensor out=(OnnxTensor)outputs.get(oi);long[] shape=((TensorInfo)out.getInfo()).getShape();
                    JSObject sh=new JSObject();JSArray dims=new JSArray();for(long d:shape)dims.put(d);sh.put("shape",dims);shapes.put(sh);
                    if(oi==0)decodeDetectionOutput(out.getValue(),shape,detections);
                }
                JSObject result=new JSObject();result.put("engine","WARDROBE AI Fashion Vision / YOLO26s-seg ONNX");
                result.put("labels",detections);result.put("outputShapes",shapes);result.put("inputSize",targetW+"x"+targetH);
                result.put("model","DeepFashion2 13-class baseline");
                call.resolve(result);
            }
        }catch(Exception e){call.reject("Ошибка локальной fashion-модели: "+e.getMessage(),e);}
        finally{if(outputs!=null)outputs.close();if(tensor!=null)tensor.close();if(inputBitmap!=null&&inputBitmap!=source)inputBitmap.recycle();if(source!=null&&!source.isRecycled())source.recycle();}
    }
    private void decodeDetectionOutput(Object raw,long[] shape,JSArray result){
        if(raw==null||shape.length<2)return;
        float[] values=new float[flattenSize(raw)];flatten(raw,values,new int[]{0});
        int d=(int)shape[shape.length-2],a=(int)shape[shape.length-1];
        boolean cf=d<=128&&a>d;int channels=cf?d:a,count=cf?a:d;
        int classCount=Math.min(13,channels-4);if(classCount<=0)return;
        float[] bestScores=new float[classCount];float[][] bestBoxes=new float[classCount][4];
        for(int i=0;i<count;i++){
            float best=0;int cls=-1;
            for(int c=0;c<classCount;c++){
                int ix=cf?(4+c)*count+i:i*channels+4+c;
                if(ix<values.length&&values[ix]>best){best=values[ix];cls=c;}
            }
            if(cls<0||best<0.20f||best<=bestScores[cls])continue;
            int base=cf?i:i*channels;
            bestScores[cls]=best;
            bestBoxes[cls][0]=values[base];
            bestBoxes[cls][1]=values[base+(cf?count:1)];
            bestBoxes[cls][2]=values[base+(cf?2*count:2)];
            bestBoxes[cls][3]=values[base+(cf?3*count:3)];
        }
        for(int cls=0;cls<classCount;cls++){
            if(bestScores[cls]<0.20f)continue;
            JSObject item=new JSObject();item.put("text",CLASSES[cls]);item.put("classId",cls);item.put("confidence",bestScores[cls]);
            JSArray box=new JSArray();
            try {
                for(float v:bestBoxes[cls]) box.put(v);
                item.put("box",box);
                result.put(item);
            } catch(org.json.JSONException jsonError) {
                android.util.Log.e("WardrobeVision","Could not serialize detection",jsonError);
            }
        }
    }
    private int flattenSize(Object v){if(v instanceof Number)return 1;if(v!=null&&v.getClass().isArray()){int n=0;for(int i=0;i<Array.getLength(v);i++)n+=flattenSize(Array.get(v,i));return n;}return 0;}
    private void flatten(Object v,float[] out,int[] pos){if(v instanceof Number){if(pos[0]<out.length)out[pos[0]++]=((Number)v).floatValue();return;}if(v!=null&&v.getClass().isArray())for(int i=0;i<Array.getLength(v);i++)flatten(Array.get(v,i),out,pos);}
}