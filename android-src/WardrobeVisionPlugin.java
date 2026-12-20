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
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.lang.reflect.Array;
import java.nio.FloatBuffer;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.List;

@CapacitorPlugin(name = "WardrobeVision")
public class WardrobeVisionPlugin extends Plugin {
    private static final String[] CLASSES = {"short_sleeve_top","long_sleeve_top","short_sleeve_outwear","long_sleeve_outwear","vest","sling","shorts","trousers","skirt","short_sleeve_dress","long_sleeve_dress","vest_dress","sling_dress"};
    private static final int SIZE=416;
    private static final float CONFIDENCE_THRESHOLD=0.20f;
    private static final int MAX_DETECTIONS=12;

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
                int targetH=modelShape.length>2&&modelShape[2]>0?(int)modelShape[2]:SIZE;
                int targetW=modelShape.length>3&&modelShape[3]>0?(int)modelShape[3]:SIZE;
                inputBitmap=Bitmap.createScaledBitmap(source,targetW,targetH,true);
                float[] input=new float[3*targetH*targetW];
                for(int y=0;y<targetH;y++)for(int x=0;x<targetW;x++){
                    int c=inputBitmap.getPixel(x,y),p=y*targetW+x;
                    input[p]=Color.red(c)/255f;input[targetH*targetW+p]=Color.green(c)/255f;input[2*targetH*targetW+p]=Color.blue(c)/255f;
                }
                tensor=OnnxTensor.createTensor(env,FloatBuffer.wrap(input),new long[]{1,3,targetH,targetW});
                outputs=session.run(Collections.singletonMap(inputName,tensor));
                JSArray detections=new JSArray(),shapes=new JSArray();
                Object detectionRaw=null,prototypeRaw=null;long[] detectionShape=null,prototypeShape=null;
                for(int oi=0;oi<outputs.size();oi++){
                    OnnxTensor out=(OnnxTensor)outputs.get(oi);long[] shape=((TensorInfo)out.getInfo()).getShape();
                    JSObject sh=new JSObject();JSArray dims=new JSArray();for(long d:shape)dims.put(d);sh.put("shape",dims);shapes.put(sh);
                    if(oi==0){detectionRaw=out.getValue();detectionShape=shape;}
                    if(oi==1){prototypeRaw=out.getValue();prototypeShape=shape;}
                }
                if(detectionRaw!=null&&detectionShape!=null){
                    decodeDetectionOutput(detectionRaw,detectionShape,prototypeRaw,prototypeShape,targetW,targetH,source.getWidth(),source.getHeight(),detections);
                }
                JSObject result=new JSObject();result.put("engine","WARDROBE AI Fashion Vision / YOLO26s-seg ONNX");
                result.put("labels",detections);result.put("outputShapes",shapes);result.put("inputSize",targetW+"x"+targetH);
                result.put("model","DeepFashion2 13-class instance segmentation");
                result.put("segmentationMasks",prototypeRaw!=null);
                call.resolve(result);
            }
        }catch(Exception e){call.reject("Ошибка локальной fashion-модели: "+e.getMessage(),e);}
        finally{if(outputs!=null)outputs.close();if(tensor!=null)tensor.close();if(inputBitmap!=null&&inputBitmap!=source)inputBitmap.recycle();if(source!=null&&!source.isRecycled())source.recycle();}
    }

    // YOLO26 end-to-end segmentation export: [x1,y1,x2,y2,score,classId,32 mask coefficients].
    private void decodeDetectionOutput(Object raw,long[] shape,Object protoRaw,long[] protoShape,
            int inputW,int inputH,int sourceW,int sourceH,JSArray result) throws Exception {
        if(raw==null||shape==null||shape.length!=3||shape[2]<7)return;
        float[] values=new float[flattenSize(raw)];flatten(raw,values,new int[]{0});
        int count=(int)shape[1],channels=(int)shape[2];
        float[] prototypes=null;int maskChannels=0,maskH=0,maskW=0;
        if(protoRaw!=null&&protoShape!=null&&protoShape.length==4){
            maskChannels=(int)protoShape[1];maskH=(int)protoShape[2];maskW=(int)protoShape[3];
            prototypes=new float[flattenSize(protoRaw)];flatten(protoRaw,prototypes,new int[]{0});
            if(prototypes.length!=maskChannels*maskH*maskW)prototypes=null;
        }
        List<Detection> found=new ArrayList<>();
        for(int i=0;i<count;i++){
            int base=i*channels;if(base+5>=values.length)break;
            float score=values[base+4];int classId=Math.round(values[base+5]);
            if(!Float.isFinite(score)||score<CONFIDENCE_THRESHOLD||classId<0||classId>=CLASSES.length)continue;
            Detection d=new Detection();d.classId=classId;d.score=score;
            d.nx1=clamp(values[base]/inputW,0,1);d.ny1=clamp(values[base+1]/inputH,0,1);
            d.nx2=clamp(values[base+2]/inputW,0,1);d.ny2=clamp(values[base+3]/inputH,0,1);
            d.x1=d.nx1*sourceW;d.y1=d.ny1*sourceH;d.x2=d.nx2*sourceW;d.y2=d.ny2*sourceH;
            if(d.x2<=d.x1||d.y2<=d.y1)continue;
            if(prototypes!=null&&channels>=6+maskChannels){
                d.coefficients=new float[maskChannels];
                for(int k=0;k<maskChannels;k++)d.coefficients[k]=values[base+6+k];
            }
            found.add(d);
        }
        Collections.sort(found,Comparator.comparingDouble((Detection d)->d.score).reversed());
        int limit=Math.min(MAX_DETECTIONS,found.size());
        for(int i=0;i<limit;i++){
            Detection d=found.get(i);JSObject item=new JSObject();
            item.put("text",CLASSES[d.classId]);item.put("classId",d.classId);item.put("confidence",d.score);
            JSArray box=new JSArray();box.put(d.x1);box.put(d.y1);box.put(d.x2);box.put(d.y2);item.put("box",box);
            if(prototypes!=null&&d.coefficients!=null){
                String mask=makeMaskPngBase64(d,prototypes,maskChannels,maskH,maskW);
                if(mask!=null){item.put("maskPngBase64",mask);item.put("maskWidth",maskW);item.put("maskHeight",maskH);}
            }
            result.put(item);
        }
    }

    private String makeMaskPngBase64(Detection d,float[] proto,int channels,int height,int width){
        Bitmap bitmap=null;
        try{
            int[] pixels=new int[width*height];
            int x1=Math.max(0,(int)Math.floor(d.nx1*width));
            int y1=Math.max(0,(int)Math.floor(d.ny1*height));
            int x2=Math.min(width,(int)Math.ceil(d.nx2*width));
            int y2=Math.min(height,(int)Math.ceil(d.ny2*height));
            for(int y=y1;y<y2;y++)for(int x=x1;x<x2;x++){
                int p=y*width+x;float logit=0;
                for(int k=0;k<channels;k++)logit+=d.coefficients[k]*proto[k*height*width+p];
                float probability=(float)(1.0/(1.0+Math.exp(-Math.max(-30,Math.min(30,logit)))));
                if(probability>=0.5f)pixels[p]=Color.WHITE;
            }
            bitmap=Bitmap.createBitmap(width,height,Bitmap.Config.ARGB_8888);
            bitmap.setPixels(pixels,0,width,0,0,width,height);
            ByteArrayOutputStream stream=new ByteArrayOutputStream();
            if(!bitmap.compress(Bitmap.CompressFormat.PNG,100,stream))return null;
            return Base64.encodeToString(stream.toByteArray(),Base64.NO_WRAP);
        }catch(Exception e){android.util.Log.e("WardrobeVision","Mask decode failed",e);return null;}
        finally{if(bitmap!=null)bitmap.recycle();}
    }

    private static float clamp(float value,float min,float max){return Math.max(min,Math.min(max,value));}
    private int flattenSize(Object v){if(v instanceof Number)return 1;if(v!=null&&v.getClass().isArray()){int n=0;for(int i=0;i<Array.getLength(v);i++)n+=flattenSize(Array.get(v,i));return n;}return 0;}
    private void flatten(Object v,float[] out,int[] pos){if(v instanceof Number){if(pos[0]<out.length)out[pos[0]++]=((Number)v).floatValue();return;}if(v!=null&&v.getClass().isArray())for(int i=0;i<Array.getLength(v);i++)flatten(Array.get(v,i),out,pos);}

    private static class Detection{
        int classId;float score,x1,y1,x2,y2,nx1,ny1,nx2,ny2;float[] coefficients;
    }
}
