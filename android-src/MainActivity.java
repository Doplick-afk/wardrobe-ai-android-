package com.wardrobeai.app;

import android.os.Bundle;
import com.getcapacitor.BridgeActivity;

public class MainActivity extends BridgeActivity {
    @Override
    public void onCreate(Bundle savedInstanceState) {
        registerPlugin(WardrobeVisionPlugin.class);
        super.onCreate(savedInstanceState);
    }
}