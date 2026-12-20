import type { CapacitorConfig } from '@capacitor/cli';

const config: CapacitorConfig = {
  appId: 'com.wardrobeai.app',
  appName: 'WARDROBE AI',
  webDir: 'www',
  android: { allowMixedContent: false },
  plugins: {
    StatusBar: {
      overlaysWebView: false,
      style: 'LIGHT',
      backgroundColor: '#090909'
    }
  }
};

export default config;
