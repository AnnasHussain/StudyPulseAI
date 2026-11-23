package com.annas.studypulseai;

import android.app.Activity;
import android.content.Intent;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;

/** A short branded splash, not part of the back stack after launch. */
public class SplashActivity extends Activity {
    private final Handler handler = new Handler(Looper.getMainLooper());
    private final Runnable openMain = () -> {
        startActivity(new Intent(SplashActivity.this, MainActivity.class));
        finish();
    };
    @Override protected void onCreate(Bundle state) {
        super.onCreate(state);
        setContentView(R.layout.activity_splash);
        handler.postDelayed(openMain, 1500L);
    }
    @Override protected void onDestroy() {
        handler.removeCallbacks(openMain);
        super.onDestroy();
    }
}
