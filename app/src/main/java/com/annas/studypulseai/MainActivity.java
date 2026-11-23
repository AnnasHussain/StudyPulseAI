package com.annas.studypulseai;

import android.app.Activity;
import android.os.Bundle;
import android.view.View;
import android.widget.Button;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.Spinner;
import android.widget.TextView;
import java.io.IOException;
import java.util.Locale;

/** Main form: validates values, calls the real model, shows a clear result. */
public class MainActivity extends Activity {
    private EditText g1Field, g2Field, absencesField;
    private Spinner studyField, failureField;
    private LinearLayout resultCard;
    private TextView resultTitle, resultScore, resultInfo, errorText;
    private ProgressBar scoreBar;
    private PerformanceClassifier classifier;

    @Override protected void onCreate(Bundle state) {
        super.onCreate(state);
        setContentView(R.layout.activity_main);
        g1Field = findViewById(R.id.grade1);
        g2Field = findViewById(R.id.grade2);
        absencesField = findViewById(R.id.absences);
        studyField = findViewById(R.id.studyTime);
        failureField = findViewById(R.id.failures);
        resultCard = findViewById(R.id.resultCard);
        resultTitle = findViewById(R.id.resultTitle);
        resultScore = findViewById(R.id.resultScore);
        resultInfo = findViewById(R.id.resultInfo);
        errorText = findViewById(R.id.errorText);
        scoreBar = findViewById(R.id.scoreBar);

        try {
            classifier = new PerformanceClassifier(getApplicationContext());
        } catch (IOException | RuntimeException error) {
            showError("AI model could not be loaded. Check the .tflite asset and LiteRT dependency.");
        }
        Button predict = findViewById(R.id.predictButton);
        Button example = findViewById(R.id.exampleButton);
        Button reset = findViewById(R.id.resetButton);
        predict.setOnClickListener(v -> predictPerformance());
        example.setOnClickListener(v -> loadExample());
        reset.setOnClickListener(v -> resetForm());
    }

    private void predictPerformance() {
        resultCard.setVisibility(View.GONE);
        errorText.setVisibility(View.GONE);
        if (classifier == null) {
            showError("AI model is unavailable on this device.");
            return;
        }
        Float first = parseGrade(g1Field, "First period grade");
        if (first == null) return;
        Float second = parseGrade(g2Field, "Second period grade");
        if (second == null) return;
        Integer absences = parseAbsences();
        if (absences == null) return;
        int study = studyField.getSelectedItemPosition() + 1;
        int failures = failureField.getSelectedItemPosition();
        try {
            PerformanceClassifier.Prediction prediction = classifier.predict(
                    study, failures, absences, first, second);
            resultTitle.setText(prediction.label);
            resultScore.setText(String.format(Locale.US, "Model score: %.1f%%",
                    prediction.modelScore * 100f));
            scoreBar.setProgress(Math.round(prediction.modelScore * 100f));
            switch (prediction.category) {
                case 0:
                    resultInfo.setText("This example resembles records that may need additional academic support.");
                    break;
                case 1:
                    resultInfo.setText("This example resembles students with mid-range final grades.");
                    break;
                default:
                    resultInfo.setText("This example resembles records with comparatively strong final grades.");
                    break;
            }
            resultCard.setVisibility(View.VISIBLE);
        } catch (RuntimeException error) {
            showError("Prediction failed. Please try again or inspect Logcat.");
        }
    }

    private Float parseGrade(EditText field, String title) {
        String raw = field.getText().toString().trim();
        if (raw.isEmpty()) { field.setError("Required"); showError("Enter " + title + "."); return null; }
        try {
            float value = Float.parseFloat(raw);
            if (!Float.isFinite(value) || value < 0f || value > 20f) {
                field.setError("Use 0 to 20"); showError(title + " must be between 0 and 20."); return null;
            }
            return value;
        } catch (NumberFormatException e) {
            field.setError("Enter a number"); showError("Enter a valid number for " + title + "."); return null;
        }
    }

    private Integer parseAbsences() {
        String raw = absencesField.getText().toString().trim();
        if (raw.isEmpty()) { absencesField.setError("Required"); showError("Enter school absences."); return null; }
        try {
            int value = Integer.parseInt(raw);
            if (value < 0 || value > 93) {
                absencesField.setError("Use 0 to 93"); showError("Absences must be between 0 and 93."); return null;
            }
            return value;
        } catch (NumberFormatException e) {
            absencesField.setError("Enter a whole number"); showError("Enter a whole number for absences."); return null;
        }
    }

    private void showError(String text) {
        errorText.setText(text);
        errorText.setVisibility(View.VISIBLE);
    }

    private void loadExample() {
        g1Field.setText("13");
        g2Field.setText("14");
        absencesField.setText("4");
        studyField.setSelection(1);
        failureField.setSelection(0);
        resultCard.setVisibility(View.GONE);
        errorText.setVisibility(View.GONE);
    }

    private void resetForm() {
        g1Field.setText("");
        g2Field.setText("");
        absencesField.setText("");
        studyField.setSelection(0);
        failureField.setSelection(0);
        resultCard.setVisibility(View.GONE);
        errorText.setVisibility(View.GONE);
    }

    @Override protected void onDestroy() {
        if (classifier != null) classifier.close();
        super.onDestroy();
    }
}
