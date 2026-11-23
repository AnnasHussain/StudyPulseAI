package com.annas.studypulseai;

import android.content.Context;
import android.content.res.AssetFileDescriptor;
import org.tensorflow.lite.DataType;
import org.tensorflow.lite.Interpreter;
import java.io.FileInputStream;
import java.io.IOException;
import java.nio.MappedByteBuffer;
import java.nio.channels.FileChannel;
import java.util.Arrays;

/** Real bundled TFLite model inference: no rule-based or hardcoded class predictions. */
public final class PerformanceClassifier implements AutoCloseable {
    private final Interpreter interpreter;
    public static final String[] LABELS = {"Needs Support", "On Track", "Strong Performance"};

    public PerformanceClassifier(Context context) throws IOException {
        Interpreter temp = new Interpreter(loadModel(context),
                new Interpreter.Options().setNumThreads(2));
        if (!Arrays.equals(temp.getInputTensor(0).shape(), new int[]{1, 5})
                || !Arrays.equals(temp.getOutputTensor(0).shape(), new int[]{1, 3})
                || temp.getInputTensor(0).dataType() != DataType.FLOAT32
                || temp.getOutputTensor(0).dataType() != DataType.FLOAT32) {
            temp.close();
            throw new IOException("The model has unexpected input or output tensors.");
        }
        interpreter = temp;
    }

    private static MappedByteBuffer loadModel(Context context) throws IOException {
        try (AssetFileDescriptor fd = context.getAssets().openFd("student_performance.tflite");
             FileInputStream stream = new FileInputStream(fd.getFileDescriptor());
             FileChannel channel = stream.getChannel()) {
            return channel.map(FileChannel.MapMode.READ_ONLY,
                    fd.getStartOffset(), fd.getDeclaredLength());
        }
    }

    /** The scales match model_tools/train_export_model.py in exactly this order. */
    public Prediction predict(float studyBand, float failures, float absences, float g1, float g2) {
        float[][] input = {{studyBand / 4f, failures / 4f,
                absences / 93f, g1 / 20f, g2 / 20f}};
        float[][] output = new float[1][3];
        interpreter.run(input, output);
        int winner = 0;
        for (int i = 1; i < 3; i++) {
            if (output[0][i] > output[0][winner]) winner = i;
        }
        if (!Float.isFinite(output[0][winner]))
            throw new IllegalStateException("The AI model returned an invalid output.");
        return new Prediction(LABELS[winner], output[0][winner], winner);
    }

    @Override public void close() { interpreter.close(); }

    public static final class Prediction {
        public final String label;
        public final float modelScore;
        public final int category;
        Prediction(String label, float modelScore, int category) {
            this.label = label;
            this.modelScore = modelScore;
            this.category = category;
        }
    }
}
