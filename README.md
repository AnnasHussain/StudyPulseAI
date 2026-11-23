# StudyPulseAI Android Studio project

Open this folder (containing `settings.gradle`) in Android Studio with JDK 17 and SDK 35. It is the Java/XML Android source code for StudyPulse AI. The full assignment README is two levels up (`../../README.md`). The actual model is in `app/src/main/assets/student_performance.tflite`, and the reproducible Python training/FlatBuffer exporter is in `model_tools/`.

A real Android Gradle build and LiteRT runtime test have not yet been run in this environment. The official Gradle wrapper JAR was unavailable; use Android Studio's Gradle distribution setup or generate a Gradle 8.11.1 wrapper with an installed Gradle as described in the parent README. Do not claim device screenshots until they have actually been captured.
