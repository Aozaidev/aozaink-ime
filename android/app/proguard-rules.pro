# Keep JNI native bridge methods and data classes invoked/parsed across native boundary
-keep class com.rustime.NativeIme {
    *;
}
-keepclassmembers class com.rustime.NativeIme {
    native <methods>;
}
-keep class com.rustime.ImeState { *; }
-keep class com.rustime.HwDecodeState { *; }
-keep class com.rustime.RustImeService { *; }
-keep class com.rustime.HandwritingCanvasView { *; }
-keep class com.rustime.SwypeTrailView { *; }
