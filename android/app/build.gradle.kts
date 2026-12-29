import java.util.Properties

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

val keystorePropsFile = rootProject.file("keystore.properties")
val keystoreProps = Properties().apply {
    if (keystorePropsFile.isFile) {
        keystorePropsFile.inputStream().use { load(it) }
    }
}

val encAssetsDir = layout.buildDirectory.dir("generated/enc_assets")
val packScript = rootProject.file("../tools/build_enc_assets.py")

android {
    namespace = "com.rustime"
    compileSdk = 36

    defaultConfig {
        applicationId = "com.rustime"
        minSdk = 26
        targetSdk = 36
        versionCode = 117
        versionName = "0.6.6"
    }

    signingConfigs {
        if (keystorePropsFile.isFile) {
            create("release") {
                storeFile = rootProject.file(keystoreProps.getProperty("storeFile"))
                storePassword = keystoreProps.getProperty("storePassword")
                keyAlias = keystoreProps.getProperty("keyAlias")
                keyPassword = keystoreProps.getProperty("keyPassword")
                enableV1Signing = false
                enableV2Signing = true
                enableV3Signing = false
            }
        }
    }

    buildTypes {
        debug {
            ndk {
                abiFilters += listOf("x86_64", "arm64-v8a")
            }
        }
        release {
            isMinifyEnabled = true
            isShrinkResources = true
            if (keystorePropsFile.isFile) {
                signingConfig = signingConfigs.getByName("release")
            }
            ndk {
                abiFilters += listOf("arm64-v8a")
            }
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
        }
    }

    sourceSets.getByName("release").assets.srcDir(encAssetsDir.get().asFile)

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }

    buildFeatures {
        viewBinding = true
    }

    lint {
        checkReleaseBuilds = false
    }
}

val modelAssetNames = listOf(
    "swype/config.bin",
    "swype/model.safetensors",
    "swype/lexicon.tsv",
    "mixsingle4/config.bin",
    "mixsingle4/model.safetensors",
    "mixsingle4/vocab.json",
    "asr/small_spd/config.bin",
    "asr/small_spd/model.safetensors",
    "asr/vocab.json",
    "t9_spatial/t9_spatial_v3_fp16.safetensors",
)

tasks.register<Exec>("generateEncryptedReleaseAssets") {
    val outDir = encAssetsDir.get().asFile
    commandLine("python", packScript.absolutePath, "--out", outDir.absolutePath)
    inputs.file(packScript)
    val mainAssetDir = android.sourceSets.getByName("main").assets.srcDirs.first()
    inputs.files(modelAssetNames.map { rel -> File(mainAssetDir, rel) })
    outputs.dir(outDir)
}

tasks.matching { it.name == "mergeReleaseAssets" }.configureEach {
    dependsOn("generateEncryptedReleaseAssets")
}

tasks.matching { it.name.matches(Regex("merge.+Assets")) }.configureEach {
    doLast {
        val variantDir = name.removePrefix("merge").removeSuffix("Assets")
            .replaceFirstChar { it.lowercaseChar() }
        val mergedAssets = File(
            project.layout.buildDirectory.get().asFile,
            "intermediates/assets/$variantDir/$name",
        )
        val targets = mutableListOf(File(mergedAssets, "asr/base"))
        if (variantDir == "release") {
            targets += listOf(
                File(mergedAssets, "swype"),
                File(mergedAssets, "mixsingle4"),
                File(mergedAssets, "asr"),
                File(mergedAssets, "t9_spatial"),
            )
        }
        targets.forEach { if (it.exists()) it.deleteRecursively() }
    }
}

dependencies {
    implementation("androidx.core:core-ktx:1.15.0")
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("com.google.android.material:material:1.12.0")
}
