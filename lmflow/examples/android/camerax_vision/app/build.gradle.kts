import java.net.URI
import java.security.MessageDigest

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

val lmflowSdkVersion: String = providers.gradleProperty("lmflowSdkVersion").orElse("0.7.0").get()
val lmflowSdkSha256: String = providers.gradleProperty("lmflowSdkSha256").orElse("").get()
val externalSdkOverride: String? =
    providers.gradleProperty("lmflowSdkDir").orNull
        ?: System.getenv("LMFLOW_SDK_DIR")?.takeIf { it.isNotBlank() }

val managedSdkParentDir = layout.projectDirectory.dir(".lmflow-sdk").asFile
val managedSdkDir = managedSdkParentDir.resolve("lmflow-v${lmflowSdkVersion}-android-arm64")
val resolvedSdkDir = externalSdkOverride?.let { file(it) } ?: managedSdkDir

val downloadLmflowSdk by tasks.registering {
    group = "lmflow"
    description = "Downloads and unpacks the prebuilt LMFlow android-arm64 native SDK tarball."

    outputs.dir(resolvedSdkDir)
    onlyIf {
        if (externalSdkOverride != null) {
            check(resolvedSdkDir.resolve("lib/cmake/lmflow/lmflowConfig.cmake").exists()) {
                "Configured LMFLOW_SDK_DIR '${resolvedSdkDir}' is missing lib/cmake/lmflow/lmflowConfig.cmake"
            }
            false
        } else {
            !managedSdkDir.resolve("lib/cmake/lmflow/lmflowConfig.cmake").exists()
        }
    }

    doLast {
        managedSdkParentDir.mkdirs()
        val archiveName = "lmflow-v${lmflowSdkVersion}-android-arm64.tar.gz"
        val archiveFile = managedSdkParentDir.resolve(archiveName)
        val url = "https://github.com/lmflow-ai/lmflow/releases/download/v${lmflowSdkVersion}/${archiveName}"

        if (!archiveFile.exists()) {
            logger.lifecycle("Downloading LMFlow Android SDK from {}", url)
            URI(url).toURL().openStream().use { input ->
                archiveFile.outputStream().use { output -> input.copyTo(output) }
            }
        }

        if (lmflowSdkSha256.isNotBlank()) {
            val digest = MessageDigest.getInstance("SHA-256")
            archiveFile.inputStream().use { input ->
                val buf = ByteArray(65536)
                while (true) {
                    val read = input.read(buf)
                    if (read <= 0) break
                    digest.update(buf, 0, read)
                }
            }
            val actual = digest.digest().joinToString("") { "%02x".format(it) }
            check(actual.equals(lmflowSdkSha256, ignoreCase = true)) {
                "SHA-256 mismatch for ${archiveFile.name}: expected ${lmflowSdkSha256}, got ${actual}"
            }
        }

        copy {
            from(tarTree(resources.gzip(archiveFile)))
            into(managedSdkParentDir)
        }
        check(managedSdkDir.resolve("lib/cmake/lmflow/lmflowConfig.cmake").exists()) {
            "Extracted SDK at ${managedSdkDir} is missing lib/cmake/lmflow/lmflowConfig.cmake"
        }
    }
}

android {
    namespace = "dev.lmflow.camerax"
    compileSdk = 35
    providers.gradleProperty("lmflowNdkVersion").orNull?.takeIf { it.isNotBlank() }?.let {
        ndkVersion = it
    }

    defaultConfig {
        applicationId = "dev.lmflow.camerax"
        minSdk = 24
        targetSdk = 35
        versionCode = 2
        versionName = "0.7.0"

        ndk {
            abiFilters += listOf("arm64-v8a")
        }

        externalNativeBuild {
            cmake {
                arguments += listOf(
                    "-DANDROID_STL=c++_static",
                    "-DLMFLOW_SDK_DIR=${resolvedSdkDir.absolutePath}",
                )
            }
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro",
            )
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }

    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.22.1"
        }
    }

    buildFeatures {
        viewBinding = true
    }
}

tasks.matching {
    it.name.startsWith("configureCMake") || it.name.startsWith("buildCMake")
}.configureEach {
    dependsOn(downloadLmflowSdk)
}

dependencies {
    implementation("androidx.core:core-ktx:1.15.0")
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("androidx.activity:activity-ktx:1.9.3")
    implementation("androidx.lifecycle:lifecycle-viewmodel-ktx:2.8.7")
    implementation("androidx.lifecycle:lifecycle-runtime-ktx:2.8.7")
    implementation("androidx.constraintlayout:constraintlayout:2.2.0")
    implementation("com.google.android.material:material:1.12.0")

    val cameraXVersion = "1.4.1"
    implementation("androidx.camera:camera-core:${cameraXVersion}")
    implementation("androidx.camera:camera-camera2:${cameraXVersion}")
    implementation("androidx.camera:camera-lifecycle:${cameraXVersion}")
    implementation("androidx.camera:camera-view:${cameraXVersion}")
}
