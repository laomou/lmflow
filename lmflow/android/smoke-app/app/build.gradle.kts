plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

val lmflowVersion = providers.gradleProperty("lmflowVersion").orElse("0.10.0").get()
val smokeStl = providers.gradleProperty("smokeStl").orElse("c++_shared").get()
val configuredNdkVersion = providers.gradleProperty("lmflowNdkVersion").orNull

android {
    namespace = "dev.lmflow.smoke"
    compileSdk = 35
    if (!configuredNdkVersion.isNullOrBlank()) {
        ndkVersion = configuredNdkVersion
    }

    defaultConfig {
        applicationId = "dev.lmflow.smoke"
        minSdk = 24
        targetSdk = 35
        versionCode = 1
        versionName = "1.0"

        ndk {
            abiFilters += listOf("arm64-v8a")
        }
        externalNativeBuild {
            cmake {
                arguments += listOf("-DANDROID_STL=$smokeStl")
            }
        }
    }

    buildFeatures {
        prefab = true
    }

    packaging {
        jniLibs {
            pickFirsts += "**/liblmflow.so"
        }
    }

    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.22.1"
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }
}

dependencies {
    // 1-line LMFlow dependency (brings Kotlin dev.lmflow.* + Prefab C++ headers & liblmflow.so)
    implementation("io.github.lmflow-ai:lmflow-android:$lmflowVersion")
}
