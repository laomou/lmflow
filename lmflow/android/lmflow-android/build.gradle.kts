import groovy.json.JsonOutput
import groovy.json.JsonSlurper
import java.io.File
import java.util.zip.ZipEntry
import java.util.zip.ZipFile
import java.util.zip.ZipOutputStream

plugins {
    id("com.android.library")
    id("org.jetbrains.kotlin.android")
    id("maven-publish")
    id("signing")
}

// Resolve LMFlow version from root CMakeLists.txt unless overridden via -PlmflowVersion=...
fun resolveLmflowVersion(): String {
    providers.gradleProperty("lmflowVersion").orNull?.let { if (it.isNotBlank()) return it.trim() }
    val rootCmake = rootProject.projectDir.resolve("../../CMakeLists.txt")
    if (rootCmake.isFile) {
        val match = Regex("""project\s*\(\s*lmflow\s+VERSION\s+([0-9]+\.[0-9]+\.[0-9]+(?:[-+][A-Za-z0-9.]+)?)""")
            .find(rootCmake.readText())
        if (match != null) return match.groupValues[1]
    }
    return "0.10.0"
}

val lmflowVersion: String = resolveLmflowVersion()
val lmflowGroup: String = providers.gradleProperty("lmflowGroup").orNull ?: "io.github.lmflow-ai"
val lmflowAndroidSdkDir: String = providers.gradleProperty("lmflowAndroidSdkDir").orNull
    ?: System.getenv("LMFLOW_ANDROID_SDK_DIR")
    ?: rootProject.projectDir.resolve(".sdk/android-arm64").absolutePath
val lmflowNdkVersion: String? = providers.gradleProperty("lmflowNdkVersion").orNull
val prefabHeadersDir: File = File(lmflowAndroidSdkDir, "include")

android {
    namespace = "dev.lmflow"
    compileSdk = 35
    if (!lmflowNdkVersion.isNullOrBlank()) {
        ndkVersion = lmflowNdkVersion
    }

    defaultConfig {
        minSdk = 24
        consumerProguardFiles("consumer-rules.pro")

        ndk {
            abiFilters += "arm64-v8a"
        }

        externalNativeBuild {
            cmake {
                arguments += listOf(
                    "-DANDROID_STL=c++_static",
                    "-DANDROID_CPP_FEATURES=rtti exceptions",
                    "-DLMFLOW_ANDROID_SDK_DIR=${File(lmflowAndroidSdkDir).absolutePath}",
                )
                targets += listOf("lmflow", "lmflow_jni")
            }
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
        }
    }

    buildFeatures {
        prefabPublishing = true
    }

    prefab {
        create("lmflow") {
            headers = prefabHeadersDir.absolutePath
            libraryName = "liblmflow"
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

    publishing {
        singleVariant("release") {
            withSourcesJar()
            withJavadocJar()
        }
    }
}

// liblmflow.so links a private static libc++ hidden by `lmflow_exports.map` (`local: *;`) and
// exports strictly pure-C ABI symbols (`lmflow_*`). Setting `"stl": "none"` in Prefab's
// abi.json (per the Prefab C-API shared-library specification) lets downstream Android apps
// link `lmflow-android::lmflow` regardless of whether they use `c++_static`, `c++_shared`, or `none`.
@Suppress("UNCHECKED_CAST")
fun rewritePrefabStlToNone(aarFile: File) {
    if (!aarFile.isFile) return
    val tmp = File(aarFile.parentFile, "${aarFile.name}.tmp")
    ZipFile(aarFile).use { zip ->
        ZipOutputStream(tmp.outputStream().buffered()).use { out ->
            val entries = zip.entries()
            while (entries.hasMoreElements()) {
                val entry = entries.nextElement()
                val newEntry = ZipEntry(entry.name)
                if (entry.time != -1L) newEntry.time = entry.time
                out.putNextEntry(newEntry)
                if (!entry.isDirectory) {
                    if (entry.name.startsWith("prefab/modules/lmflow/libs/") && entry.name.endsWith("/abi.json")) {
                        val parsed = JsonSlurper().parseText(zip.getInputStream(entry).reader().readText())
                            as MutableMap<String, Any?>
                        parsed["stl"] = "none"
                        val updated = JsonOutput.prettyPrint(JsonOutput.toJson(parsed)) + "\n"
                        out.write(updated.toByteArray(Charsets.UTF_8))
                    } else {
                        zip.getInputStream(entry).use { it.copyTo(out) }
                    }
                }
                out.closeEntry()
            }
        }
    }
    if (!tmp.renameTo(aarFile)) {
        tmp.copyTo(aarFile, overwrite = true)
        tmp.delete()
    }
}

tasks.configureEach {
    if (name == "bundleReleaseAar" || name == "bundleDebugAar") {
        doLast {
            outputs.files.filter { it.extension == "aar" }.forEach { aar ->
                rewritePrefabStlToNone(aar)
            }
        }
    }
}

afterEvaluate {
    publishing {
        publications {
            create<MavenPublication>("release") {
                groupId = lmflowGroup
                artifactId = "lmflow-android"
                version = lmflowVersion
                from(components["release"])

                pom {
                    name.set("LMFlow Android SDK")
                    description.set("Dataflow-graph compute engine for Android: Prefab C/C++ headers, arm64-v8a native engine with bundled kernels, and Kotlin graph wrapper.")
                    url.set("https://github.com/lmflow-ai/lmflow")
                    licenses {
                        license {
                            name.set("Apache-2.0")
                            url.set("https://www.apache.org/licenses/LICENSE-2.0.txt")
                        }
                    }
                    developers {
                        developer {
                            id.set("lmflow-ai")
                            name.set("LMFlow Maintainers")
                            url.set("https://github.com/lmflow-ai")
                        }
                    }
                    scm {
                        url.set("https://github.com/lmflow-ai/lmflow")
                        connection.set("scm:git:https://github.com/lmflow-ai/lmflow.git")
                        developerConnection.set("scm:git:ssh://git@github.com:lmflow-ai/lmflow.git")
                    }
                }
            }
        }
        repositories {
            maven {
                name = "localStaging"
                url = uri(layout.buildDirectory.dir("maven-repo"))
            }
        }
    }

    val signingKey = providers.gradleProperty("signingInMemoryKey").orNull
        ?: System.getenv("SIGNING_KEY")
    val signingPassword = providers.gradleProperty("signingInMemoryKeyPassword").orNull
        ?: System.getenv("SIGNING_PASSWORD")
    val signingKeyId = providers.gradleProperty("signingInMemoryKeyId").orNull
        ?: System.getenv("SIGNING_KEY_ID")
    if (!signingKey.isNullOrBlank()) {
        signing {
            if (!signingKeyId.isNullOrBlank()) {
                useInMemoryPgpKeys(signingKeyId, signingKey, signingPassword ?: "")
            } else {
                useInMemoryPgpKeys(signingKey, signingPassword ?: "")
            }
            sign(publishing.publications["release"])
        }
    }
}
