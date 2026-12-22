pluginManagement {
    repositories {
        google()
        mavenCentral()
        gradlePluginPortal()
    }
}
dependencyResolutionManagement {
    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
    repositories {
        val localRepo = providers.gradleProperty("lmflowMavenRepo").orNull
            ?: file("../lmflow-android/build/maven-repo").absolutePath
        maven { url = file(localRepo).toURI() }
        google()
        mavenCentral()
    }
}
rootProject.name = "lmflow-prefab-smoke"
include(":app")
