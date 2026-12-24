# Record the exact FFmpeg ABI required by an installed Windows native plugin pack.
param(
  [Parameter(Mandatory = $true)]
  [string]$SdkDir,
  [Parameter(Mandatory = $true)]
  [string]$FfmpegRoot
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true

$pluginDir = Join-Path $SdkDir "bin\kernels"
if (-not (Test-Path $pluginDir)) {
  throw "missing native plugin directory: $pluginDir"
}

$plugins = @(
  (Join-Path $pluginDir "liblmflow_audio_plugin.dll"),
  (Join-Path $pluginDir "liblmflow_video_plugin.dll")
)
foreach ($p in $plugins) {
  if (-not (Test-Path $p)) {
    throw "expected FFmpeg plugin not found: $p"
  }
}

$dumpbinExe = $null
$dumpbinCmd = Get-Command dumpbin -ErrorAction SilentlyContinue
if ($dumpbinCmd) {
  $dumpbinExe = $dumpbinCmd.Source
} else {
  $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
  if (Test-Path $vswhere) {
    $vsPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if ($vsPath) {
      $found = Get-ChildItem -Path "$vsPath\VC\Tools\MSVC" -Filter dumpbin.exe -Recurse -ErrorAction SilentlyContinue |
        Where-Object { $_.FullName -match 'Hostx64\\x64\\dumpbin\.exe$' } |
        Select-Object -First 1
      if ($found) { $dumpbinExe = $found.FullName }
    }
  }
}
if (-not $dumpbinExe) {
  throw "required dependency reader dumpbin.exe not found"
}

$headerSpecs = @(
  @{ Name = "libavformat";   Header = "include\libavformat\version_major.h";   Macro = "LIBAVFORMAT_VERSION_MAJOR" },
  @{ Name = "libavcodec";    Header = "include\libavcodec\version_major.h";    Macro = "LIBAVCODEC_VERSION_MAJOR" },
  @{ Name = "libavutil";     Header = "include\libavutil\version.h";           Macro = "LIBAVUTIL_VERSION_MAJOR" },
  @{ Name = "libavdevice";   Header = "include\libavdevice\version_major.h";   Macro = "LIBAVDEVICE_VERSION_MAJOR" },
  @{ Name = "libswresample"; Header = "include\libswresample\version_major.h"; Macro = "LIBSWRESAMPLE_VERSION_MAJOR" },
  @{ Name = "libswscale";    Header = "include\libswscale\version_major.h";    Macro = "LIBSWSCALE_VERSION_MAJOR" }
)

$lines = [System.Collections.Generic.List[string]]::new()
$lines.Add("LMFlow native FFmpeg plugin ABI manifest")
$lines.Add("platform: Windows x86_64")
$lines.Add("")
$lines.Add("Build-time header ABI majors:")
foreach ($spec in $headerSpecs) {
  $hPath = Join-Path $FfmpegRoot $spec.Header
  if (-not (Test-Path $hPath)) {
    throw "missing FFmpeg header: $hPath"
  }
  $text = Get-Content -Raw -Path $hPath
  if ($text -match ("#define\s+" + $spec.Macro + "\s+(\d+)")) {
    $lines.Add("  $($spec.Name)=$($Matches[1])")
  } else {
    throw "failed to parse $($spec.Macro) from $hPath"
  }
}

$lines.Add("")
$lines.Add("Required runtime shared libraries (exact ABI major required):")
foreach ($plugin in $plugins) {
  $lines.Add("  $(Split-Path -Leaf $plugin):")
  $raw = & $dumpbinExe /nologo /dependents $plugin
  $deps = $raw | ForEach-Object { $_.Trim() } | Where-Object {
    $_ -match '^(?i)(avformat|avcodec|avutil|avdevice|swresample|swscale)-\d+\.dll$'
  } | Sort-Object -Unique
  if (-not $deps -or $deps.Count -eq 0) {
    throw "no FFmpeg shared-library dependencies found in $plugin"
  }
  foreach ($d in $deps) {
    $lines.Add("    $d")
  }
}

$lines.Add("")
$lines.Add("Install runtime libraries with these exact ABI majors; FFmpeg >= 5.1 is only")
$lines.Add("the build-time minimum and does not guarantee runtime compatibility.")
$lines.Add("On Windows, set LMFLOW_FFMPEG_LIBRARY_DIR to the FFmpeg bin directory (or place the runtime DLLs beside lmflow.exe).")
$lines.Add("Python wheels use a separate runtime loader and are not covered by this manifest.")

$manifest = Join-Path $SdkDir "FFMPEG-ABI.txt"
[System.IO.File]::WriteAllLines($manifest, $lines, [System.Text.UTF8Encoding]::new($false))
Write-Host "wrote $manifest"
