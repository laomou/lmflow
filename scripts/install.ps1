<#
.SYNOPSIS
  Official one-line installer for the LMFlow native CLI and C/C++ SDK on Windows x64.

.EXAMPLE
  irm https://lmflow-ai.github.io/lmflow/install.ps1 | iex

.EXAMPLE
  & ([scriptblock]::Create((irm https://lmflow-ai.github.io/lmflow/install.ps1))) -Version v0.10.0 -WithFfmpeg -AddToPath
#>
[CmdletBinding()]
param(
  [string]$Version = $(if ($env:LMFLOW_VERSION) { $env:LMFLOW_VERSION } else { "latest" }),
  [switch]$WithFfmpeg = ($env:LMFLOW_WITH_FFMPEG -eq "1"),
  [string]$Prefix = $(if ($env:LMFLOW_PREFIX) { $env:LMFLOW_PREFIX } else { Join-Path $env:LOCALAPPDATA "lmflow" }),
  [string]$BaseUrl = $env:LMFLOW_DOWNLOAD_BASE_URL,
  [switch]$SkipVerify = ($env:LMFLOW_SKIP_VERIFY -eq "1"),
  [switch]$AddToPath = ($env:LMFLOW_ADD_TO_PATH -eq "1")
)

$ErrorActionPreference = 'Stop'
$Repo = "lmflow-ai/lmflow"

$arch = [System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture.ToString()
if ($arch -ne "X64") {
  throw "Unsupported Windows architecture '$arch' (prebuilt Windows SDK targets x86_64 / X64)."
}

$target = if ($WithFfmpeg) { "windows-x86_64-ffmpeg" } else { "windows-x86_64" }

if ($Version -eq "latest") {
  if ($BaseUrl) {
    throw "-Version <tag> is required when -BaseUrl is set."
  }
  Write-Host "==> Resolving latest LMFlow release..."
  $release = Invoke-RestMethod -Uri "https://api.github.com/repos/$Repo/releases/latest" -Headers @{ "User-Agent" = "lmflow-installer" }
  $Version = $release.tag_name
  if (-not $Version) {
    throw "Could not determine latest release tag from GitHub API."
  }
}

if (-not $Version.StartsWith("v")) {
  $Version = "v$Version"
}

$archive = "lmflow-$Version-$target.zip"
if ($BaseUrl) {
  $cleanBase = $BaseUrl.TrimEnd('/')
  $archiveUrl = "$cleanBase/$archive"
  $sumsUrl = "$cleanBase/SHA256SUMS.txt"
} else {
  $archiveUrl = "https://github.com/$Repo/releases/download/$Version/$archive"
  $sumsUrl = "https://github.com/$Repo/releases/download/$Version/SHA256SUMS.txt"
}

$tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("lmflow-install-" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null

try {
  $archivePath = Join-Path $tmpDir $archive
  Write-Host "==> Downloading $archive..."
  Invoke-WebRequest -Uri $archiveUrl -OutFile $archivePath

  if (-not $SkipVerify) {
    Write-Host "==> Verifying SHA-256 checksum..."
    $sumsPath = Join-Path $tmpDir "SHA256SUMS.txt"
    Invoke-WebRequest -Uri $sumsUrl -OutFile $sumsPath
    $expected = $null
    foreach ($line in Get-Content $sumsPath) {
      if ($line -match '^\s*([0-9a-fA-F]{64})\s+\*?(.+?)\s*$') {
        if ($Matches[2] -eq $archive) {
          $expected = $Matches[1].ToLowerInvariant()
          break
        }
      }
    }
    if (-not $expected) {
      throw "$archive not found in SHA256SUMS.txt"
    }
    $actual = (Get-FileHash -Path $archivePath -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actual -ne $expected) {
      throw "SHA-256 mismatch for $archive`n  expected: $expected`n  actual:   $actual"
    }
    Write-Host "    SHA-256 verified: $actual"
  }

  $stageDir = Join-Path $tmpDir "extract"
  Expand-Archive -Path $archivePath -DestinationPath $stageDir -Force
  $extractedRoot = Join-Path $stageDir "lmflow-$Version-$target"
  if (-not (Test-Path $extractedRoot)) {
    $extractedRoot = (Get-ChildItem -Path $stageDir -Directory | Select-Object -First 1).FullName
  }
  if (-not $extractedRoot -or -not (Test-Path (Join-Path $extractedRoot "bin\lmflow.exe"))) {
    throw "Downloaded archive did not contain bin\lmflow.exe"
  }

  Write-Host "==> Installing LMFlow $Version ($target) into $Prefix..."
  New-Item -ItemType Directory -Path $Prefix -Force | Out-Null
  foreach ($stale in @("bin\kernels", "include\lmflow", "lib\cmake\lmflow")) {
    $p = Join-Path $Prefix $stale
    if (Test-Path $p) { Remove-Item -Path $p -Recurse -Force }
  }
  Copy-Item -Path (Join-Path $extractedRoot "*") -Destination $Prefix -Recurse -Force

  $binDir = Join-Path $Prefix "bin"
  $exe = Join-Path $binDir "lmflow.exe"
  $verOut = & $exe --version
  Write-Host "==> Installed: $verOut"
  Write-Host "    Binary:  $exe"
  Write-Host "    SDK:     $Prefix (pass -DCMAKE_PREFIX_PATH=$Prefix to CMake)"

  if ($AddToPath) {
    $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
    $entries = @()
    if ($userPath) { $entries = $userPath -split ';' | Where-Object { $_ -ne '' } }
    if ($entries -notcontains $binDir) {
      $newPath = (($entries + $binDir) -join ';')
      [Environment]::SetEnvironmentVariable("Path", $newPath, "User")
      Write-Host "    Added $binDir to your User PATH (open a new shell to pick it up)."
    }
  } else {
    Write-Host ""
    Write-Host "Add LMFlow to your PATH for this session:"
    Write-Host "  `$env:Path = `"$binDir;`$env:Path`""
  }

  if ($WithFfmpeg -and (Test-Path (Join-Path $Prefix "FFMPEG-ABI.txt"))) {
    Write-Host ""
    Write-Host "FFmpeg plugin variant installed. Ensure FFmpeg 7.x shared DLLs (avutil-59.dll etc.) are on PATH."
    Write-Host "See ABI requirements in: $(Join-Path $Prefix 'FFMPEG-ABI.txt')"
  }
} finally {
  if (Test-Path $tmpDir) {
    Remove-Item -Path $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
  }
}
