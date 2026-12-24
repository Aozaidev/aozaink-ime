$ErrorActionPreference = "Stop"

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$rustCoreDir = Resolve-Path (Join-Path $scriptDir "..\rust-core")
$jniLibsDir = Join-Path $scriptDir "app\src\main\jniLibs"

# 1. Locate Android NDK
if (-not $env:ANDROID_NDK_HOME -or -not (Test-Path $env:ANDROID_NDK_HOME)) {
    $localSdkDir = $null
    $localPropsPath = Join-Path $scriptDir "local.properties"
    if (Test-Path $localPropsPath) {
        foreach ($line in Get-Content $localPropsPath) {
            if ($line -match '^\s*sdk\.dir\s*=\s*(.+)$') {
                $localSdkDir = $Matches[1].Trim().Replace('\\', '\').Replace('\:', ':')
                break
            }
        }
    }

    $sdkRoot = if ($env:ANDROID_HOME -and (Test-Path $env:ANDROID_HOME)) {
        $env:ANDROID_HOME
    } elseif ($env:ANDROID_SDK_ROOT -and (Test-Path $env:ANDROID_SDK_ROOT)) {
        $env:ANDROID_SDK_ROOT
    } elseif ($localSdkDir -and (Test-Path $localSdkDir)) {
        $localSdkDir
    } else {
        "D:\APP\Android\Sdk"
    }

    $ndkParent = Join-Path $sdkRoot "ndk"
    if (Test-Path $ndkParent) {
        $latestNdk = Get-ChildItem -Path $ndkParent -Directory | Sort-Object Name -Descending | Select-Object -First 1
        if ($latestNdk) {
            $env:ANDROID_NDK_HOME = $latestNdk.FullName
        }
    }
}

if (-not $env:ANDROID_NDK_HOME -or -not (Test-Path $env:ANDROID_NDK_HOME)) {
    Write-Error @"
Android NDK not found.
Please install it in Android Studio:
  Settings -> Languages & Frameworks -> Android SDK -> SDK Tools -> NDK (Side by side)
Then re-run .\build-rust.ps1
"@
    exit 1
}

Write-Host "Using ANDROID_NDK_HOME: $env:ANDROID_NDK_HOME"

# 2. Check cargo-ndk
if (-not (Get-Command cargo-ndk -ErrorAction SilentlyContinue)) {
    Write-Error @"
cargo-ndk not found. Install it with:
  cargo install cargo-ndk
"@
    exit 1
}

# 3. Check Rust Android targets
$installedTargets = rustup target list --installed
foreach ($target in @("x86_64-linux-android", "aarch64-linux-android")) {
    if ($installedTargets -notcontains $target) {
        Write-Host "Adding missing Rust target: $target"
        rustup target add $target
        if ($LASTEXITCODE -ne 0) {
            exit $LASTEXITCODE
        }
    }
}

# 4. Build both x86_64 (Android Studio Emulator) and arm64-v8a (Physical Phone)
New-Item -ItemType Directory -Force -Path $jniLibsDir | Out-Null

$toolsDir = Resolve-Path (Join-Path $scriptDir "../tools")
python (Join-Path $toolsDir "build_enc_assets.py") --key-only
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
python (Join-Path $toolsDir "gen_jni_register.py")
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Push-Location $rustCoreDir
try {
    Write-Host "Building librust_ime_core.so for x86_64 and arm64-v8a..."
    cargo ndk -t x86_64 -t arm64-v8a -o $jniLibsDir build --release
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
}
finally {
    Pop-Location
}

Write-Host "Build succeeded! Output libraries:"
Get-ChildItem -Path $jniLibsDir -Recurse -Filter "*.so" | ForEach-Object {
    Write-Host ("  {0} ({1:N0} bytes)" -f $_.FullName, $_.Length)
}
