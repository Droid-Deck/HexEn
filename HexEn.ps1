<#
.SYNOPSIS
    HexEn (Hexagon Neural Visual Enhancer) 1-click launcher, auto-bootstrapper, & BYO DLSS 5 onboarding wrapper.
.DESCRIPTION
    Zero-installer portable entrypoint:
      - Uses .venv\Scripts\python.exe if present; otherwise locates Python 3.11+ and automatically
        bootstraps a local .venv with requirements.txt on first run if numpy/Pillow/scipy are missing.
      - If a compiled Hexagon V81 bundle exists under models\ (or local results\), launches
        the real-time click-through DirectComposition overlay directly.
      - On a fresh folder with zero NVIDIA weights onboarded yet, launches the interactive
        BYO onboarding wizard (`scripts.onboard_dlss5`) so you can select your local
        `nvngx_dlssnr.dll` and compile your Hexagon V81 bundle in one step.
.EXAMPLE
    .\HexEn.ps1
    .\HexEn.ps1 --check
    .\HexEn.ps1 --onboard
    .\HexEn.ps1 --onboard "C:\path\to\nvngx_dlssnr.dll" --preset both
    .\HexEn.ps1 --title "Returnal" --sync --threads 8
    .\HexEn.ps1 --dist --zip
#>
param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$PassThruArgs
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RepoRoot

$NoBootstrap = $false
$CleanArgs = @()
if ($PassThruArgs) {
    foreach ($a in $PassThruArgs) {
        if ($a -eq "--no-bootstrap") {
            $NoBootstrap = $true
        } else {
            $CleanArgs += $a
        }
    }
}

function Resolve-HexEnPython {
    param([string]$RootDir, [bool]$SkipBootstrap)

    $VenvPy = Join-Path $RootDir ".venv\Scripts\python.exe"
    if (Test-Path $VenvPy) {
        return ,@($VenvPy, @())
    }

    $Candidates = @(
        @("py", @("-3.12")),
        @("py", @("-3")),
        @("python", @())
    )

    $FoundExe = $null
    $FoundPrefix = @()
    foreach ($cand in $Candidates) {
        $exe = $cand[0]
        $prefix = $cand[1]
        if (-not (Get-Command $exe -ErrorAction SilentlyContinue)) { continue }
        try {
            $verCheck = & $exe @prefix -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)" 2>$null
            if ($LASTEXITCODE -eq 0) {
                $FoundExe = $exe
                $FoundPrefix = $prefix
                break
            }
        } catch {
            continue
        }
    }

    if (-not $FoundExe) {
        Write-Error "Python 3.11+ (3.12+ recommended) was not found on PATH. Install Python for Windows from https://www.python.org/downloads/windows/ and re-run."
        exit 1
    }

    # If numpy, Pillow, and scipy are already available in the active Python, use it directly.
    & $FoundExe @FoundPrefix -c "import numpy, PIL, scipy" 2>$null
    if ($LASTEXITCODE -eq 0) {
        return ,@($FoundExe, $FoundPrefix)
    }

    if ($SkipBootstrap) {
        Write-Error "Required Python packages (numpy, Pillow, scipy) are not installed. Run: python -m venv .venv; .\.venv\Scripts\pip install -r requirements.txt"
        exit 1
    }

    $ReqPath = Join-Path $RootDir "requirements.txt"
    if (-not (Test-Path $ReqPath)) {
        Write-Error "Missing requirements.txt in $RootDir."
        exit 1
    }

    Write-Host "[HexEn] First-run setup: creating portable Python environment in .venv\ and installing requirements..." -ForegroundColor Cyan
    & $FoundExe @FoundPrefix -m venv (Join-Path $RootDir ".venv")
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $VenvPy)) {
        Write-Error "Failed to create .venv. Please create it manually: python -m venv .venv; .\.venv\Scripts\pip install -r requirements.txt"
        exit 1
    }
    & $VenvPy -m pip install --disable-pip-version-check -r $ReqPath
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Failed to install Python packages from requirements.txt. Check internet connectivity or run: .\.venv\Scripts\pip install -r requirements.txt"
        exit 1
    }
    Write-Host "[HexEn] Python environment ready (.venv\)." -ForegroundColor Green
    return ,@($VenvPy, @())
}

$PyResolved = Resolve-HexEnPython -RootDir $RepoRoot -SkipBootstrap $NoBootstrap
$Py = $PyResolved[0]
$PyPrefix = $PyResolved[1]

if ($CleanArgs.Length -gt 0) {
    $Cmd0 = $CleanArgs[0]
    if ($Cmd0 -eq "--check" -or $Cmd0 -eq "check") {
        $Rest = @($CleanArgs | Select-Object -Skip 1)
        & $Py @PyPrefix -m scripts.check_dependencies @Rest
        exit $LASTEXITCODE
    }
    if ($Cmd0 -eq "--qnn-session") {
        $Rest = @($CleanArgs | Select-Object -Skip 1)
        & $Py @PyPrefix -m scripts.benchmark_sustained_session --qnn-session @Rest
        exit $LASTEXITCODE
    }
    if ($Cmd0 -eq "--finish-preseta") {
        $Rest = @($CleanArgs | Select-Object -Skip 1)
        & $Py @PyPrefix -m scripts.finish_preseta_ladder @Rest
        exit $LASTEXITCODE
    }
    if ($Cmd0 -eq "--dist" -or $Cmd0 -eq "dist") {
        $Rest = @($CleanArgs | Select-Object -Skip 1)
        & $Py @PyPrefix -m scripts.build_portable_dist @Rest
        exit $LASTEXITCODE
    }
    if ($Cmd0 -eq "--onboard" -or $Cmd0 -eq "onboard") {
        $Rest = @()
        if ($CleanArgs.Length -gt 1) {
            if ($CleanArgs[1] -notlike "-*") {
                $Rest = @("--weights", $CleanArgs[1]) + @($CleanArgs | Select-Object -Skip 2)
            } else {
                $Rest = @($CleanArgs | Select-Object -Skip 1)
            }
        }
        & $Py @PyPrefix -m scripts.onboard_dlss5 @Rest
        exit $LASTEXITCODE
    }
}

$HasBundle = $false
$CandidateBins = @(
    (Join-Path $RepoRoot "models\dlss5_presetb_unified\context\context.bin"),
    (Join-Path $RepoRoot "models\dlss5_preseta_unified\context\context.bin"),
    (Join-Path $RepoRoot "results\teacher_hexagon_v35\v35_unified_ladder\context\context.bin"),
    (Join-Path $RepoRoot "results\teacher_hexagon_v35_preseta\v35_preseta_unified_ladder\context\context.bin")
)
foreach ($c in $CandidateBins) {
    if (Test-Path $c) { $HasBundle = $true; break }
}
if (-not $HasBundle -and (Test-Path (Join-Path $RepoRoot "models"))) {
    $AnyModel = Get-ChildItem (Join-Path $RepoRoot "models") -Directory -ErrorAction SilentlyContinue |
        Where-Object { Test-Path (Join-Path $_.FullName "context\context.bin") } |
        Select-Object -First 1
    if ($AnyModel) { $HasBundle = $true }
}

$SkipOnboardFlags = @("--build-only", "--list", "--help", "-h", "--config", "--model-dir", "--self-test")
$HasSkipOnboard = $false
foreach ($f in $SkipOnboardFlags) {
    if ($CleanArgs -contains $f) { $HasSkipOnboard = $true; break }
}

if (-not $HasBundle -and -not $HasSkipOnboard) {
    Write-Host "[HexEn] No compiled DLSS 5 Hexagon V81 bundle found yet — starting BYO onboarding wizard..." -ForegroundColor Cyan
    & $Py @PyPrefix -m scripts.onboard_dlss5 --launch
    exit $LASTEXITCODE
}

if ($CleanArgs.Length -eq 0) {
    & $Py @PyPrefix -m scripts.run_universal_overlay --sync --threads 8
} else {
    & $Py @PyPrefix -m scripts.run_universal_overlay @CleanArgs
}
exit $LASTEXITCODE
