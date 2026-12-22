# mot installer for Windows (PowerShell 5.1+).
#
# Downloads the pre-built release binary from GitHub, verifies it against the
# SHA-256 checksum published next to it, and installs mot.exe into ~\.local\bin.
#
# Environment:
#   MOT_VERSION      release tag to install, e.g. v0.1.0 (default: latest)
#   MOT_INSTALL_DIR  install directory (default: ~\.local\bin)
#   MOT_YES=1        skip the confirmation prompt
#   MOT_REPO         GitHub owner/repo (default: GuillemCastro/mot)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

$Repo = if ($env:MOT_REPO) { $env:MOT_REPO } else { 'GuillemCastro/mot' }
$Version = if ($env:MOT_VERSION) { $env:MOT_VERSION } else { 'latest' }
$InstallDir = if ($env:MOT_INSTALL_DIR) { $env:MOT_INSTALL_DIR } else { Join-Path $HOME '.local\bin' }
$GitHub = "https://github.com/$Repo"

function Fail([string]$Message) {
    throw "error: $Message"
}

function Confirm-Install {
    # Run from a file, $PSCommandPath is set; piped into iex (irm | iex) it is empty.
    if ($PSCommandPath) {
        Write-Host 'Warning:' -ForegroundColor Yellow -NoNewline
        Write-Host " this will download mot from GitHub and install it to $InstallDir\mot.exe"
        Write-Host ''
        Write-Host 'Safer alternatives:'
        Write-Host "  - download a binary:  $GitHub/releases"
        Write-Host "  - build with cargo:   cargo install --git $GitHub mot"
        Write-Host ''
    } else {
        Write-Host '============================== WARNING ==============================' -ForegroundColor Yellow
        Write-Host ''
        Write-Host 'Running scripts piped from the internet is unsafe.' -ForegroundColor Yellow
        Write-Host "Only continue if you trust $GitHub and have read this script."
        Write-Host ''
        Write-Host 'If you continue, this script will:'
        Write-Host '  1. download a pre-built mot release binary from GitHub'
        Write-Host '  2. check it against the SHA-256 checksum published with that release'
        Write-Host "  3. install it as $InstallDir\mot.exe"
        Write-Host ''
        Write-Host 'The checksum only detects a corrupted or altered download. It cannot help if'
        Write-Host 'the release itself, or this script, has been tampered with.'
        Write-Host ''
        Write-Host 'Safer alternatives (recommended):' -ForegroundColor Yellow
        Write-Host '  - Download a pre-built binary yourself from'
        Write-Host "        $GitHub/releases"
        Write-Host '    and verify its .sha256 file manually.'
        Write-Host '  - Build it from source with cargo:'
        Write-Host "        cargo install --git $GitHub mot"
        Write-Host ''
        Write-Host '=====================================================================' -ForegroundColor Yellow
        Write-Host ''
    }

    if ($env:MOT_YES -eq '1') {
        Write-Host 'MOT_YES=1 set, continuing without confirmation.'
        return
    }
    try {
        $answer = Read-Host 'Continue? [y/N]'
    } catch {
        Fail 'no interactive terminal available to confirm; re-run interactively or set MOT_YES=1'
    }
    if ($answer -notmatch '^(y|yes)$') { Fail 'aborted' }
}

function Get-Target {
    # Not RuntimeInformation::OSArchitecture: in Windows PowerShell 5.1 consoles
    # PSReadLine can shadow that type, and the property then reads as null.
    # PROCESSOR_ARCHITEW6432 is only set in emulated shells and names the real CPU.
    $arch = if ($env:PROCESSOR_ARCHITEW6432) { $env:PROCESSOR_ARCHITEW6432 } else { $env:PROCESSOR_ARCHITECTURE }
    if ($arch -ne 'AMD64') { Fail "unsupported architecture: $arch (see $GitHub/releases)" }
    return 'x86_64-pc-windows-msvc'
}

function Resolve-Version([string]$Requested) {
    if ($Requested -eq 'latest') {
        # The /releases/latest redirect avoids the rate-limited GitHub API.
        $req = [System.Net.HttpWebRequest]::Create("$GitHub/releases/latest")
        $req.AllowAutoRedirect = $false
        try {
            $resp = $req.GetResponse()
        } catch [System.Net.WebException] {
            $resp = $_.Exception.Response
            if (-not $resp) { Fail "could not resolve the latest release of $Repo" }
        }
        $location = $resp.Headers['Location']
        $resp.Close()
        if (-not $location) { Fail "could not resolve the latest release of $Repo" }
        $Requested = ($location -split '/')[-1]
    }
    if ($Requested -match '^\d') { $Requested = "v$Requested" }
    if ($Requested -notmatch '^v\d+\.\d+\.\d+[A-Za-z0-9._+-]*$') { Fail "unexpected release tag: $Requested" }
    return $Requested
}

Confirm-Install

# Windows PowerShell 5.1 may default to TLS versions GitHub rejects.
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

$target = Get-Target
$Version = Resolve-Version $Version
$asset = "mot-$Version-$target.exe"
$base = "$GitHub/releases/download/$Version"

$tmp = Join-Path ([System.IO.Path]::GetTempPath()) ("mot-install-" + [System.Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $tmp | Out-Null
try {
    Write-Host "Downloading $asset ($Version)..."
    $assetPath = Join-Path $tmp $asset
    $sumPath = "$assetPath.sha256"
    try {
        Invoke-WebRequest -UseBasicParsing -Uri "$base/$asset" -OutFile $assetPath
    } catch { Fail "download failed: $base/$asset" }
    try {
        Invoke-WebRequest -UseBasicParsing -Uri "$base/$asset.sha256" -OutFile $sumPath
    } catch { Fail "could not download checksum: $base/$asset.sha256" }

    $expected = ((Get-Content -LiteralPath $sumPath -TotalCount 1) -split '\s+')[0].ToLowerInvariant()
    if ($expected -notmatch '^[0-9a-f]{64}$') { Fail 'malformed checksum file' }

    $actual = (Get-FileHash -LiteralPath $assetPath -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actual -ne $expected) {
        Fail "checksum mismatch for $asset`n  expected: $expected`n  actual:   $actual"
    }
    Write-Host "Checksum OK (sha256 $actual)"

    New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
    $dest = Join-Path $InstallDir 'mot.exe'
    # A running mot.exe cannot be overwritten, but it can be renamed out of the way.
    if (Test-Path -LiteralPath $dest) {
        $old = "$dest.old"
        Remove-Item -LiteralPath $old -Force -ErrorAction SilentlyContinue
        Move-Item -LiteralPath $dest -Destination $old -Force
    }
    Move-Item -LiteralPath $assetPath -Destination $dest -Force
    Remove-Item -LiteralPath "$dest.old" -Force -ErrorAction SilentlyContinue

    Write-Host "Installed mot $Version to $dest"
    $paths = [Environment]::GetEnvironmentVariable('Path', 'User') -split ';' | ForEach-Object { $_.TrimEnd('\') }
    if ($paths -notcontains $InstallDir.TrimEnd('\')) {
        Write-Host "Note: $InstallDir is not in your PATH. Add it with:"
        Write-Host "  [Environment]::SetEnvironmentVariable('Path', [Environment]::GetEnvironmentVariable('Path', 'User') + ';$InstallDir', 'User')"
    }
} finally {
    Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue
}
