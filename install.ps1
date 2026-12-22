param(
    [switch]$PreRelease,
    [string]$InstallDir = $env:MESH_LLM_INSTALL_DIR,
    [string]$Flavor,
    [switch]$NoPathUpdate,
    [switch]$NoSetup,
    [switch]$SkipPluginInstall,
    [switch]$NoShortcut,
    [switch]$NoTray,
    [switch]$Help
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

$Repo = if ($env:MESH_LLM_INSTALL_REPO) { $env:MESH_LLM_INSTALL_REPO } else { "Mesh-LLM/mesh-llm" }
$ReleaseUrlBase = $env:MESH_LLM_INSTALL_URL_BASE
$ComposedProductMinVersion = [System.Version]::Parse("0.75.0")

function Test-Truthy {
    param([string]$Value)

    if (-not $Value) {
        return $false
    }

    return @("1", "true", "yes", "on") -contains $Value.Trim().ToLowerInvariant()
}

if (Test-Truthy $env:MESH_LLM_INSTALL_PRERELEASE) {
    $PreRelease = $true
}

if (Test-Truthy $env:MESH_LLM_INSTALL_NO_SHORTCUT) {
    $NoShortcut = $true
}

if (Test-Truthy $env:MESH_LLM_INSTALL_NO_TRAY) {
    $NoTray = $true
}

# The icon release this installer runs, pinned with the SHA-256 of its exe so
# that every icon update is a reviewed change to this script. The digest is
# the one GitHub's release metadata gives for the asset.
$TrayRepo = "Mesh-LLM/mesh-llm-tray"
$TrayVersion = "v0.2.2"
$TraySha256 = "bda66c35404fd59ed1f7482dfb6d5332b7488a30494ef3943da70ee3bea1ae10"
$TrayExeName = "mesh-llm-tray.exe"
$TrayRecordName = "mesh-llm-tray.path"

$RequireChecksum = Test-Truthy $env:MESH_LLM_REQUIRE_CHECKSUM

if (-not $Flavor -and $env:MESH_LLM_INSTALL_FLAVOR) {
    $Flavor = $env:MESH_LLM_INSTALL_FLAVOR
}

if (-not $InstallDir) {
    $localAppData = if ($env:LOCALAPPDATA) { $env:LOCALAPPDATA } else { Join-Path $HOME "AppData\Local" }
    $InstallDir = Join-Path $localAppData "mesh-llm\bin"
}

function Show-Usage {
    @"
Usage: install.ps1 [-PreRelease] [-InstallDir <DIR>] [-Flavor <FLAVOR>] [-NoPathUpdate] [-NoSetup] [-SkipPluginInstall] [-NoShortcut] [-NoTray]

Options:
  -PreRelease             Install the latest published GitHub prerelease instead of the latest stable release.
  -InstallDir <DIR>       Install directory. Defaults to %LOCALAPPDATA%\mesh-llm\bin.
  -Flavor <FLAVOR>        Legacy compatibility flag. The installer installs the matching Windows product bundle, including its packaged runtime; ``mesh-llm.exe setup`` may select another compatible runtime.
  -NoPathUpdate           Do not add the install directory to the user Path.
  -NoSetup                Do not run ``mesh-llm.exe setup``; print the exact command instead. Setup offers the plugin catalog's recommended set (capsules, openai-endpoint) once the host is installed.
  -SkipPluginInstall      Pass --skip-plugin-install to ``mesh-llm.exe setup``, so it installs no optional plugins.
  -NoShortcut             Do not add the MeshLLM Start menu shortcut, which opens the console and starts the node when it is not running.
  -NoTray                 Do not install the MeshLLM notification-area icon (Mesh-LLM/mesh-llm-tray), which shows the node's state and opens, starts and stops it.
  -Help                   Show this help text.

Environment overrides:
  MESH_LLM_INSTALL_DIR
  MESH_LLM_INSTALL_FLAVOR
  MESH_LLM_INSTALL_PRERELEASE=1
  MESH_LLM_INSTALL_REPO=Mesh-LLM/mesh-llm
  MESH_LLM_REQUIRE_CHECKSUM=1
  MESH_LLM_INSTALL_NO_SHORTCUT=1
  MESH_LLM_INSTALL_START_MENU_DIR (folder for the shortcut; defaults to the user's Start menu Programs folder)
  MESH_LLM_INSTALL_NO_TRAY=1
"@
}

if ($Help) {
    Show-Usage
    exit 0
}

function Get-WindowsTarget {
    if (Test-Truthy $env:MESH_LLM_INSTALL_TEST_ALLOW_NONWINDOWS) {
        return "x86_64-pc-windows-msvc"
    }

    if (-not $IsWindows -and $PSVersionTable.PSEdition -eq "Core") {
        throw "install.ps1 only supports native Windows. Use install.sh on macOS or Linux."
    }

    # Win32_Processor reports the native processor even when x64 Windows
    # PowerShell on ARM64 reports X64 through RuntimeInformation.
    $processor = Get-CimInstance -ClassName Win32_Processor -ErrorAction SilentlyContinue | Select-Object -First 1
    switch ($processor.Architecture) {
        9 { return "x86_64-pc-windows-msvc" }
        12 { return "aarch64-pc-windows-msvc" }
    }

    $arch = [string][System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture
    if ($env:PROCESSOR_ARCHITEW6432) {
        $arch = $env:PROCESSOR_ARCHITEW6432
    } elseif (-not $arch) {
        $arch = $env:PROCESSOR_ARCHITECTURE
    }

    switch ($arch) {
        { $_ -in @("X64", "AMD64", "X86_64") } { return "x86_64-pc-windows-msvc" }
        { $_ -in @("ARM64", "AARCH64") } { return "aarch64-pc-windows-msvc" }
        default { throw "unsupported Windows architecture: $arch. Published Windows release bundles target x86_64 and ARM64." }
    }
}

function Get-GitHubHeaders {
    $headers = @{
        "Accept" = "application/vnd.github+json"
        "X-GitHub-Api-Version" = "2022-11-28"
        "User-Agent" = "mesh-llm-installer"
    }
    if ($env:GITHUB_TOKEN) {
        $headers["Authorization"] = "Bearer $env:GITHUB_TOKEN"
    } elseif ($env:GH_TOKEN) {
        $headers["Authorization"] = "Bearer $env:GH_TOKEN"
    }
    return $headers
}

function Get-LatestPrereleaseTag {
    $apiUrl = "https://api.github.com/repos/$Repo/releases?per_page=20"
    $releases = Invoke-RestMethod -Uri $apiUrl -Headers (Get-GitHubHeaders)
    foreach ($release in $releases) {
        if ($release.prerelease -and -not $release.draft) {
            return $release.tag_name
        }
    }
    throw "could not find a published prerelease for $Repo"
}

function Join-UrlPath {
    param(
        [string]$Base,
        [string]$Child
    )

    if ($Base.EndsWith("/")) {
        return "$Base$Child"
    }
    return "$Base/$Child"
}

function Get-ReleaseUrl {
    param([string]$Asset)

    if ($ReleaseUrlBase) {
        return Join-UrlPath -Base $ReleaseUrlBase -Child $Asset
    }

    if ($PreRelease) {
        $tag = Get-LatestPrereleaseTag
        return "https://github.com/$Repo/releases/download/$tag/$Asset"
    }

    return "https://github.com/$Repo/releases/latest/download/$Asset"
}

function Get-ChecksumUrl {
    param([string]$Url)
    return "$Url.sha256"
}

function Read-ExpectedSha256 {
    param([string]$Path)

    $content = Get-Content -Path $Path -Raw
    $match = [regex]::Match($content, "[A-Fa-f0-9]{64}")
    if (-not $match.Success) {
        throw "checksum sidecar did not contain a SHA-256 digest: $Path"
    }
    return $match.Value.ToLowerInvariant()
}

function Test-MissingChecksumResponse {
    param([object]$ErrorRecord)

    $response = $ErrorRecord.Exception.Response
    if (-not $response) {
        return $ErrorRecord.Exception -is [System.Net.WebException]
    }

    $statusCode = [int]$response.StatusCode
    return $statusCode -eq 404 -or $statusCode -eq 410
}

function Assert-DownloadedFileChecksum {
    param(
        [string]$Path,
        [string]$Url,
        [bool]$RequireSidecar = $RequireChecksum,
        [int]$TimeoutSec = 0
    )

    $checksumPath = "$Path.sha256"
    $checksumUrl = Get-ChecksumUrl $Url
    try {
        Invoke-WebRequest -Uri $checksumUrl -OutFile $checksumPath -TimeoutSec $TimeoutSec
    } catch {
        if (Test-Path $checksumPath) {
            Remove-Item $checksumPath -Force
        }
        if (Test-MissingChecksumResponse $_) {
            if ($RequireSidecar) {
                throw "checksum sidecar is required but missing: $checksumUrl"
            }
            Write-Warning "Checksum sidecar not found; continuing without archive verification: $checksumUrl"
            return
        }
        throw "could not download checksum sidecar: $checksumUrl"
    }

    $expected = Read-ExpectedSha256 $checksumPath
    $actual = (Get-FileHash -Path $Path -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actual -ne $expected) {
        throw "checksum mismatch for $(Split-Path -Leaf $Path): expected $expected, got $actual"
    }
    Write-Host "Verified checksum: $(Split-Path -Leaf $Path)"
}

function Write-FlavorCompatibilityWarning {
    if (-not $Flavor) {
        return
    }

    $legacyFlavor = $Flavor.Trim().ToLowerInvariant()
    if (-not $legacyFlavor) {
        return
    }

    Write-Warning "Ignoring legacy -Flavor '$legacyFlavor'. The Windows installer installs the matching Windows product bundle and its packaged runtime; run ``mesh-llm.exe setup`` to select the recommended runtime."
}

function Get-StaleBinaryNames {
    @(
        "mesh-llm.exe",
        "mesh-llm-cpu.exe",
        "mesh-llm-cuda.exe",
        "mesh-llm-cuda-blackwell.exe",
        "mesh-llm-rocm.exe",
        "mesh-llm-vulkan.exe",
        "rpc-server.exe",
        "llama-server.exe",
        "llama-moe-split.exe"
    )
}

function Remove-StaleBinaries {
    New-Item -ItemType Directory -Path $InstallDir -Force | Out-Null
    foreach ($name in Get-StaleBinaryNames) {
        if ($name -eq "mesh-llm.exe") {
            continue
        }
        $path = Join-Path $InstallDir $name
        # A directory under a stale binary name would make Remove-Item ask
        # whether to recurse, a prompt in an interactive install and a
        # localized error otherwise. Stop with the same message everywhere.
        if (Test-Path -LiteralPath $path -PathType Container) {
            throw "stale binary path is a directory, remove it and run the installer again: $path"
        }
        if (Test-Path $path) {
            Remove-Item $path -Force
        }
    }
}

function Convert-HexToBytes {
    param([string]$Hex)

    $bytes = New-Object byte[] ($Hex.Length / 2)
    for ($index = 0; $index -lt $bytes.Length; $index++) {
        $bytes[$index] = [Convert]::ToByte($Hex.Substring($index * 2, 2), 16)
    }
    return $bytes
}

function Convert-UInt64ToBigEndianBytes {
    param([UInt64]$Value)

    $bytes = [BitConverter]::GetBytes($Value)
    if ([BitConverter]::IsLittleEndian) {
        [Array]::Reverse($bytes)
    }
    return $bytes
}

function Update-Sha256Bytes {
    param(
        [System.Security.Cryptography.HashAlgorithm]$Hasher,
        [byte[]]$Bytes
    )

    if ($Bytes.Length -eq 0) {
        return
    }
    [void]$Hasher.TransformBlock($Bytes, 0, $Bytes.Length, $Bytes, 0)
}

function Complete-Sha256 {
    param([System.Security.Cryptography.HashAlgorithm]$Hasher)

    [void]$Hasher.TransformFinalBlock([byte[]]@(), 0, 0)
    return ([System.BitConverter]::ToString($Hasher.Hash).Replace("-", "")).ToLowerInvariant()
}

function Get-DeterministicTreeSha256 {
    param([string]$Path)

    $hasher = [System.Security.Cryptography.SHA256]::Create()
    try {
        $pathSeparators = [char[]]@(
            [System.IO.Path]::DirectorySeparatorChar,
            [System.IO.Path]::AltDirectorySeparatorChar
        )
        $root = (Resolve-Path -LiteralPath $Path).ProviderPath.TrimEnd($pathSeparators)
        $filesByRelativePath = @{}
        foreach ($file in Get-ChildItem -LiteralPath $Path -Recurse -File) {
            $relative = $file.FullName.Substring($root.Length).TrimStart($pathSeparators) -replace '\\', '/'
            $filesByRelativePath[$relative] = $file.FullName
        }
        [string[]]$relativePaths = @($filesByRelativePath.Keys)
        [Array]::Sort($relativePaths, [StringComparer]::Ordinal)
        foreach ($relative in $relativePaths) {
            $relativeBytes = [System.Text.Encoding]::UTF8.GetBytes($relative)
            $relativeLength = Convert-UInt64ToBigEndianBytes ([UInt64]$relativeBytes.Length)
            $fileDigest = Convert-HexToBytes ((Get-FileHash -LiteralPath $filesByRelativePath[$relative] -Algorithm SHA256).Hash.ToLowerInvariant())
            Update-Sha256Bytes -Hasher $hasher -Bytes $relativeLength
            Update-Sha256Bytes -Hasher $hasher -Bytes $relativeBytes
            Update-Sha256Bytes -Hasher $hasher -Bytes $fileDigest
        }
        return Complete-Sha256 -Hasher $hasher
    } finally {
        $hasher.Dispose()
    }
}

function Assert-JsonProperty {
    param(
        [object]$Object,
        [string]$Name,
        [string]$Label
    )

    if (-not $Object -or -not ($Object.PSObject.Properties.Name -contains $Name)) {
        throw "product-manifest.json missing $Label"
    }
    return $Object.$Name
}

function Assert-StringField {
    param(
        [object]$Value,
        [string]$Label
    )

    if ($Value -isnot [string] -or -not $Value) {
        throw "product-manifest.json field $Label must be a non-empty string"
    }
    return $Value
}

function Assert-Sha256Field {
    param(
        [object]$Value,
        [string]$Label
    )

    $digest = Assert-StringField -Value $Value -Label $Label
    if ($digest -cnotmatch '^[0-9a-f]{64}$') {
        throw "product-manifest.json field $Label must be a lowercase SHA-256 digest"
    }
    return $digest
}

function Assert-SafeRelativePath {
    param(
        [string]$Path,
        [string]$Label
    )

    if (-not $Path -or [System.IO.Path]::IsPathRooted($Path) -or $Path.Contains("\")) {
        throw "product-manifest.json field $Label must be a safe relative POSIX path"
    }
    $parts = $Path.Split('/')
    foreach ($part in $parts) {
        if (-not $part -or $part -eq "." -or $part -eq "..") {
            throw "product-manifest.json field $Label must be a safe relative POSIX path"
        }
    }
    return $Path
}

function Assert-ProductBundle {
    param([string]$BundleDir)

    $productManifestSource = Join-Path $BundleDir "product-manifest.json"
    $runtimeRoot = Join-Path $BundleDir "native-runtimes"
    $hasProductManifest = Test-Path $productManifestSource -PathType Leaf
    $hasRuntimeRoot = Test-Path $runtimeRoot -PathType Container
    if (-not $hasProductManifest -and -not $hasRuntimeRoot) {
        $legacyHost = Join-Path $BundleDir "mesh-llm.exe"
        if (-not (Test-Path $legacyHost -PathType Leaf)) {
            throw "legacy release archive did not contain mesh-llm.exe"
        }
        $versionOutput = (& $legacyHost --version 2>&1 | Out-String).Trim()
        if ($LASTEXITCODE -ne 0 -or $versionOutput -notmatch '^mesh-llm\s+(?<version>\d+\.\d+\.\d+)') {
            throw "cannot verify legacy release version before install: $versionOutput"
        }
        $legacyVersion = [System.Version]::Parse($Matches.version)
        if ($legacyVersion -ge $ComposedProductMinVersion) {
            throw "MeshLLM $legacyVersion requires product-manifest.json and native-runtimes (contract floor: v$ComposedProductMinVersion)"
        }
        Write-Warning "Installing supported legacy MeshLLM $legacyVersion archive without a composed native runtime bundle"
        return [PSCustomObject]@{ IsLegacy = $true; HostSource = $legacyHost }
    }
    if (-not $hasProductManifest -or -not $hasRuntimeRoot) {
        throw "release archive must contain both product-manifest.json and native-runtimes"
    }

    $manifest = Get-Content -Path $productManifestSource -Raw | ConvertFrom-Json
    $schemaVersion = Assert-JsonProperty -Object $manifest -Name "schema_version" -Label "schema_version"
    if ([int]$schemaVersion -ne 2) {
        throw "product-manifest.json schema_version must be 2"
    }
    $contract = Assert-StringField -Value (Assert-JsonProperty -Object $manifest -Name "contract" -Label "contract") -Label "contract"
    if ($contract -ne "mesh-llm-product-v2") {
        throw "product-manifest.json contract must be mesh-llm-product-v2"
    }
    [void](Assert-StringField -Value (Assert-JsonProperty -Object $manifest -Name "mesh_version" -Label "mesh_version") -Label "mesh_version")
    [void](Assert-StringField -Value (Assert-JsonProperty -Object $manifest -Name "backend" -Label "backend") -Label "backend")

    $hostArtifact = Assert-JsonProperty -Object $manifest -Name "host" -Label "host"
    $hostPath = Assert-SafeRelativePath -Path (Assert-StringField -Value (Assert-JsonProperty -Object $hostArtifact -Name "path" -Label "host.path") -Label "host.path") -Label "host.path"
    if ($hostPath -ne "mesh-llm.exe") {
        throw "product-manifest.json host.path must be mesh-llm.exe"
    }
    $hostSha256 = Assert-Sha256Field -Value (Assert-JsonProperty -Object $hostArtifact -Name "sha256" -Label "host.sha256") -Label "host.sha256"
    $hostSource = Join-Path $BundleDir $hostPath
    if (-not (Test-Path $hostSource -PathType Leaf)) {
        throw "product-manifest.json referenced host path was not found: $hostPath"
    }
    $actualHostSha256 = (Get-FileHash -Path $hostSource -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actualHostSha256 -ne $hostSha256) {
        throw "host.sha256 mismatch: expected $hostSha256, got $actualHostSha256"
    }

    $runtime = Assert-JsonProperty -Object $manifest -Name "runtime" -Label "runtime"
    $runtimeId = Assert-StringField -Value (Assert-JsonProperty -Object $runtime -Name "id" -Label "runtime.id") -Label "runtime.id"
    $runtimePath = Assert-SafeRelativePath -Path (Assert-StringField -Value (Assert-JsonProperty -Object $runtime -Name "path" -Label "runtime.path") -Label "runtime.path") -Label "runtime.path"
    $runtimeSha256 = Assert-Sha256Field -Value (Assert-JsonProperty -Object $runtime -Name "sha256" -Label "runtime.sha256") -Label "runtime.sha256"
    $runtimeManifestSha256 = Assert-Sha256Field -Value (Assert-JsonProperty -Object $runtime -Name "manifest_sha256" -Label "runtime.manifest_sha256") -Label "runtime.manifest_sha256"
    $runtimeParts = $runtimePath.Split('/')
    if ($runtimeParts.Length -ne 2 -or $runtimeParts[0] -ne "native-runtimes" -or $runtimeParts[1] -ne $runtimeId) {
        throw "product-manifest.json runtime.path must be native-runtimes/$runtimeId"
    }
    $runtimeSource = Join-Path $BundleDir $runtimePath
    if (-not (Test-Path $runtimeSource -PathType Container)) {
        throw "product-manifest.json referenced runtime path was not found: $runtimePath"
    }
    $runtimeChildren = @(Get-ChildItem -LiteralPath $runtimeRoot)
    if ($runtimeChildren.Count -ne 1 -or -not $runtimeChildren[0].PSIsContainer -or $runtimeChildren[0].Name -ne $runtimeId) {
        throw "release archive must contain exactly one selected native runtime tree"
    }
    $runtimeManifestSource = Join-Path $runtimeSource "manifest.json"
    if (-not (Test-Path $runtimeManifestSource -PathType Leaf)) {
        throw "product-manifest.json referenced runtime manifest was not found: $runtimePath/manifest.json"
    }
    $actualRuntimeManifestSha256 = (Get-FileHash -Path $runtimeManifestSource -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actualRuntimeManifestSha256 -ne $runtimeManifestSha256) {
        throw "runtime.manifest_sha256 mismatch: expected $runtimeManifestSha256, got $actualRuntimeManifestSha256"
    }
    $actualRuntimeSha256 = Get-DeterministicTreeSha256 -Path $runtimeSource
    if ($actualRuntimeSha256 -ne $runtimeSha256) {
        throw "runtime.sha256 mismatch: expected $runtimeSha256, got $actualRuntimeSha256"
    }

    return [PSCustomObject]@{
        IsLegacy = $false
        HostSource = $hostSource
        RuntimeId = $runtimeId
        RuntimeSource = $runtimeSource
        ProductManifestSource = $productManifestSource
        HostImportsSource = Join-Path $BundleDir "host-imports.json"
    }
}

function Remove-InstallStagingPath {
    param([string]$Path)

    if (Test-Path $Path) {
        Remove-Item $Path -Recurse -Force
    }
}

# Move an entry whole, or leave it where it was. When something holds a file of
# a directory, Move-Item goes on file by file and stops half way, with the
# directory split between the two places.
function Move-InstallEntry {
    param(
        [string]$Source,
        [string]$Destination
    )

    $isNew = -not (Test-Path $Destination)
    try {
        Move-Item -Path $Source -Destination $Destination -Force
    } catch {
        if ($isNew -and (Test-Path $Destination -PathType Container)) {
            $root = (Get-Item $Destination -Force).FullName
            foreach ($file in @(Get-ChildItem $root -Recurse -File -Force)) {
                $back = Join-Path $Source $file.FullName.Substring($root.Length + 1)
                New-Item -ItemType Directory -Path (Split-Path $back -Parent) -Force | Out-Null
                Move-Item -LiteralPath $file.FullName -Destination $back -Force
            }
            Remove-Item $root -Recurse -Force
        }
        throw
    }
}

function Move-IfExists {
    param(
        [string]$Source,
        [string]$Destination
    )

    if (Test-Path $Source) {
        Move-InstallEntry -Source $Source -Destination $Destination
        return $true
    }
    return $false
}

# Swap one entry for its backup. What was in its place is set aside, and comes
# back if the backup cannot be moved. Without a backup, it is only set aside.
function Switch-InstallEntry {
    param(
        [string]$Backup,
        [string]$Destination,
        [string]$Aside
    )

    $hasCurrent = Test-Path $Destination
    if ($hasCurrent) {
        Remove-InstallStagingPath -Path $Aside
        Move-InstallEntry -Source $Destination -Destination $Aside
    }
    if (-not (Test-Path $Backup)) {
        return
    }
    try {
        Move-InstallEntry -Source $Backup -Destination $Destination
    } catch {
        if ($hasCurrent) {
            Move-InstallEntry -Source $Aside -Destination $Destination
        }
        throw
    }
}

# Undo a failed install. Only what this run replaced is touched: an entry with a
# backup gets it back, and an entry that is new goes away.
#
# A version only works whole: the executable, its runtime and the manifest that
# ties them. If something holds a part and the previous version cannot go back
# whole, the new one goes in whole instead, and the next install replaces it.
function Restore-InstallBackup {
    param(
        [object]$Paths,
        [string[]]$Installed
    )

    $names = @("Runtime", "MeshBinary", "ProductManifest", "HostImports")
    $done = @()
    try {
        foreach ($name in $names) {
            $destination = $Paths."${name}Destination"
            $backup = $Paths."${name}Backup"
            if ((Test-Path $backup) -or $Installed -contains $destination) {
                Switch-InstallEntry -Backup $backup -Destination $destination -Aside $Paths."${name}Staging"
                $done += $name
            }
        }
        return
    } catch {
        Write-Warning "Could not put the previous version back, so the new one stays until the next install. $($_.Exception.Message)"
    }
    try {
        foreach ($name in $names) {
            $staging = $Paths."${name}Staging"
            if ((Test-Path $staging) -or $done -contains $name) {
                Switch-InstallEntry -Backup $staging -Destination $Paths."${name}Destination" -Aside $Paths."${name}Backup"
            }
        }
    } catch {
        Write-Warning "Could not keep the new version whole either. $($_.Exception.Message)"
        # Without its manifest, the next install sees the cut and repairs it.
        if (Test-Path $Paths.ProductManifestBackup) {
            Remove-InstallStagingPath -Path $Paths.ProductManifestDestination
        }
    }
}

# What is left here is not used by any version, so it must not fail the install.
function Clear-InstallStaging {
    param([object]$Paths)

    foreach ($name in @("MeshBinary", "Runtime", "ProductManifest", "HostImports")) {
        $path = $Paths."${name}Staging"
        try {
            Remove-InstallStagingPath -Path $path
        } catch {
            Write-Warning "Could not remove $path; the next install will. $($_.Exception.Message)"
        }
    }
}

# An install that was cut short can leave the only copy of an entry in its
# backup. Put the previous version back, whole, before anything else can fail.
# Every version has an executable, a runtime and a manifest, so one of them that
# is only in its backup shows the cut. host-imports.json is optional: without
# it, nothing tells a cut from a version that has none.
function Restore-InterruptedInstall {
    param([object]$Paths)

    $entries = @("MeshBinary", "Runtime", "ProductManifest")
    $cutShort = @($entries | Where-Object {
        (Test-Path $Paths."${_}Backup") -and -not (Test-Path $Paths."${_}Destination")
    })
    if (-not $cutShort) {
        return
    }
    # What is missing goes back last: until everything else is done, it keeps the
    # cut visible to the next install if this one stops here.
    $others = @("HostImports") + @($entries | Where-Object { $cutShort -notcontains $_ })
    try {
        foreach ($name in $others + $cutShort) {
            if (Test-Path $Paths."${name}Backup") {
                Switch-InstallEntry -Backup $Paths."${name}Backup" -Destination $Paths."${name}Destination" -Aside $Paths."${name}Staging"
            }
        }
        Clear-InstallStaging -Paths $Paths
    } catch {
        throw "An earlier install was cut short, and the previous version could not be put back in $InstallDir. If MeshLLM is running, stop it and try again. $($_.Exception.Message)"
    }
}

function Remove-InstallBackups {
    param([object]$Paths)

    Remove-InstallStagingPath -Path $Paths.MeshBinaryBackup
    Remove-InstallStagingPath -Path $Paths.RuntimeBackup
    Remove-InstallStagingPath -Path $Paths.ProductManifestBackup
    Remove-InstallStagingPath -Path $Paths.HostImportsBackup
}

function Stage-IncomingBundle {
    param(
        [object]$Bundle,
        [object]$Paths
    )

    try {
        Copy-Item -Path $Bundle.HostSource -Destination $Paths.MeshBinaryStaging -Force
        New-Item -ItemType Directory -Path $Paths.RuntimeStaging -Force | Out-Null
        Copy-Item -Path $Bundle.RuntimeSource -Destination (Join-Path $Paths.RuntimeStaging $Bundle.RuntimeId) -Recurse -Force
        Copy-Item -Path $Bundle.ProductManifestSource -Destination $Paths.ProductManifestStaging -Force
        if (Test-Path $Bundle.HostImportsSource -PathType Leaf) {
            Copy-Item -Path $Bundle.HostImportsSource -Destination $Paths.HostImportsStaging -Force
        }
    } catch {
        Remove-InstallStagingPath -Path $Paths.MeshBinaryStaging
        Remove-InstallStagingPath -Path $Paths.RuntimeStaging
        Remove-InstallStagingPath -Path $Paths.ProductManifestStaging
        Remove-InstallStagingPath -Path $Paths.HostImportsStaging
        throw
    }
}

function Install-MeshBinary {
    param([string]$BundleDir)

    $paths = [PSCustomObject]@{
        MeshBinaryDestination = Join-Path $InstallDir "mesh-llm.exe"
        RuntimeDestination = Join-Path $InstallDir "native-runtimes"
        ProductManifestDestination = Join-Path $InstallDir "product-manifest.json"
        HostImportsDestination = Join-Path $InstallDir "host-imports.json"
        MeshBinaryStaging = Join-Path $InstallDir "mesh-llm.exe.incoming"
        RuntimeStaging = Join-Path $InstallDir "native-runtimes.incoming"
        ProductManifestStaging = Join-Path $InstallDir "product-manifest.json.incoming"
        HostImportsStaging = Join-Path $InstallDir "host-imports.json.incoming"
        MeshBinaryBackup = Join-Path $InstallDir "mesh-llm.exe.backup"
        RuntimeBackup = Join-Path $InstallDir "native-runtimes.backup"
        ProductManifestBackup = Join-Path $InstallDir "product-manifest.json.backup"
        HostImportsBackup = Join-Path $InstallDir "host-imports.json.backup"
    }
    Restore-InterruptedInstall -Paths $paths

    $bundle = Assert-ProductBundle -BundleDir $BundleDir

    New-Item -ItemType Directory -Path $InstallDir -Force | Out-Null
    if ($bundle.IsLegacy) {
        $incoming = Join-Path $InstallDir "mesh-llm.exe.incoming"
        $destination = Join-Path $InstallDir "mesh-llm.exe"
        $backup = Join-Path $InstallDir "mesh-llm.exe.backup"
        Remove-InstallStagingPath -Path $incoming
        try {
            Copy-Item -Path $bundle.HostSource -Destination $incoming -Force
            [void](Move-IfExists -Source $destination -Destination $backup)
            Move-InstallEntry -Source $incoming -Destination $destination
        } catch {
            if (-not (Test-Path $destination)) {
                [void](Move-IfExists -Source $backup -Destination $destination)
            }
            throw
        } finally {
            Remove-InstallStagingPath -Path $incoming
        }
        try {
            Remove-InstallStagingPath -Path $backup
        } catch {
            Write-Warning "Could not remove the previous version in $backup. $($_.Exception.Message)"
        }
        return
    }
    # The process of the previous version holds its backup until it stops.
    try {
        Remove-InstallStagingPath -Path $paths.MeshBinaryStaging
        Remove-InstallStagingPath -Path $paths.RuntimeStaging
        Remove-InstallStagingPath -Path $paths.ProductManifestStaging
        Remove-InstallStagingPath -Path $paths.HostImportsStaging
        Remove-InstallBackups -Paths $paths
    } catch {
        throw "Could not install to $InstallDir. If MeshLLM is running, stop it and try again. $($_.Exception.Message)"
    }

    Stage-IncomingBundle -Bundle $bundle -Paths $paths

    $hostImportsDestination = $paths.HostImportsDestination
    $installed = @()
    try {
        [void](Move-IfExists -Source $paths.MeshBinaryDestination -Destination $paths.MeshBinaryBackup)
        [void](Move-IfExists -Source $paths.RuntimeDestination -Destination $paths.RuntimeBackup)
        [void](Move-IfExists -Source $paths.ProductManifestDestination -Destination $paths.ProductManifestBackup)
        [void](Move-IfExists -Source $paths.HostImportsDestination -Destination $paths.HostImportsBackup)

        Move-InstallEntry -Source $paths.MeshBinaryStaging -Destination $paths.MeshBinaryDestination
        $installed += $paths.MeshBinaryDestination
        Move-InstallEntry -Source $paths.RuntimeStaging -Destination $paths.RuntimeDestination
        $installed += $paths.RuntimeDestination
        if ((Test-Truthy $env:MESH_LLM_INSTALL_TEST_ALLOW_NONWINDOWS) -and (Test-Truthy $env:MESH_LLM_INSTALL_TEST_FAIL_AFTER_RUNTIME_REPLACE)) {
            throw "test requested failure after runtime replacement"
        }
        Move-InstallEntry -Source $paths.ProductManifestStaging -Destination $paths.ProductManifestDestination
        $installed += $paths.ProductManifestDestination
        if (Test-Path $paths.HostImportsStaging) {
            Move-InstallEntry -Source $paths.HostImportsStaging -Destination $paths.HostImportsDestination
            $installed += $paths.HostImportsDestination
        } else {
            if (Test-Path $paths.HostImportsDestination) {
                Remove-Item $hostImportsDestination -Force
            }
        }
    } catch {
        Restore-InstallBackup -Paths $paths -Installed $installed
        throw "Could not install to $InstallDir. If MeshLLM is running, stop it and try again. $($_.Exception.Message)"
    } finally {
        Clear-InstallStaging -Paths $paths
    }
    # The new version is in place: a backup that cannot be removed, because a
    # scanner or the old process holds it, must not undo the install.
    try {
        Remove-InstallBackups -Paths $paths
    } catch {
        Write-Warning "Could not remove the previous version; the next install will. If MeshLLM is running, restart it to use the new version. $($_.Exception.Message)"
    }
    Remove-StaleBinaries
}

function Add-InstallDirToPath {
    if ($NoPathUpdate) {
        return $false
    }

    $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
    $parts = @()
    if ($userPath) {
        $parts = $userPath -split ";"
    }

    foreach ($part in $parts) {
        if ($part.TrimEnd([char]'\') -ieq $InstallDir.TrimEnd([char]'\')) {
            return $false
        }
    }

    $newPath = if ($userPath) { "$InstallDir;$userPath" } else { $InstallDir }
    [Environment]::SetEnvironmentVariable("Path", $newPath, "User")
    $env:Path = "$InstallDir;$env:Path"
    Write-Host "Added $InstallDir to your user Path."
    Write-Host "Open a new PowerShell session before running mesh-llm from PATH."
    return $true
}

$ConsoleLauncherName = "mesh-llm-console.ps1"
# The first release whose `mesh-llm uninstall` removes the shortcut and its
# launcher. An older bundle would leave a shortcut to a deleted launcher behind.
$StartMenuMinimumVersion = [version]"0.81.0"

# Run by the Start menu shortcut: open the console, starting the node first when
# it is not answering. The node starts through the `mesh-llm` scheduled task when
# `setup` installed it for this copy, else with the command that task runs. The
# second line records the shortcut, so `mesh-llm uninstall` removes the one this
# copy created and no other.
$ConsoleLauncherScript = @'
# Opens the MeshLLM console for the mesh-llm.exe beside this script.
# Start menu shortcut: __MESH_LLM_START_MENU_SHORTCUT__
$ErrorActionPreference = 'Stop'
$mesh = Join-Path $PSScriptRoot 'mesh-llm.exe'
$console = 'http://127.0.0.1:3131/'

function Test-Console {
    try {
        Invoke-WebRequest -Uri ($console + 'api/status') -UseBasicParsing -TimeoutSec 2 | Out-Null
        return $true
    } catch {
        return $false
    }
}

# The `mesh-llm` task starts this copy only when setup registered it from this
# directory: setup runs the task in the binary's own directory.
function Test-TaskRunsThisCopy {
    $xml = $null
    try {
        $ErrorActionPreference = 'SilentlyContinue'
        $xml = (& schtasks.exe /Query /TN mesh-llm /XML 2>$null) -join "`n"
        if ($LASTEXITCODE -ne 0) { return $false }
    } catch {
        return $false
    }
    try {
        $directory = ([xml]$xml).Task.Actions.Exec.WorkingDirectory
    } catch {
        return $false
    }
    if (-not $directory) { return $false }
    $directory = [Environment]::ExpandEnvironmentVariables($directory).TrimEnd('\')
    return [string]::Equals($directory, $PSScriptRoot.TrimEnd('\'), [StringComparison]::OrdinalIgnoreCase)
}

function Show-Failure([string]$Message) {
    Add-Type -AssemblyName PresentationFramework
    [System.Windows.MessageBox]::Show($Message, 'MeshLLM') | Out-Null
}

if (-not (Test-Console)) {
    if (Test-TaskRunsThisCopy) {
        # Start-Process, not &: with 'Stop', Windows PowerShell turns the stderr
        # of a failed run into a terminating error.
        $run = Start-Process -FilePath schtasks.exe -ArgumentList '/Run', '/TN', 'mesh-llm' -WindowStyle Hidden -Wait -PassThru
        if ($run.ExitCode -ne 0) {
            Show-Failure "MeshLLM's background task did not start (schtasks exit code $($run.ExitCode)). Run 'mesh-llm status' in PowerShell to see why."
            exit 1
        }
    } else {
        Start-Process -FilePath $mesh -ArgumentList 'serve' -WindowStyle Hidden
    }
    $deadline = (Get-Date).AddSeconds(90)
    while ((Get-Date) -lt $deadline -and -not (Test-Console)) {
        Start-Sleep -Seconds 1
    }
}

if (Test-Console) {
    Start-Process $console
} else {
    Show-Failure "MeshLLM did not start within 90 seconds. Run 'mesh-llm status' in PowerShell to see why."
}
'@

function Get-StartMenuDir {
    if ($env:MESH_LLM_INSTALL_START_MENU_DIR) {
        return $env:MESH_LLM_INSTALL_START_MENU_DIR
    }
    return [Environment]::GetFolderPath("Programs")
}

# The version in what `mesh-llm --version` printed, without any prerelease
# suffix, or $null when there is none.
function Get-MeshVersion {
    param([string]$VersionText)

    if ($VersionText -match '(\d+)\.(\d+)\.(\d+)') {
        return [version]"$($Matches[1]).$($Matches[2]).$($Matches[3])"
    }
    return $null
}

# A MeshLLM entry in the Start menu, so the console is one click away without
# opening a terminal. Returns the shortcut path, or $null when there is none.
function Install-StartMenuShortcut {
    param([string]$MeshBinary, [string]$VersionText)

    if ($NoShortcut) {
        return $null
    }
    $version = Get-MeshVersion -VersionText $VersionText
    if (-not $version -or $version -lt $StartMenuMinimumVersion) {
        Write-Host "Skipping the Start menu shortcut: this mesh-llm cannot remove it on uninstall (it can from $StartMenuMinimumVersion)."
        return $null
    }

    # The shortcut keeps these paths for Explorer, which does not know the
    # directory this installer ran from.
    $installDirFull = (Resolve-Path -LiteralPath $InstallDir).ProviderPath
    $meshBinaryFull = (Resolve-Path -LiteralPath $MeshBinary).ProviderPath
    $launcher = Join-Path $installDirFull $ConsoleLauncherName
    $startMenu = Get-StartMenuDir
    New-Item -ItemType Directory -Path $startMenu -Force | Out-Null
    $shortcutPath = Join-Path (Resolve-Path -LiteralPath $startMenu).ProviderPath "MeshLLM.lnk"

    $script = $ConsoleLauncherScript.Replace("__MESH_LLM_START_MENU_SHORTCUT__", $shortcutPath)
    # Written beside it, then moved over it, so a failed write leaves an
    # earlier launcher whole.
    $pending = "$launcher.tmp"
    Set-Content -LiteralPath $pending -Value $script -Encoding UTF8
    Move-Item -LiteralPath $pending -Destination $launcher -Force
    $shell = New-Object -ComObject WScript.Shell
    $shortcut = $shell.CreateShortcut($shortcutPath)
    $shortcut.TargetPath = Join-Path $env:SystemRoot "System32\WindowsPowerShell\v1.0\powershell.exe"
    $shortcut.Arguments = "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$launcher`""
    $shortcut.WorkingDirectory = $installDirFull
    $shortcut.IconLocation = "$meshBinaryFull,0"
    $shortcut.Description = "Open the MeshLLM console"
    # 7: start minimized, so no console window shows while the node starts.
    $shortcut.WindowStyle = 7
    $shortcut.Save()
    return $shortcutPath
}

function Get-TrayDir {
    $localAppData = if ($env:LOCALAPPDATA) { $env:LOCALAPPDATA } else { Join-Path $HOME "AppData\Local" }
    # The folder the icon's own "Start with Windows" copies itself to, so
    # ticking it there starts this copy instead of making another, and the
    # recorded icon is the one that starts at sign-in. It is not
    # configurable for that reason.
    return Join-Path $localAppData "Programs\MeshLLM Tray"
}

# Whether `mesh-llm uninstall` of this binary removes the icon, as its plan
# shows. The binary is asked rather than its version read, so the answer holds
# whichever release is the first to carry the step.
function Test-TrayUninstallSupported {
    param([string]$MeshBinary)

    # Native stderr must not turn into a terminating error here.
    $ErrorActionPreference = 'Continue'
    $plan = & $MeshBinary uninstall --dry-run --json 2>$null
    if ($LASTEXITCODE -ne 0) {
        return $false
    }
    return Test-UninstallPlanRemovesTray -PlanJson ($plan -join "`n")
}

# Whether an `uninstall --dry-run --json` plan has the step that removes the icon.
function Test-UninstallPlanRemovesTray {
    param([string]$PlanJson)

    try {
        $plan = $PlanJson | ConvertFrom-Json
    } catch {
        return $false
    }
    return [bool]($plan.steps | Where-Object { $_.kind -eq 'remove_tray' })
}

function Get-RunningTray {
    param([string]$Target)

    Get-Process -Name ([System.IO.Path]::GetFileNameWithoutExtension($TrayExeName)) -ErrorAction SilentlyContinue |
        Where-Object { $_.Path -and ($_.Path -ieq $Target) }
}

# Stop the icon running from $Target; another copy is left running.
function Stop-RunningTray {
    param([string]$Target)

    Get-RunningTray -Target $Target | ForEach-Object {
        Stop-Process -InputObject $_ -Force
        if (-not $_.WaitForExit(5000)) {
            throw "Timed out stopping the MeshLLM icon at $Target"
        }
    }
}

function Remove-RecordedTray {
    $record = Join-Path $InstallDir $TrayRecordName
    if (-not (Test-Path -LiteralPath $record -PathType Leaf)) {
        return
    }
    $target = [System.IO.Path]::GetFullPath((Join-Path (Get-TrayDir) $TrayExeName))
    if ([System.IO.File]::ReadAllText($record).Trim() -ine $target) {
        return
    }

    Stop-RunningTray -Target $target

    $runKey = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Run'
    $runName = 'MeshLLM tray'
    # Get-ItemPropertyValue can throw for a missing value on Windows
    # PowerShell 5.1, and a missing value is the usual case: Start with
    # Windows is opt-in.
    $runValue = (Get-ItemProperty -LiteralPath $runKey -ErrorAction SilentlyContinue).$runName
    if ($runValue -and $runValue.Trim().Trim('"') -ieq $target) {
        Remove-ItemProperty -LiteralPath $runKey -Name $runName
    }
    if (Test-Path -LiteralPath $target -PathType Leaf) {
        Remove-Item -LiteralPath $target -Force
    }
    Remove-Item -LiteralPath $record -Force
}

# The MeshLLM notification-area icon from the pinned Mesh-LLM/mesh-llm-tray
# release: the node's state, and opening the console, starting and stopping
# the node without a terminal. Returns the path to start, or $null when there
# is none to start.
function Install-Tray {
    param([string]$DownloadDir, [string]$MeshBinary)

    # `mesh-llm uninstall` has to be able to remove the icon, as it does the
    # Start menu shortcut. A binary that cannot also takes down an icon an
    # earlier install left, since its uninstall would leave that one too.
    if (-not (Test-TrayUninstallSupported -MeshBinary $MeshBinary)) {
        Remove-RecordedTray
        if (-not $NoTray) {
            Write-Host "Skipping the MeshLLM icon: this mesh-llm cannot remove it on uninstall."
        }
        return $null
    }
    if ($NoTray) {
        return $null
    }
    $url = "https://github.com/$TrayRepo/releases/download/$TrayVersion/$TrayExeName"
    $download = Join-Path $DownloadDir $TrayExeName
    Write-Host "Downloading $url"
    Invoke-WebRequest -Uri $url -OutFile $download -TimeoutSec 30
    # The icon is started, so only the pinned build is ever run.
    $actual = (Get-FileHash -Algorithm SHA256 -LiteralPath $download).Hash
    if ($actual -ine $TraySha256) {
        throw "the downloaded icon does not match the SHA-256 pinned for $TrayVersion (got $actual)"
    }

    $trayDir = Get-TrayDir
    New-Item -ItemType Directory -Path $trayDir -Force | Out-Null
    $target = Join-Path (Resolve-Path -LiteralPath $trayDir).ProviderPath $TrayExeName
    # A running icon holds its file open. In an interactive session it is
    # stopped here, replaced, and started again after setup. Otherwise
    # nothing would start it again, so that copy stays as it is.
    if (Get-RunningTray -Target $target) {
        if (-not (Test-InteractiveSession)) {
            Write-Host "The MeshLLM icon is running from $target; keeping that copy."
            Write-TrayRecord -TrayPath $target
            return $null
        }
        Stop-RunningTray -Target $target
    }
    $record = Join-Path (Resolve-Path -LiteralPath $InstallDir).ProviderPath $TrayRecordName
    $recordExisted = Test-Path -LiteralPath $record -PathType Leaf
    $recordWritten = $false
    $pending = "$target.$([System.Guid]::NewGuid().ToString('N')).tmp"
    try {
        Copy-Item -LiteralPath $download -Destination $pending
        # Publish ownership first so a record failure cannot leave an untracked
        # executable. The executable replacement itself is atomic.
        Write-TrayRecord -TrayPath $target
        $recordWritten = $true
        Set-TrayFileAtomically -Pending $pending -Destination $target
    } catch {
        if ($recordWritten -and -not $recordExisted -and -not (Test-Path -LiteralPath $target -PathType Leaf)) {
            Remove-Item -LiteralPath $record -Force -ErrorAction SilentlyContinue
        }
        throw
    } finally {
        Remove-Item -LiteralPath $pending -Force -ErrorAction SilentlyContinue
    }
    return $target
}

function Set-TrayFileAtomically {
    param([string]$Pending, [string]$Destination)

    if ([System.IO.File]::Exists($Destination)) {
        [System.IO.File]::Replace($Pending, $Destination, [System.Management.Automation.Language.NullString]::Value)
    } else {
        [System.IO.File]::Move($Pending, $Destination)
    }
}

# Beside the binary, the path of the icon this installer put in place, so
# `mesh-llm uninstall` removes that icon and nothing else.
function Write-TrayRecord {
    param([string]$TrayPath)

    $record = Join-Path (Resolve-Path -LiteralPath $InstallDir).ProviderPath $TrayRecordName
    # Written beside it, then moved over it, so a failed write keeps the
    # earlier record whole.
    $pending = "$record.$([System.Guid]::NewGuid().ToString('N')).tmp"
    try {
        [System.IO.File]::WriteAllText($pending, $TrayPath)
        Set-TrayFileAtomically -Pending $pending -Destination $record
    } finally {
        Remove-Item -LiteralPath $pending -Force -ErrorAction SilentlyContinue
    }
}

function Start-Tray {
    param([string]$TrayPath)

    if (-not $TrayPath -or -not (Test-InteractiveSession)) {
        return
    }
    Start-Process -FilePath $TrayPath -WorkingDirectory (Split-Path -Parent $TrayPath)
    Write-Host "Started the MeshLLM icon. Windows 11 may put it behind the ^ arrow of the taskbar; tick Start with Windows in its menu to keep it."
}

function Test-InteractiveSession {
    if ($env:MESH_LLM_INSTALL_INTERACTIVE) {
        return Test-Truthy $env:MESH_LLM_INSTALL_INTERACTIVE
    }

    if (-not [Environment]::UserInteractive) {
        return $false
    }

    return -not [Console]::IsInputRedirected -and -not [Console]::IsOutputRedirected
}

# This script can be newer than the release it installs. A mesh-llm whose
# `setup --help` does not list --skip-plugin-install rejects the flag, and its
# setup installs no plugins, so there is nothing to skip. If the help cannot be
# read, the flag stays: never drop an opt-out on a guess.
function Test-PassSkipPluginInstall {
    param([string]$MeshBinary)
    if (-not $SkipPluginInstall) {
        return $false
    }
    $help = & $MeshBinary setup --help | Out-String
    return ($LASTEXITCODE -ne 0) -or $help.Contains("--skip-plugin-install")
}

function Format-SetupCommand {
    param([string]$MeshBinary, [bool]$Skip)
    if ($Skip) {
        return "& `"$MeshBinary`" setup --skip-plugin-install"
    }
    return "& `"$MeshBinary`" setup"
}

function Invoke-SetupOrPrint {
    param([string]$MeshBinary)

    $skip = Test-PassSkipPluginInstall -MeshBinary $MeshBinary
    $setupCommand = Format-SetupCommand -MeshBinary $MeshBinary -Skip $skip
    if ($NoSetup -or -not (Test-InteractiveSession)) {
        Write-Host "Run this next:"
        Write-Host $setupCommand
        return
    }

    Write-Host "Running: $setupCommand"
    if ($skip) {
        & $MeshBinary setup --skip-plugin-install
    } else {
        & $MeshBinary setup
    }
    if ($LASTEXITCODE -ne 0) {
        throw "mesh-llm.exe setup exited with code $LASTEXITCODE"
    }
}

$target = Get-WindowsTarget
Write-FlavorCompatibilityWarning

$asset = "mesh-llm-$target.zip"
$url = Get-ReleaseUrl $asset
$tmpRoot = Join-Path ([System.IO.Path]::GetTempPath()) ("mesh-llm-install-" + [System.Guid]::NewGuid().ToString("N"))
$archive = Join-Path $tmpRoot $asset

New-Item -ItemType Directory -Path $tmpRoot -Force | Out-Null

try {
    Write-Host "Installing MeshLLM product bundle for $target"
    if ($PreRelease) {
        Write-Host "Release channel: prerelease"
    } else {
        Write-Host "Release channel: stable"
    }
    Write-Host "Downloading $url"
    Invoke-WebRequest -Uri $url -OutFile $archive
    Assert-DownloadedFileChecksum -Path $archive -Url $url

    Expand-Archive -Path $archive -DestinationPath $tmpRoot -Force

    $bundleDir = Join-Path $tmpRoot "mesh-bundle"
    if (-not (Test-Path $bundleDir)) {
        throw "release archive did not contain mesh-bundle/"
    }

    Install-MeshBinary -BundleDir $bundleDir
    $pathUpdated = Add-InstallDirToPath

    $meshBinary = Join-Path $InstallDir "mesh-llm.exe"
    Write-Host "Installed $asset to $InstallDir"
    $versionText = (& $meshBinary --version) -join " "
    Write-Host $versionText

    if ($NoPathUpdate -and -not $pathUpdated) {
        Write-Host "Install directory was not added to PATH. Use the full command below until you add $InstallDir to PATH."
    }

    # The shortcut is a convenience: a failure to add it must not stop setup.
    # A launcher an earlier install left may still back a working shortcut,
    # so only one this attempt created is removed.
    $launcherExisted = Test-Path -LiteralPath (Join-Path $InstallDir $ConsoleLauncherName)
    try {
        $shortcutPath = Install-StartMenuShortcut -MeshBinary $meshBinary -VersionText $versionText
        if ($shortcutPath) {
            Write-Host "Added MeshLLM to the Start menu: it opens the console and starts the node when it is not running."
        }
    } catch {
        Write-Warning "Could not add MeshLLM to the Start menu: $($_.Exception.Message)"
        Remove-Item -LiteralPath (Join-Path $InstallDir "$ConsoleLauncherName.tmp") -Force -ErrorAction SilentlyContinue
        if (-not $launcherExisted) {
            Remove-Item -LiteralPath (Join-Path $InstallDir $ConsoleLauncherName) -Force -ErrorAction SilentlyContinue
        }
    }

    # The icon is a convenience too: a failure to add it must not stop setup.
    $trayPath = $null
    try {
        $trayPath = Install-Tray -DownloadDir $tmpRoot -MeshBinary $meshBinary
        if ($trayPath) {
            Write-Host "Installed the MeshLLM notification-area icon to $trayPath"
        }
    } catch {
        Write-Warning "Could not install the MeshLLM notification-area icon: $($_.Exception.Message)"
        $trayPath = $null
    }

    Invoke-SetupOrPrint -MeshBinary $meshBinary

    # Started after setup, so it shows the node setup just started.
    try {
        Start-Tray -TrayPath $trayPath
    } catch {
        Write-Warning "Could not start the MeshLLM notification-area icon: $($_.Exception.Message)"
    }
} finally {
    if (Test-Path $tmpRoot) {
        Remove-Item $tmpRoot -Recurse -Force
    }
}
