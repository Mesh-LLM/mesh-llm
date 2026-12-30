$ErrorActionPreference = "Stop"
$repoRoot = Join-Path $PSScriptRoot "../.."
$installer = Join-Path $repoRoot "install.ps1"

# Load the production tray functions without running the installer.
$tokens = $null
$parseErrors = $null
$script = [System.Management.Automation.Language.Parser]::ParseFile($installer, [ref]$tokens, [ref]$parseErrors)
if ($parseErrors) { throw ($parseErrors | Out-String) }
$names = @(
    "Get-TrayDir", "Test-TrayUninstallSupported", "Test-UninstallPlanRemovesTray",
    "Get-RunningTray", "Stop-RunningTray", "Remove-RecordedTray", "Install-Tray",
    "Test-NewerTray", "Set-TrayFileAtomically", "Write-TrayRecord"
)
foreach ($name in $names) {
    $definition = $script.Find({
        param($node)
        $node -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -eq $name
    }, $false)
    if (-not $definition) { throw "$name is missing from $installer" }
    . ([scriptblock]::Create($definition.Extent.Text))
}

function Assert-That {
    param([bool]$Condition, [string]$Message)
    if (-not $Condition) { throw "FAILED: $Message" }
}

# Stubs for the installer's network and session checks.
$script:downloads = 0
$script:payload = [byte[]](1, 2, 3, 4)
function Invoke-WebRequest {
    param([string]$Uri, [string]$OutFile, [int]$TimeoutSec)
    $script:downloads++
    $script:lastUri = $Uri
    [System.IO.File]::WriteAllBytes($OutFile, $script:payload)
}
$script:interactive = $false
function Test-InteractiveSession { return $script:interactive }

function Get-Sha256 {
    param([byte[]]$Bytes)
    $sha = [System.Security.Cryptography.SHA256]::Create()
    try { return ([System.BitConverter]::ToString($sha.ComputeHash($Bytes)) -replace '-', '') } finally { $sha.Dispose() }
}

function New-FakeMesh {
    param([string]$Path, [string]$Plan, [int]$ExitCode = 0)
    $lines = @("@echo off")
    if ($Plan) { $lines += "echo $Plan" }
    $lines += "echo some log line 1>&2"
    $lines += "exit /b $ExitCode"
    [System.IO.File]::WriteAllText($Path, ($lines -join "`r`n") + "`r`n")
    return $Path
}

$temp = Join-Path ([System.IO.Path]::GetTempPath()) ("mesh-install-tray-test-" + [guid]::NewGuid().ToString("N"))
$savedLocalAppData = $env:LOCALAPPDATA
$started = @()
try {
    New-Item -ItemType Directory -Path $temp -Force | Out-Null
    $env:LOCALAPPDATA = Join-Path $temp "LocalAppData"
    $InstallDir = Join-Path $temp "bin"
    $downloadDir = Join-Path $temp "download"
    New-Item -ItemType Directory -Path $InstallDir, $downloadDir -Force | Out-Null
    $TrayRepo = "Mesh-LLM/mesh-llm-tray"
    # Above the version of PING.EXE, which stands in for the icon below.
    $TrayVersion = "v99.0.0-test"
    $TrayExeName = "mesh-llm-tray.exe"
    $TrayRecordName = "mesh-llm-tray.path"
    $TraySha256 = Get-Sha256 -Bytes $script:payload
    $NoTray = $false
    $target = Join-Path (Get-TrayDir) $TrayExeName
    $record = Join-Path $InstallDir $TrayRecordName

    # The uninstall plan decides, not the version.
    $withTray = '{"steps":[{"kind":"remove_binary","path":"x"},{"kind":"remove_tray","record":"y"}]}'
    Assert-That (Test-UninstallPlanRemovesTray -PlanJson $withTray) "a plan with remove_tray supports the icon"
    Assert-That (-not (Test-UninstallPlanRemovesTray -PlanJson '{"steps":[{"kind":"remove_binary","path":"x"}]}')) "a plan without remove_tray does not"
    Assert-That (-not (Test-UninstallPlanRemovesTray -PlanJson 'error: unexpected argument')) "output that is not a plan does not"

    $supported = New-FakeMesh -Path (Join-Path $temp "mesh-new.cmd") -Plan $withTray
    $older = New-FakeMesh -Path (Join-Path $temp "mesh-old.cmd") -Plan '{"steps":[{"kind":"remove_binary","path":"x"}]}'
    $failing = New-FakeMesh -Path (Join-Path $temp "mesh-fail.cmd") -Plan "" -ExitCode 2
    Assert-That (Test-TrayUninstallSupported -MeshBinary $supported) "a binary that plans remove_tray is supported"
    Assert-That (-not (Test-TrayUninstallSupported -MeshBinary $older)) "a binary that does not is not"
    Assert-That (-not (Test-TrayUninstallSupported -MeshBinary $failing)) "a binary whose dry run fails is not"

    # First install: the pinned release is downloaded, recorded and placed.
    $installed = Install-Tray -DownloadDir $downloadDir -MeshBinary $supported
    Assert-That ($installed -eq $target) "install returns the icon path"
    Assert-That ($script:lastUri -eq "https://github.com/$TrayRepo/releases/download/$TrayVersion/$TrayExeName") "the pinned tag is downloaded, not latest"
    Assert-That ([System.IO.File]::ReadAllText($record) -eq $target) "the record names the icon"
    Assert-That ((Get-Sha256 -Bytes ([System.IO.File]::ReadAllBytes($target))) -eq $TraySha256) "the icon is the downloaded file"

    # A second install replaces the file in place.
    $script:payload = [byte[]](5, 6, 7)
    $TraySha256 = Get-Sha256 -Bytes $script:payload
    Install-Tray -DownloadDir $downloadDir -MeshBinary $supported | Out-Null
    Assert-That ((Get-Sha256 -Bytes ([System.IO.File]::ReadAllBytes($target))) -eq $TraySha256) "a reinstall replaces the icon"

    # A download that does not match the pin is never placed.
    $script:payload = [byte[]](9, 9, 9)
    $failed = $false
    try { Install-Tray -DownloadDir $downloadDir -MeshBinary $supported | Out-Null } catch { $failed = $true }
    Assert-That $failed "a download that does not match the pin stops the icon install"
    Assert-That ((Get-Sha256 -Bytes ([System.IO.File]::ReadAllBytes($target))) -eq $TraySha256) "the earlier icon stays when the pin does not match"
    $script:payload = [byte[]](5, 6, 7)

    # A newer icon, as someone who updated it has.
    $latestPin = $TrayVersion
    $TrayVersion = "v0.4.6"
    $pinned = [System.IO.File]::ReadAllBytes($target)
    $newer = Join-Path $env:SystemRoot "System32/PING.EXE"
    Copy-Item -LiteralPath $newer -Destination $target -Force
    Remove-Item -LiteralPath $record
    $before = $script:downloads
    Assert-That ($null -eq (Install-Tray -DownloadDir $downloadDir -MeshBinary $supported)) "a newer icon is not started"
    Assert-That ($script:downloads -eq $before) "a newer icon needs no download"
    Assert-That ((Get-FileHash -LiteralPath $target).Hash -eq (Get-FileHash -LiteralPath $newer).Hash) "a newer icon stays in place"
    Assert-That ([System.IO.File]::ReadAllText($record) -eq $target) "uninstall still knows about a newer icon"
    [System.IO.File]::WriteAllBytes($target, $pinned)
    $TrayVersion = $latestPin

    # -NoTray downloads nothing.
    $before = $script:downloads
    $NoTray = $true
    Assert-That ($null -eq (Install-Tray -DownloadDir $downloadDir -MeshBinary $supported)) "-NoTray installs nothing"
    Assert-That ($script:downloads -eq $before) "-NoTray downloads nothing"
    $NoTray = $false

    # A running copy: kept outside an interactive session, replaced inside one.
    $ping = Join-Path $env:SystemRoot "System32\PING.EXE"
    Copy-Item -LiteralPath $ping -Destination $target -Force
    Write-TrayRecord -TrayPath $target
    $process = Start-Process -FilePath $target -ArgumentList "-n", "120", "127.0.0.1" -WindowStyle Hidden -PassThru
    $started += $process
    Start-Sleep -Milliseconds 500
    $script:interactive = $false
    Assert-That ($null -eq (Install-Tray -DownloadDir $downloadDir -MeshBinary $supported)) "a running copy outside a session is not started again"
    Assert-That (-not $process.HasExited) "a running copy outside a session keeps running"
    $script:interactive = $true
    Assert-That ((Install-Tray -DownloadDir $downloadDir -MeshBinary $supported) -eq $target) "a running copy in a session is replaced and returned to start"
    Assert-That $process.HasExited "a running copy in a session is stopped first"
    Assert-That ((Get-Sha256 -Bytes ([System.IO.File]::ReadAllBytes($target))) -eq $TraySha256) "a running copy in a session is replaced"
    $script:interactive = $false

    # A failed placement leaves no record behind on a first install.
    Remove-Item -LiteralPath $target, $record -Force
    New-Item -ItemType Directory -Path $target -Force | Out-Null
    $failed = $false
    try { Install-Tray -DownloadDir $downloadDir -MeshBinary $supported | Out-Null } catch { $failed = $true }
    Assert-That $failed "a placement that fails stops the icon install"
    Assert-That (-not (Test-Path -LiteralPath $record)) "a failed first install leaves no record"
    Remove-Item -LiteralPath $target -Recurse -Force
    Install-Tray -DownloadDir $downloadDir -MeshBinary $supported | Out-Null

    # A binary that cannot remove the icon takes down the one it recorded.
    Assert-That ($null -eq (Install-Tray -DownloadDir $downloadDir -MeshBinary $older)) "an older binary installs no icon"
    Assert-That (-not (Test-Path -LiteralPath $target)) "an older binary removes the recorded icon"
    Assert-That (-not (Test-Path -LiteralPath $record)) "an older binary removes the record"

    # A record that names another copy is left alone.
    $elsewhere = Join-Path $temp "elsewhere\mesh-llm-tray.exe"
    New-Item -ItemType Directory -Path (Split-Path -Parent $elsewhere) -Force | Out-Null
    [System.IO.File]::WriteAllBytes($elsewhere, $script:payload)
    [System.IO.File]::WriteAllText($record, $elsewhere)
    Remove-RecordedTray
    Assert-That (Test-Path -LiteralPath $elsewhere) "a record naming another copy leaves that copy"
    Assert-That (Test-Path -LiteralPath $record) "a record naming another copy is kept"

    Write-Host "windows-install-tray-test: all checks passed"
} finally {
    foreach ($process in $started) {
        if (-not $process.HasExited) { Stop-Process -InputObject $process -Force -ErrorAction SilentlyContinue }
    }
    $env:LOCALAPPDATA = $savedLocalAppData
    if (Test-Path $temp) { Remove-Item -LiteralPath $temp -Recurse -Force }
}
