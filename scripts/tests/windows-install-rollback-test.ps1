param([string]$Installer = (Join-Path $PSScriptRoot "../../install.ps1"))
$ErrorActionPreference = "Stop"

# Load the installer's functions without running it.
$parseErrors = $null
$script = [System.Management.Automation.Language.Parser]::ParseFile((Resolve-Path $Installer).Path, [ref]$null, [ref]$parseErrors)
if ($parseErrors) { throw ($parseErrors | Out-String) }
$script.FindAll({
    param($node)
    $node -is [System.Management.Automation.Language.FunctionDefinitionAst]
}, $false) | ForEach-Object { . ([scriptblock]::Create($_.Extent.Text)) }

function Assert-That {
    param([bool]$Condition, [string]$Message)
    if (-not $Condition) { throw "FAILED: $Message" }
}

# Stubs for the bundle check and the cleanup of older layouts.
function Assert-ProductBundle {
    param([string]$BundleDir)
    return [PSCustomObject]@{
        IsLegacy = $false
        HostSource = Join-Path $BundleDir "mesh-llm.exe"
        RuntimeSource = Join-Path $BundleDir "runtime"
        RuntimeId = "runtime"
        ProductManifestSource = Join-Path $BundleDir "product-manifest.json"
        HostImportsSource = Join-Path $BundleDir "host-imports.json"
    }
}
function Remove-StaleBinaries {}

$temp = Join-Path ([System.IO.Path]::GetTempPath()) ("mesh-install-rollback-test-" + [guid]::NewGuid().ToString("N"))

function New-Case {
    param([string]$Name)
    $script:InstallDir = Join-Path $temp "$Name/install"
    $bundle = Join-Path $temp "$Name/bundle"
    New-Item -ItemType Directory -Path (Join-Path $InstallDir "native-runtimes/runtime"), (Join-Path $bundle "runtime") -Force | Out-Null
    foreach ($file in @("mesh-llm.exe", "product-manifest.json", "host-imports.json")) {
        Set-Content -Path (Join-Path $InstallDir $file) -Value "old"
        Set-Content -Path (Join-Path $bundle $file) -Value "new"
    }
    Set-Content -Path (Join-Path $InstallDir "native-runtimes/runtime/lib.dll") -Value "old"
    Set-Content -Path (Join-Path $bundle "runtime/lib.dll") -Value "new"
    return $bundle
}

function Assert-Version {
    param([string]$Version, [string]$Case)
    foreach ($file in @("mesh-llm.exe", "product-manifest.json", "host-imports.json", "native-runtimes/runtime/lib.dll")) {
        $path = Join-Path $InstallDir $file
        Assert-That (Test-Path $path) "${Case}: $file is there"
        Assert-That ((Get-Content $path) -eq $Version) "${Case}: $file is the $Version one"
    }
}

function Assert-NoBackup {
    param([string]$Case)
    Assert-That (-not (Get-ChildItem $InstallDir -Filter "*.backup")) "${Case}: no backup is left"
}

function Lock-File {
    param([string]$Path)
    return [System.IO.File]::Open($Path, "Open", "Read", "Read")
}

try {
    $case = "plain install"
    $bundle = New-Case "plain"
    Install-MeshBinary -BundleDir $bundle
    Assert-Version "new" $case
    Assert-NoBackup $case

    $case = "runtime in use"
    $bundle = New-Case "in-use"
    $lock = Lock-File (Join-Path $InstallDir "native-runtimes/runtime/lib.dll")
    try {
        $message = ""
        try { Install-MeshBinary -BundleDir $bundle } catch { $message = $_.Exception.Message }
    } finally {
        $lock.Dispose()
    }
    Assert-Version "old" $case
    Assert-That ($message -like "*stop it and try again*") "${case}: the error says what to do, got '$message'"
    Install-MeshBinary -BundleDir $bundle
    Assert-Version "new" "$case, second try"
    Assert-NoBackup "$case, second try"

    # A scanner that opens the old runtime once it has been set aside.
    $case = "backup held after the swap"
    $bundle = New-Case "held"
    $script:lock = $null
    $removeBackups = ${function:Remove-InstallBackups}
    function Remove-InstallBackups {
        param([object]$Paths)
        $held = Join-Path $Paths.RuntimeBackup "runtime/lib.dll"
        if (Test-Path $held) { $script:lock = Lock-File $held }
        & $removeBackups -Paths $Paths
    }
    try {
        Install-MeshBinary -BundleDir $bundle -WarningAction SilentlyContinue
    } finally {
        if ($script:lock) { $script:lock.Dispose() }
        ${function:Remove-InstallBackups} = $removeBackups
    }
    Assert-That ($null -ne $script:lock) "${case}: the backup was held"
    Assert-Version "new" $case
    Install-MeshBinary -BundleDir $bundle
    Assert-NoBackup "$case, next install"

    # An install cut short left the only copy in the backup, and the next one fails.
    $case = "interrupted install"
    $bundle = New-Case "interrupted"
    Move-Item (Join-Path $InstallDir "mesh-llm.exe") (Join-Path $InstallDir "mesh-llm.exe.backup")
    Remove-Item (Join-Path $bundle "product-manifest.json")
    $failed = $false
    try { Install-MeshBinary -BundleDir $bundle } catch { $failed = $true }
    Assert-That $failed "${case}: the incomplete bundle is refused"
    Assert-Version "old" $case

    Write-Host "install.ps1 rollback: all cases passed"
} finally {
    Remove-Item $temp -Recurse -Force -ErrorAction SilentlyContinue
}
