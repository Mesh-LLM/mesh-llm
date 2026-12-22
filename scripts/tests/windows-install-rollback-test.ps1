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
$realBundleCheck = ${function:Assert-ProductBundle}
function Assert-ProductBundle {
    param([string]$BundleDir)
    return [PSCustomObject]@{
        IsLegacy = $script:isLegacy
        HostSource = Join-Path $BundleDir "mesh-llm.exe"
        RuntimeSource = Join-Path $BundleDir "runtime"
        RuntimeId = "runtime"
        ProductManifestSource = Join-Path $BundleDir "product-manifest.json"
        HostImportsSource = Join-Path $BundleDir "host-imports.json"
    }
}
function Remove-StaleBinaries {}
$script:isLegacy = $false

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
    # Two libraries: a move that stops at the held one must not lose the other.
    foreach ($file in @("backend.dll", "lib.dll")) {
        Set-Content -Path (Join-Path $InstallDir "native-runtimes/runtime/$file") -Value "old"
        Set-Content -Path (Join-Path $bundle "runtime/$file") -Value "new"
    }
    return $bundle
}

function Assert-Version {
    param([string]$Version, [string]$Case)
    foreach ($file in @("mesh-llm.exe", "product-manifest.json", "host-imports.json", "native-runtimes/runtime/backend.dll", "native-runtimes/runtime/lib.dll")) {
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
        $warning = Install-MeshBinary -BundleDir $bundle 3>&1 | Out-String -Width 4096
    } finally {
        if ($script:lock) { $script:lock.Dispose() }
        ${function:Remove-InstallBackups} = $removeBackups
    }
    Assert-That ($null -ne $script:lock) "${case}: the backup was held"
    Assert-That ($warning -like "*restart it to use the new version*") "${case}: the warning says what to do, got '$warning'"
    Assert-Version "new" $case
    Install-MeshBinary -BundleDir $bundle
    Assert-NoBackup "$case, next install"

    # The previous version still runs from the backup the last install left.
    $case = "backup held before the install"
    $bundle = New-Case "held-before"
    $backup = Join-Path $InstallDir "mesh-llm.exe.backup"
    Set-Content -Path $backup -Value "older"
    $lock = Lock-File $backup
    $message = ""
    try { Install-MeshBinary -BundleDir $bundle } catch { $message = $_.Exception.Message } finally { $lock.Dispose() }
    Assert-That ($message -like "*stop it and try again*") "${case}: the error says what to do, got '$message'"
    Assert-Version "old" $case
    Install-MeshBinary -BundleDir $bundle
    Assert-Version "new" "$case, next install"
    Assert-NoBackup "$case, next install"

    # An install that fails half way, while something holds a part of the version
    # it is putting back, or of the one it is taking out. The manifest is the last
    # entry that counts, so the cases that hold it put it in place first.
    $restoreBackup = ${function:Restore-InstallBackup}
    foreach ($entries in @(
        "mesh-llm.exe.backup",
        "native-runtimes.backup/runtime/lib.dll",
        "native-runtimes/runtime/lib.dll",
        "product-manifest.json",
        "product-manifest.json.backup",
        "mesh-llm.exe.backup, product-manifest.json"
    )) {
        $case = "$entries held during the rollback"
        $bundle = New-Case ("rollback-" + ($entries -replace "[^a-z]", "-"))
        $script:held = @($entries -split ", " | ForEach-Object { Join-Path $InstallDir $_ })
        $script:locks = @()
        function Restore-InstallBackup {
            param([object]$Paths, [string[]]$Installed)
            if ($script:held -contains $Paths.ProductManifestDestination) {
                Move-InstallEntry -Source $Paths.ProductManifestStaging -Destination $Paths.ProductManifestDestination
                $Installed += $Paths.ProductManifestDestination
            }
            $script:locks = @($script:held | ForEach-Object { Lock-File $_ })
            & $restoreBackup -Paths $Paths -Installed $Installed
        }
        $env:MESH_LLM_INSTALL_TEST_ALLOW_NONWINDOWS = "1"
        $env:MESH_LLM_INSTALL_TEST_FAIL_AFTER_RUNTIME_REPLACE = "1"
        $message = ""
        try {
            Install-MeshBinary -BundleDir $bundle -WarningAction SilentlyContinue
        } catch {
            $message = $_.Exception.Message
        } finally {
            $script:locks | ForEach-Object { $_.Dispose() }
            ${function:Restore-InstallBackup} = $restoreBackup
            $env:MESH_LLM_INSTALL_TEST_ALLOW_NONWINDOWS = $null
            $env:MESH_LLM_INSTALL_TEST_FAIL_AFTER_RUNTIME_REPLACE = $null
        }
        Assert-That ($script:locks.Count -eq $script:held.Count) "${case}: it was held"
        Assert-That ($message -like "*stop it and try again*") "${case}: the error says what to do, got '$message'"
        Assert-Version "new" $case
        Install-MeshBinary -BundleDir $bundle
        Assert-Version "new" "$case, next install"
        Assert-NoBackup "$case, next install"
    }

    # The rollback works, but the new runtime it took out cannot be removed.
    $case = "leftover kept after the rollback"
    $bundle = New-Case "leftover"
    $removePath = ${function:Remove-InstallStagingPath}
    $script:refused = 0
    function Remove-InstallStagingPath {
        param([string]$Path)
        if ($Path -like "*native-runtimes.incoming" -and (Test-Path $Path)) {
            $script:refused += 1
            throw "in use"
        }
        & $removePath -Path $Path
    }
    $env:MESH_LLM_INSTALL_TEST_ALLOW_NONWINDOWS = "1"
    $env:MESH_LLM_INSTALL_TEST_FAIL_AFTER_RUNTIME_REPLACE = "1"
    $message = ""
    try {
        Install-MeshBinary -BundleDir $bundle -WarningAction SilentlyContinue
    } catch {
        $message = $_.Exception.Message
    } finally {
        ${function:Remove-InstallStagingPath} = $removePath
        $env:MESH_LLM_INSTALL_TEST_ALLOW_NONWINDOWS = $null
        $env:MESH_LLM_INSTALL_TEST_FAIL_AFTER_RUNTIME_REPLACE = $null
    }
    Assert-That ($script:refused -gt 0) "${case}: the leftover was refused"
    Assert-That ($message -like "*stop it and try again*") "${case}: the error says what to do, got '$message'"
    Assert-Version "old" $case
    Assert-NoBackup $case
    Install-MeshBinary -BundleDir $bundle
    Assert-Version "new" "$case, next install"

    # An install cut short left the only copy in the backup, and the next one fails.
    $case = "interrupted install"
    $bundle = New-Case "interrupted"
    Move-Item (Join-Path $InstallDir "mesh-llm.exe") (Join-Path $InstallDir "mesh-llm.exe.backup")
    Remove-Item (Join-Path $bundle "product-manifest.json")
    $failed = $false
    try { Install-MeshBinary -BundleDir $bundle } catch { $failed = $true }
    Assert-That $failed "${case}: the incomplete bundle is refused"
    Assert-Version "old" $case

    # A bundle the real check refuses, and a leftover that cannot be removed.
    $case = "interrupted install, refused bundle"
    $bundle = New-Case "refused"
    Move-Item (Join-Path $InstallDir "mesh-llm.exe") (Join-Path $InstallDir "mesh-llm.exe.backup")
    Set-Content -Path (Join-Path $InstallDir "mesh-llm.exe.incoming") -Value "partial"
    $stub = ${function:Assert-ProductBundle}
    ${function:Assert-ProductBundle} = $realBundleCheck
    $lock = Lock-File (Join-Path $InstallDir "mesh-llm.exe.incoming")
    $failed = $false
    try { Install-MeshBinary -BundleDir $bundle } catch { $failed = $true } finally {
        $lock.Dispose()
        ${function:Assert-ProductBundle} = $stub
    }
    Assert-That $failed "${case}: the bundle is refused"
    Assert-Version "old" $case

    # The same, cut once the new executable was already in place.
    $case = "interrupted between two entries"
    $bundle = New-Case "between"
    foreach ($entry in @("mesh-llm.exe", "native-runtimes", "product-manifest.json", "host-imports.json")) {
        Move-Item (Join-Path $InstallDir $entry) (Join-Path $InstallDir "$entry.backup")
    }
    Set-Content -Path (Join-Path $InstallDir "mesh-llm.exe") -Value "new"
    Remove-Item (Join-Path $bundle "product-manifest.json")
    $failed = $false
    try { Install-MeshBinary -BundleDir $bundle } catch { $failed = $true }
    Assert-That $failed "${case}: the incomplete bundle is refused"
    Assert-Version "old" $case

    # The same again, with the old executable held while it is put back.
    $case = "backup held during recovery"
    $bundle = New-Case "held-recovery"
    foreach ($entry in @("mesh-llm.exe", "native-runtimes", "product-manifest.json", "host-imports.json")) {
        Move-Item (Join-Path $InstallDir $entry) (Join-Path $InstallDir "$entry.backup")
    }
    Set-Content -Path (Join-Path $InstallDir "mesh-llm.exe") -Value "new"
    $lock = Lock-File (Join-Path $InstallDir "mesh-llm.exe.backup")
    $message = ""
    try { Install-MeshBinary -BundleDir $bundle } catch { $message = $_.Exception.Message } finally { $lock.Dispose() }
    Assert-That ($message -like "*stop it and try again*") "${case}: the error says what to do, got '$message'"
    Assert-That (Test-Path (Join-Path $InstallDir "mesh-llm.exe")) "${case}: an executable is still there"
    Remove-Item (Join-Path $bundle "product-manifest.json")
    try { Install-MeshBinary -BundleDir $bundle } catch { $failed = $true }
    Assert-Version "old" "$case, next install"

    # An install that failed and could not be undone: the executable is missing,
    # and the new runtime is still in the place of the old one, which is held.
    $case = "runtime held during recovery"
    $bundle = New-Case "held-runtime"
    foreach ($entry in @("mesh-llm.exe", "native-runtimes")) {
        Move-Item (Join-Path $InstallDir $entry) (Join-Path $InstallDir "$entry.backup")
    }
    New-Item -ItemType Directory -Path (Join-Path $InstallDir "native-runtimes/runtime") -Force | Out-Null
    Set-Content -Path (Join-Path $InstallDir "native-runtimes/runtime/lib.dll") -Value "new"
    $lock = Lock-File (Join-Path $InstallDir "native-runtimes.backup/runtime/lib.dll")
    $message = ""
    try { Install-MeshBinary -BundleDir $bundle } catch { $message = $_.Exception.Message } finally { $lock.Dispose() }
    Assert-That ($message -like "*stop it and try again*") "${case}: the error says what to do, got '$message'"
    Remove-Item (Join-Path $bundle "product-manifest.json")
    $failed = $false
    try { Install-MeshBinary -BundleDir $bundle } catch { $failed = $true }
    Assert-That $failed "${case}: the incomplete bundle is refused"
    Assert-Version "old" "$case, next install"

    # A finished install of a version without host-imports.json, whose backups
    # could not be removed, is not an interrupted one.
    $case = "no imports report"
    $bundle = New-Case "no-imports"
    Move-Item (Join-Path $InstallDir "host-imports.json") (Join-Path $InstallDir "host-imports.json.backup")
    Remove-Item (Join-Path $bundle "product-manifest.json")
    $failed = $false
    try { Install-MeshBinary -BundleDir $bundle } catch { $failed = $true }
    Assert-That $failed "${case}: the incomplete bundle is refused"
    Assert-That (-not (Test-Path (Join-Path $InstallDir "host-imports.json"))) "${case}: the older version's report stays out"

    # A bundle from before the product manifest: the executable alone.
    $case = "interrupted legacy install"
    $bundle = New-Case "legacy"
    $script:isLegacy = $true
    Move-Item (Join-Path $InstallDir "mesh-llm.exe") (Join-Path $InstallDir "mesh-llm.exe.backup")
    $newExe = Join-Path $bundle "mesh-llm.exe"
    Move-Item $newExe "$newExe.away"
    $failed = $false
    try { Install-MeshBinary -BundleDir $bundle } catch { $failed = $true }
    Assert-That $failed "${case}: the incomplete bundle is refused"
    Assert-Version "old" $case
    Move-Item "$newExe.away" $newExe
    Install-MeshBinary -BundleDir $bundle
    Assert-That ((Get-Content (Join-Path $InstallDir "mesh-llm.exe")) -eq "new") "${case}: the next install works"
    Assert-NoBackup "$case, next install"

    Write-Host "install.ps1 rollback: all cases passed"
} finally {
    Remove-Item $temp -Recurse -Force -ErrorAction SilentlyContinue
}
