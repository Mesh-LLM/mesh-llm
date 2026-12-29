param([string]$Installer = (Join-Path $PSScriptRoot "../../install.ps1"))
$ErrorActionPreference = "Stop"

& (Join-Path $PSScriptRoot "windows-install-path-test.ps1") -Installer $Installer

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
    $left = @(Get-ChildItem $InstallDir -Force | Where-Object { $_.Name -like "*.backup" -or $_.Name -like ".mesh-llm-*" })
    Assert-That (-not $left) "${Case}: no backup is left, got '$left'"
}

# Set entries aside as an install that was cut short leaves them.
function Move-ToBackup {
    param([string[]]$Entries, [switch]$Earlier)
    foreach ($entry in $Entries) {
        $backup = Join-Path $InstallDir ".mesh-llm-backup/$entry"
        # Earlier installers kept each backup beside its entry.
        if ($Earlier) { $backup = Join-Path $InstallDir "$entry.backup" }
        New-Item -ItemType Directory -Path (Split-Path $backup -Parent) -Force | Out-Null
        Move-Item (Join-Path $InstallDir $entry) $backup
    }
}

# An install that cannot go through, so what it repaired first is what is left.
function Assert-Refused {
    param([string]$Bundle, [string]$Case)
    $manifest = Join-Path $Bundle "product-manifest.json"
    Move-Item $manifest "$manifest.away"
    $failed = $false
    try { Install-MeshBinary -BundleDir $Bundle } catch { $failed = $true }
    Move-Item "$manifest.away" $manifest
    Assert-That $failed "${Case}: the incomplete bundle is refused"
}

# The name `mesh-llm stop` compares, read as the Windows code of
# mesh-llm-system/src/process.rs reads it. Unlike Get-Process, it follows a rename.
Add-Type -Namespace MeshInstallTest -Name Native -MemberDefinition @"
[DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
public static extern bool QueryFullProcessImageNameW(IntPtr process, uint flags, System.Text.StringBuilder name, ref uint size);
"@
function Get-ImageName {
    param([System.Diagnostics.Process]$Process)
    $size = [uint32]32768
    $name = New-Object System.Text.StringBuilder ([int]$size)
    Assert-That ([MeshInstallTest.Native]::QueryFullProcessImageNameW($Process.Handle, 0, $name, [ref]$size)) "the image name can be read"
    return Split-Path $name.ToString() -Leaf
}

# Run the whole installer on a release archive with $Exe as mesh-llm.exe, without
# the network. $Imports are the DLLs that host-imports.json lists, if any. What
# it printed goes to $script:output, its error is returned.
function Invoke-WebRequest {
    param([string]$Uri, [string]$OutFile, [int]$TimeoutSec)
    if ($Uri -like "*.sha256") {
        Set-Content -Path $OutFile -Value (Get-FileHash $releaseZip -Algorithm SHA256).Hash
    } else {
        Copy-Item -Path $releaseZip -Destination $OutFile
    }
}
function Invoke-Installer {
    param([string]$Name, [byte[]]$Exe, [string[]]$Imports)
    [void](New-Case $Name)
    $bundle = Join-Path $temp "$Name/mesh-bundle"
    $runtime = Join-Path $bundle "native-runtimes/runtime"
    New-Item -ItemType Directory -Path $runtime -Force | Out-Null
    [System.IO.File]::WriteAllBytes((Join-Path $bundle "mesh-llm.exe"), $Exe)
    foreach ($file in @("manifest.json", "backend.dll", "lib.dll")) {
        Set-Content -Path (Join-Path $runtime $file) -Value "new"
    }
    if ($Imports) {
        @{ imports = $Imports } | ConvertTo-Json | Set-Content -Path (Join-Path $bundle "host-imports.json")
    }
    $getHash = { param($Path) (Get-FileHash $Path -Algorithm SHA256).Hash.ToLowerInvariant() }
    @{
        schema_version = 2
        contract = "mesh-llm-product-v2"
        mesh_version = "0.0.0"
        backend = "cpu"
        host = @{ path = "mesh-llm.exe"; sha256 = & $getHash (Join-Path $bundle "mesh-llm.exe") }
        runtime = @{
            id = "runtime"
            path = "native-runtimes/runtime"
            sha256 = Get-DeterministicTreeSha256 -Path $runtime
            manifest_sha256 = & $getHash (Join-Path $runtime "manifest.json")
        }
    } | ConvertTo-Json | Set-Content -Path (Join-Path $bundle "product-manifest.json")
    $releaseZip = Join-Path $temp "$Name/release.zip"
    Compress-Archive -Path $bundle -DestinationPath $releaseZip
    $script:output = ""
    try {
        & (Resolve-Path $Installer).Path -InstallDir $InstallDir -NoPathUpdate -NoSetup -NoShortcut -NoTray *>&1 |
            ForEach-Object { $script:output += "$_`n" }
    } catch {
        return $_.Exception.Message
    }
    return ""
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
    $removePath = ${function:Remove-InstallStagingPath}
    function Remove-InstallStagingPath {
        param([string]$Path)
        $held = Join-Path $Path "native-runtimes/runtime/lib.dll"
        if ($Path -like "*.mesh-llm-backup" -and (Test-Path $held)) { $script:lock = Lock-File $held }
        & $removePath -Path $Path
    }
    try {
        $warning = Install-MeshBinary -BundleDir $bundle 3>&1 | Out-String -Width 4096
    } finally {
        if ($script:lock) { $script:lock.Dispose() }
        ${function:Remove-InstallStagingPath} = $removePath
    }
    Assert-That ($null -ne $script:lock) "${case}: the backup was held"
    Assert-That ($warning -like "*restart it to use the new version*") "${case}: the warning says what to do, got '$warning'"
    Assert-Version "new" $case
    Install-MeshBinary -BundleDir $bundle
    Assert-NoBackup "$case, next install"

    # A node of the previous version runs through the install. A file lock would not
    # show what Windows calls it once its executable has moved.
    foreach ($earlier in @($false, $true)) {
        $case = if ($earlier) { "node left by an earlier installer" } else { "running node" }
        $bundle = New-Case ($case -replace " ", "-")
        $exe = Join-Path $InstallDir "mesh-llm.exe"
        Copy-Item (Join-Path $env:WINDIR "System32/PING.EXE") $exe -Force
        $node = Start-Process $exe -ArgumentList "-n", "300", "127.0.0.1" -PassThru -WindowStyle Hidden
        try {
            if ($earlier) {
                Move-Item $exe "$exe.backup"
                Set-Content -Path $exe -Value "old"
                Assert-That ((Get-ImageName $node) -eq "mesh-llm.exe.backup") "${case}: Windows follows the rename"
                $installed = "old"
            } else {
                $warning = Install-MeshBinary -BundleDir $bundle 3>&1 | Out-String -Width 4096
                Assert-That ($warning -like "*restart it to use the new version*") "${case}: the warning says what to do, got '$warning'"
                $installed = "new"
            }
            Assert-Version $installed $case
            $message = ""
            try { Install-MeshBinary -BundleDir $bundle } catch { $message = $_.Exception.Message }
            Assert-That ($message -like "*stop it and try again*") "${case}: the error says what to do, got '$message'"
            Assert-Version $installed "$case, second install"
            Assert-That (-not $node.HasExited) "${case}: the node still runs"
            $name = Get-ImageName $node
            Assert-That ($name -eq "mesh-llm.exe") "${case}: ``mesh-llm stop`` knows the node, got '$name'"
        } finally {
            if (-not $node.HasExited) { $node.Kill() }
            $node.WaitForExit()
        }
        Install-MeshBinary -BundleDir $bundle
        Assert-Version "new" "$case, next install"
        Assert-NoBackup "$case, next install"
    }

    # An install that fails half way, while something holds a part of the version
    # it is putting back, or of the one it is taking out. The next install puts the
    # previous version back whole, unless the new manifest was held: then nothing
    # was touched. The manifest is the last entry that counts, so the cases that
    # hold it put it in place first.
    $restoreBackup = ${function:Restore-InstallBackup}
    foreach ($entries in @(
        ".mesh-llm-backup/mesh-llm.exe",
        ".mesh-llm-backup/native-runtimes/runtime/lib.dll",
        "native-runtimes/runtime/lib.dll",
        "product-manifest.json",
        ".mesh-llm-backup/product-manifest.json",
        ".mesh-llm-backup/mesh-llm.exe, product-manifest.json"
    )) {
        $case = "$entries held during the rollback"
        $bundle = New-Case ("rollback-" + ($entries -replace "[^a-z]", "-"))
        $script:held = @($entries -split ", " | ForEach-Object { Join-Path $InstallDir $_ })
        $script:holdsManifest = $script:held -contains (Join-Path $InstallDir "product-manifest.json")
        $script:locks = @()
        function Restore-InstallBackup {
            param([string]$StagingDir, [string]$BackupDir, [string[]]$Installed)
            if ($script:holdsManifest) {
                Move-InstallEntry -Source (Join-Path $StagingDir "product-manifest.json") -Destination (Join-Path $InstallDir "product-manifest.json")
                $Installed += "product-manifest.json"
            }
            $script:locks = @($script:held | ForEach-Object { Lock-File $_ })
            & $restoreBackup -StagingDir $StagingDir -BackupDir $BackupDir -Installed $Installed
        }
        $env:MESH_LLM_INSTALL_TEST_ALLOW_NONWINDOWS = "1"
        $env:MESH_LLM_INSTALL_TEST_FAIL_AFTER_RUNTIME_REPLACE = "1"
        $message = ""
        try {
            Install-MeshBinary -BundleDir $bundle 3>$null
        } catch {
            $message = $_.Exception.Message
        } finally {
            $script:locks | ForEach-Object { $_.Dispose() }
            ${function:Restore-InstallBackup} = $restoreBackup
            $env:MESH_LLM_INSTALL_TEST_ALLOW_NONWINDOWS = $null
            $env:MESH_LLM_INSTALL_TEST_FAIL_AFTER_RUNTIME_REPLACE = $null
        }
        Assert-That ($script:locks.Count -eq $script:held.Count) "${case}: it was held"
        Assert-That ($message -like "*stop it and try again*test requested failure*") "${case}: the error says what to do and why, got '$message'"
        Assert-That (Test-Path (Join-Path $InstallDir "mesh-llm.exe")) "${case}: an executable is still there"
        Assert-Refused $bundle $case
        if ($script:holdsManifest) {
            foreach ($file in @("mesh-llm.exe", "product-manifest.json", "native-runtimes/runtime/lib.dll")) {
                Assert-That ((Get-Content (Join-Path $InstallDir $file)) -eq "new") "${case}: $file is the new one"
            }
        } else {
            Assert-Version "old" "$case, next install refused"
        }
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
        if ($Path -like "*.mesh-llm-stage" -and (Test-Path $Path)) {
            $script:refused += 1
            throw "in use"
        }
        & $removePath -Path $Path
    }
    $env:MESH_LLM_INSTALL_TEST_ALLOW_NONWINDOWS = "1"
    $env:MESH_LLM_INSTALL_TEST_FAIL_AFTER_RUNTIME_REPLACE = "1"
    $message = ""
    try {
        Install-MeshBinary -BundleDir $bundle 3>$null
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
    Assert-That (-not (Test-Path (Join-Path $InstallDir ".mesh-llm-backup"))) "${case}: no backup is left"
    Install-MeshBinary -BundleDir $bundle
    Assert-Version "new" "$case, next install"
    Assert-NoBackup "$case, next install"

    # An install cut short left the only copy in the backup, before or after the new
    # executable was in place, and the next one fails.
    $all = @("mesh-llm.exe", "native-runtimes", "product-manifest.json", "host-imports.json")
    foreach ($earlier in @($false, $true)) {
        $layout = if ($earlier) { "earlier installer" } else { "this installer" }
        $case = "interrupted install, $layout"
        $bundle = New-Case ($case -replace "[ ,]", "-")
        Move-ToBackup "mesh-llm.exe" -Earlier:$earlier
        if ($earlier) {
            # Older still: what this installer left before that one ran.
            New-Item -ItemType Directory -Path (Join-Path $InstallDir ".mesh-llm-backup") | Out-Null
            Set-Content -Path (Join-Path $InstallDir ".mesh-llm-backup/product-manifest.json") -Value "older"
        }
        Assert-Refused $bundle $case
        Assert-Version "old" $case
        Assert-NoBackup $case

        $case = "interrupted between two entries, $layout"
        $bundle = New-Case ($case -replace "[ ,]", "-")
        Move-ToBackup $all -Earlier:$earlier
        Set-Content -Path (Join-Path $InstallDir "mesh-llm.exe") -Value "new"
        Assert-Refused $bundle $case
        Assert-Version "old" $case
        Install-MeshBinary -BundleDir $bundle
        Assert-Version "new" "$case, next install"
        Assert-NoBackup "$case, next install"
    }

    # Copy the directory as a process stopped before each move would leave it. The
    # next install puts the old version back from every one of them.
    $bundle = New-Case "every-cut"
    $whole = $InstallDir
    $script:cuts = @()
    $moveIfExists = ${function:Move-IfExists}
    function Move-IfExists {
        param([string]$Source, [string]$Destination)
        $cut = Join-Path $temp "every-cut/cut-$($script:cuts.Count)"
        Copy-Item -Path $whole -Destination $cut -Recurse -Force
        $script:cuts += $cut
        return & $moveIfExists -Source $Source -Destination $Destination
    }
    try { Install-MeshBinary -BundleDir $bundle } finally { ${function:Move-IfExists} = $moveIfExists }
    Assert-Version "new" "every cut, whole install"
    Assert-That ($script:cuts.Count -eq 8) "every cut: 4 entries set aside and 4 published, got $($script:cuts.Count)"
    foreach ($cut in $script:cuts) {
        $script:InstallDir = $cut
        $case = "interrupted at $(Split-Path $cut -Leaf)"
        Assert-Refused $bundle $case
        Assert-Version "old" $case
        Install-MeshBinary -BundleDir $bundle
        Assert-Version "new" "$case, next install"
        Assert-NoBackup "$case, next install"
    }

    # A bundle the real check refuses, and a leftover that cannot be removed.
    $case = "interrupted install, refused bundle"
    $bundle = New-Case "refused"
    Move-ToBackup "mesh-llm.exe"
    $leftover = Join-Path $InstallDir ".mesh-llm-stage/mesh-llm.exe"
    New-Item -ItemType Directory -Path (Split-Path $leftover -Parent) | Out-Null
    Set-Content -Path $leftover -Value "partial"
    $stub = ${function:Assert-ProductBundle}
    ${function:Assert-ProductBundle} = $realBundleCheck
    $lock = Lock-File $leftover
    $failed = $false
    try { Install-MeshBinary -BundleDir $bundle } catch { $failed = $true } finally {
        $lock.Dispose()
        ${function:Assert-ProductBundle} = $stub
    }
    Assert-That $failed "${case}: the bundle is refused"
    Assert-Version "old" $case

    # Cut between two entries again, with the old executable or the old runtime
    # held while it is put back.
    foreach ($held in @("mesh-llm.exe", "native-runtimes/runtime/lib.dll")) {
        $case = "$held held during recovery"
        $bundle = New-Case ("recovery-" + ($held -replace "[^a-z]", "-"))
        Move-ToBackup $all
        Set-Content -Path (Join-Path $InstallDir "mesh-llm.exe") -Value "new"
        $lock = Lock-File (Join-Path $InstallDir ".mesh-llm-backup/$held")
        $message = ""
        try { Install-MeshBinary -BundleDir $bundle } catch { $message = $_.Exception.Message } finally { $lock.Dispose() }
        Assert-That ($message -like "*stop it and try again*") "${case}: the error says what to do, got '$message'"
        Assert-That (Test-Path (Join-Path $InstallDir "mesh-llm.exe")) "${case}: an executable is still there"
        Assert-Refused $bundle $case
        Assert-Version "old" "$case, next install"
    }

    # A finished install of a version without host-imports.json, whose backups
    # could not be removed, is not an interrupted one.
    $case = "no imports report"
    $bundle = New-Case "no-imports"
    Move-ToBackup "host-imports.json"
    Assert-Refused $bundle $case
    Assert-That (-not (Test-Path (Join-Path $InstallDir "host-imports.json"))) "${case}: the older version's report stays out"

    # A bundle from before the product manifest: the executable alone.
    $case = "interrupted legacy install"
    $bundle = New-Case "legacy"
    $script:isLegacy = $true
    Move-ToBackup "mesh-llm.exe"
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

    # curl.exe comes with Windows and knows --version, so it stands in for
    # mesh-llm.exe. With the name of a DLL it needs changed, Windows ends it as it
    # ends mesh-llm.exe on a PC without the Visual C++ Redistributable.
    $curl = [System.IO.File]::ReadAllBytes((Join-Path $env:SystemRoot "System32/curl.exe"))
    $latin1 = [System.Text.Encoding]::GetEncoding(28591)
    $noDll = $latin1.GetBytes(($latin1.GetString($curl) -replace "crypt32\.dll", "missing.dll"))

    $case = "executable that starts"
    $message = Invoke-Installer "starts" $curl
    Assert-That ($message -eq "") "${case}: it installs, got '$message'"
    Assert-That ($script:output -like "*Installed mesh-llm-*") "${case}: it says so, got '$script:output'"
    Assert-That ((Get-Item (Join-Path $InstallDir "mesh-llm.exe")).Length -eq $curl.Length) "${case}: the new one is in place"

    $windowsDlls = @("KERNEL32.dll", "api-ms-win-crt-heap-l1-1-0.dll")
    $redist = "https://aka.ms/vc14/vc_redist.*.exe"

    $case = "executable that misses a DLL of the Visual C++ runtime"
    $message = Invoke-Installer "no-visual-cpp" $noDll ($windowsDlls + "MSVCP140_missing.dll")
    Assert-That ($message -like "*does not find MSVCP140_missing.dll (exit code 0xC0000135)*$redist*") "${case}: the error says what to do, got '$message'"
    Assert-That ($script:output -notlike "*Installed*") "${case}: it does not say it is installed, got '$script:output'"
    Assert-Version "old" $case

    $case = "executable that misses another DLL"
    $message = Invoke-Installer "no-dll" $noDll ($windowsDlls + "missing.dll")
    Assert-That ($message -like "*does not find missing.dll (exit code 0xC0000135)*") "${case}: the error names it, got '$message'"
    Assert-That ($message -notlike "*Visual C++*") "${case}: the error does not blame the Visual C++ runtime, got '$message'"
    Assert-Version "old" $case

    $case = "executable that misses an unknown DLL"
    $message = Invoke-Installer "no-list" $noDll
    Assert-That ($message -like "*does not find a DLL it needs (exit code 0xC0000135)*$redist*") "${case}: the error says what to do, got '$message'"
    Assert-Version "old" $case

    # The same with the name of a function: the DLL is there, but too old.
    $case = "executable that needs a newer DLL"
    $oldDll = $latin1.GetBytes(($latin1.GetString($curl) -replace "CertOpenStore", "CertOpenStorX"))
    $message = Invoke-Installer "old-dll" $oldDll $windowsDlls
    Assert-That ($message -like "*too old (exit code 0xC0000139)*$redist*") "${case}: the error says what to do, got '$message'"
    Assert-Version "old" $case

    $case = "start check"
    $program = Join-Path $temp "start-check.cmd"
    Set-Content -Path $program -Value 'if not "%MESH_LLM_INTERNAL_HELPER%"=="1" exit /b 1'
    $env:MESH_LLM_INTERNAL_HELPER = $null
    Assert-MeshBinaryStarts -MeshBinary $program
    Assert-That (-not (Test-Path "Env:MESH_LLM_INTERNAL_HELPER")) "${case}: later runs report usage again"
    $env:MESH_LLM_INTERNAL_HELPER = "caller"
    Assert-MeshBinaryStarts -MeshBinary $program
    Assert-That ($env:MESH_LLM_INTERNAL_HELPER -eq "caller") "${case}: the caller's value is put back"
    $env:MESH_LLM_INTERNAL_HELPER = $null

    # A policy that blocks programs in the temporary folder refuses the start too.
    $case = "executable that Windows refuses to start"
    $program = Join-Path $temp "refused.exe"
    [System.IO.File]::WriteAllBytes($program, $curl)
    icacls.exe $program /deny "*S-1-1-0:(X)" | Out-Null
    $message = ""
    try { Assert-MeshBinaryStarts -MeshBinary $program } catch { $message = $_.Exception.Message }
    Assert-That ($message -like "Nothing was installed: Windows refused to start mesh-llm.exe from the temporary folder $temp*") "${case}: the error says so, got '$message'"

    # PING.EXE does not know --version and exits with 1.
    $case = "executable that fails"
    $message = Invoke-Installer "fails" ([System.IO.File]::ReadAllBytes((Join-Path $env:SystemRoot "System32/PING.EXE")))
    Assert-That ($message -like "*does not run on this PC (exit code 0x1)*") "${case}: the error gives the exit code, got '$message'"
    Assert-That ($script:output -notlike "*Installed*") "${case}: it does not say it is installed, got '$script:output'"
    Assert-Version "old" $case

    # GitHub Actions ends the step with the code of the last program, PING.EXE here.
    $global:LASTEXITCODE = 0
    Write-Host "install.ps1 rollback: all cases passed"
} finally {
    Remove-Item $temp -Recurse -Force -ErrorAction SilentlyContinue
}
