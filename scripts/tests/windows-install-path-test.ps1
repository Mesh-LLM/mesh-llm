param([string]$Installer = (Join-Path $PSScriptRoot "../../install.ps1"))
$ErrorActionPreference = "Stop"

# Load the function that edits the user Path without running the installer.
$parseErrors = $null
$script = [System.Management.Automation.Language.Parser]::ParseFile((Resolve-Path $Installer).Path, [ref]$null, [ref]$parseErrors)
if ($parseErrors) { throw ($parseErrors | Out-String) }
$definitions = @{}
$script.FindAll({
    param($node)
    $node -is [System.Management.Automation.Language.FunctionDefinitionAst]
}, $false) | ForEach-Object { $definitions[$_.Name] = $_.Extent.Text }
foreach ($name in @("Add-InstallDirToPath", "Open-UserEnvironmentKey", "Send-EnvironmentChange")) {
    if (-not $definitions[$name]) { throw "$name is missing from $Installer" }
}
# This test must never reach the real user Path.
if ($definitions["Add-InstallDirToPath"] -match "SetEnvironmentVariable|CurrentUser") {
    throw "Add-InstallDirToPath must reach the registry through Open-UserEnvironmentKey"
}
. ([scriptblock]::Create($definitions["Add-InstallDirToPath"]))

$testKey = "Software\mesh-llm-install-path-test-" + [guid]::NewGuid().ToString("N")
$script:opened = 0
$script:sent = 0
function Open-UserEnvironmentKey {
    $script:opened++
    return [Microsoft.Win32.Registry]::CurrentUser.CreateSubKey($testKey)
}
function Send-EnvironmentChange { $script:sent++ }

function Assert-That {
    param([bool]$Condition, [string]$Message)
    if (-not $Condition) { throw "FAILED: $Message" }
}

function Set-StoredPath {
    param([string]$Value, [string]$Kind)
    $key = [Microsoft.Win32.Registry]::CurrentUser.CreateSubKey($testKey)
    try { $key.SetValue("Path", $Value, $Kind) } finally { $key.Dispose() }
}

function Assert-StoredPath {
    param([string]$Value, [string]$Kind, [string]$Case)
    $key = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey($testKey)
    try {
        $stored = $key.GetValue("Path", $null, "DoNotExpandEnvironmentNames")
        Assert-That ($stored -ceq $Value) "${Case}: expected '$Value', got '$stored'"
        $storedKind = $key.GetValueKind("Path")
        Assert-That ("$storedKind" -eq $Kind) "${Case}: expected a $Kind value, got $storedKind"
    } finally {
        $key.Dispose()
    }
}

$savedPath = $env:Path
$InstallDir = Join-Path $env:USERPROFILE "mesh-llm-path-test\bin"
$windowsApps = "%USERPROFILE%\AppData\Local\Microsoft\WindowsApps"
try {
    $NoPathUpdate = $true
    Assert-That (-not (Add-InstallDirToPath)) "-NoPathUpdate reports no change"
    Assert-That ($script:opened -eq 0) "-NoPathUpdate leaves the registry alone"

    $NoPathUpdate = $false
    Assert-That (Add-InstallDirToPath) "a user without a Path gets one"
    Assert-StoredPath $InstallDir "ExpandString" "no Path yet"

    # What a new Windows account has.
    Set-StoredPath "$windowsApps;C:\Tools" "ExpandString"
    Assert-That (Add-InstallDirToPath) "the install directory is added"
    Assert-StoredPath "$InstallDir;$windowsApps;C:\Tools" "ExpandString" "variables in the Path"
    Assert-That ($env:Path -eq "$InstallDir;$InstallDir;$savedPath") "this session finds the new version too"
    Assert-That ($script:sent -eq 2) "running programs are told about both changes"

    Assert-That (-not (Add-InstallDirToPath)) "a second install changes nothing"
    Set-StoredPath "%USERPROFILE%\mesh-llm-path-test\bin\;C:\Tools" "ExpandString"
    Assert-That (-not (Add-InstallDirToPath)) "an entry written with a variable is recognized"
    Assert-StoredPath "%USERPROFILE%\mesh-llm-path-test\bin\;C:\Tools" "ExpandString" "already in the Path"
    Assert-That ($script:sent -eq 2) "no change, nothing to tell"

    Set-StoredPath "C:\Tools" "String"
    Assert-That (Add-InstallDirToPath) "a plain Path is extended"
    Assert-StoredPath "$InstallDir;C:\Tools" "String" "plain Path"

    # Windows does not expand a plain value, so this entry finds nothing.
    Set-StoredPath "%USERPROFILE%\mesh-llm-path-test\bin" "String"
    Assert-That (Add-InstallDirToPath) "a variable in a plain Path is not the install directory"
    Assert-StoredPath "$InstallDir;%USERPROFILE%\mesh-llm-path-test\bin" "String" "variable in a plain Path"

    $env:MESH_LLM_PATH_TEST = "C:\Tools;$InstallDir"
    Set-StoredPath "%MESH_LLM_PATH_TEST%;C:\Other" "ExpandString"
    Assert-That (-not (Add-InstallDirToPath)) "a variable that holds several directories is read whole"

    Write-Host "windows-install-path-test: all checks passed"
} finally {
    $env:Path = $savedPath
    $env:MESH_LLM_PATH_TEST = $null
    [Microsoft.Win32.Registry]::CurrentUser.DeleteSubKeyTree($testKey, $false)
}
