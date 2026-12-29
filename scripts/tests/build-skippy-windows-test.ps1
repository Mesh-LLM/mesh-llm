# scripts/build-skippy-windows.ps1 runs the Skippy build again only when Git
# Bash crashed with 0x80000004, and only once.
$ErrorActionPreference = "Stop"
$wrapper = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot "../build-skippy-windows.ps1"))
$shell = (Get-Process -Id $PID).Path
$temp = Join-Path ([System.IO.Path]::GetTempPath()) ("mesh-skippy-windows-test-" + [guid]::NewGuid().ToString("N"))

# Stands in for Skippy's script: run N exits with the Nth code of $env:TEST_CODES
# and fails the way Skippy's Invoke-NativeCommand does. "exit" ends the script
# with `exit 1` instead, and "tolerated" ignores a failed command and succeeds.
$fake = @'
param([string]$Backend, [string]$CudaArch, [string]$RocmArch, [string]$Target, [switch]$RuntimeOnly)
$ErrorActionPreference = "Stop"
Add-Content -Path runs.txt -Value "$Backend|$CudaArch|$RocmArch|$Target|$RuntimeOnly"
$code = ($env:TEST_CODES -split ",")[@(Get-Content runs.txt).Count - 1]
if ($code -eq "throw") { throw "failed without a command" }
if ($code -eq "exit") { exit 1 }
if ($code -eq "tolerated") { & $env:TEST_SHELL -NoProfile -Command "[Environment]::Exit(3)"; return }
& $env:TEST_SHELL -NoProfile -Command "[Environment]::Exit($code)"
if ($LASTEXITCODE -ne 0) { throw "Command failed with exit code ${LASTEXITCODE}: fake" }
'@

function Assert-Build {
    param([string]$Codes, [int]$ExpectedRuns, [bool]$ExpectedSuccess)

    Remove-Item runs.txt -ErrorAction SilentlyContinue
    $env:TEST_CODES = $Codes
    # Windows PowerShell turns redirected stderr lines into errors.
    $ErrorActionPreference = "Continue"
    $output = & $shell -NoProfile -ExecutionPolicy Bypass -File $wrapper -Backend cpu -CudaArch 90 -RocmArch gfx1100 -RuntimeOnly -Target aarch64-pc-windows-msvc 2>&1 | Out-String
    $exitCode = $LASTEXITCODE
    $ErrorActionPreference = "Stop"
    $runs = @(Get-Content runs.txt -ErrorAction SilentlyContinue)
    if ($runs.Count -ne $ExpectedRuns -or ($exitCode -eq 0) -ne $ExpectedSuccess) {
        throw "codes ${Codes}: $($runs.Count) runs, exit $exitCode; expected $ExpectedRuns runs, success $ExpectedSuccess`n$output"
    }
    foreach ($run in $runs) {
        if ($run -ne "cpu|90|gfx1100|aarch64-pc-windows-msvc|True") { throw "codes ${Codes}: wrong arguments: $run" }
    }
    Write-Host "codes ${Codes}: $ExpectedRuns run(s), exit $exitCode"
}

New-Item -ItemType Directory -Path (Join-Path $temp "scripts") -Force | Out-Null
Set-Content -Path (Join-Path $temp "scripts/build-windows.ps1") -Value $fake
$env:TEST_SHELL = $shell
Push-Location $temp
try {
    Assert-Build "0" 1 $true
    Assert-Build "-2147483644,0" 2 $true
    Assert-Build "-2147483644,-2147483644,0" 2 $false
    Assert-Build "-2147483644,1,0" 2 $false
    Assert-Build "1,0" 1 $false
    Assert-Build "4,0" 1 $false
    Assert-Build "throw,0" 1 $false
    Assert-Build "exit,0" 1 $false
    Assert-Build "tolerated,0" 1 $true
} finally {
    Pop-Location
    Remove-Item -Recurse -Force $temp
    Remove-Item Env:TEST_CODES, Env:TEST_SHELL -ErrorAction SilentlyContinue
}
Write-Host "build-skippy-windows-test: ok"
# The last fake build failed on purpose. Do not hand its exit code to the caller.
exit 0
