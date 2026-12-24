# Run Skippy's scripts/build-windows.ps1 from the current directory, a Skippy
# checkout, and run it a second time when Git Bash itself crashed.
#
# Git Bash can exit with 0x80000004 (STATUS_SINGLE_STEP) and no message while
# one of its child processes ends. It is frequent on Windows ARM64, where
# bash.exe is emulated: https://github.com/git-for-windows/git/issues/6595
# Any other failure, and a second crash, fail at once.
param(
    [string]$Backend = "",
    [string]$CudaArch = "",
    [string]$RocmArch = "",
    [string]$Target = "",
    [switch]$RuntimeOnly
)

$ErrorActionPreference = "Stop"
$bashCrash = -2147483644

for ($attempt = 1; ; $attempt++) {
    $global:LASTEXITCODE = 0
    try {
        & "./scripts/build-windows.ps1" @PSBoundParameters
        # A script that ends with `exit 1` returns here with $? false.
        if (-not $?) { exit $global:LASTEXITCODE }
        break
    } catch {
        # Skippy throws right after the failed command, so this is its exit code.
        if ($attempt -gt 1 -or $global:LASTEXITCODE -ne $bashCrash) { throw }
        Write-Warning "Git Bash crashed (git-for-windows/git#6595). Running the Skippy build once more. $_"
    }
}
