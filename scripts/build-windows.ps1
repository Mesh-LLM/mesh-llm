param(
    [string]$BuildProfile = "",
    [string]$TargetArch = "",
    [switch]$BuildRuntime,
    [switch]$RuntimeOnly,
    [string]$Backend = "",
    [string]$CudaArch = "",
    [string]$RocmArch = ""
)

# Stable workspace entrypoint; implementation belongs to Mesh.
$ErrorActionPreference = "Stop"
& (Join-Path $PSScriptRoot "../mesh/scripts/build-windows.ps1") @PSBoundParameters
exit $LASTEXITCODE
