$ErrorActionPreference = "Stop"
$repoRoot = Join-Path $PSScriptRoot "../.."
$packager = Join-Path $repoRoot "mesh/scripts/package-release.ps1"

# Load the production function without requiring a built host and Skippy runtime.
$tokens = $null
$parseErrors = $null
$script = [System.Management.Automation.Language.Parser]::ParseFile($packager, [ref]$tokens, [ref]$parseErrors)
if ($parseErrors) { throw ($parseErrors | Out-String) }
$definition = $script.Find({
    param($node)
    $node -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -eq "New-ZipArchive"
}, $false)
if (-not $definition) { throw "New-ZipArchive is missing from $packager" }
. ([scriptblock]::Create($definition.Extent.Text))

$temp = Join-Path ([System.IO.Path]::GetTempPath()) ("mesh-release-zip-test-" + [guid]::NewGuid().ToString("N"))
try {
    $bundle = Join-Path $temp "mesh-bundle"
    $runtime = Join-Path $bundle "native-runtimes/skippy"
    New-Item -ItemType Directory -Path $runtime -Force | Out-Null
    [System.IO.File]::WriteAllText((Join-Path $runtime "manifest.json"), "{}")
    $archive = Join-Path $temp "archive.zip"
    New-ZipArchive -SourceDir $bundle -ArchivePath $archive

    $zip = [System.IO.Compression.ZipFile]::OpenRead($archive)
    try {
        if (-not $zip.GetEntry("mesh-bundle/native-runtimes/skippy/manifest.json") -or
            ($zip.Entries.FullName -match '\\')) {
            throw "Expected forward slashes in ZIP entry names, got $($zip.Entries.FullName -join ', ')"
        }
    } finally {
        $zip.Dispose()
    }
} finally {
    if (Test-Path $temp) { Remove-Item -LiteralPath $temp -Recurse -Force }
}
