# Find Git for Windows' bash through git itself. A bare bash can launch WSL.
function Get-GitBash {
    $execPath = & git --exec-path
    if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($execPath)) { throw "git --exec-path failed; Git for Windows is required" }
    # <root>\mingw64\libexec\git-core
    $root = [System.IO.Path]::GetFullPath((Join-Path $execPath "..\..\.."))
    $bash = Join-Path $root "bin\bash.exe"
    if (-not (Test-Path $bash)) { throw "Git Bash not found at $bash" }
    $kernel = & $bash -c "uname -s"
    if ($LASTEXITCODE -ne 0 -or "$kernel" -notmatch '^(MINGW|MSYS)') { throw "$bash is not Git Bash (uname -s: $kernel)" }
    return $bash
}
