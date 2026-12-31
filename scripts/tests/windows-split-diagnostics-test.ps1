# Checks what CollectSplitDiagnostics.ps1 keeps of a command, an answer and a log.
param([string]$Script = (Join-Path $PSScriptRoot "../../mesh/deploy/windows/CollectSplitDiagnostics.ps1"))
$ErrorActionPreference = "Stop"

# Load the script's functions without collecting anything.
$parseErrors = $null
$ast = [System.Management.Automation.Language.Parser]::ParseFile((Resolve-Path $Script).Path, [ref]$null, [ref]$parseErrors)
if ($parseErrors) { throw ($parseErrors | Out-String) }
$ast.FindAll({
    param($node)
    $node -is [System.Management.Automation.Language.FunctionDefinitionAst]
}, $false) | ForEach-Object { . ([scriptblock]::Create($_.Extent.Text)) }

function Assert-That {
    param([bool]$Condition, [string]$Message)
    if (-not $Condition) { throw "FAILED: $Message" }
}

$temp = Join-Path ([System.IO.Path]::GetTempPath()) ("mesh-split-diagnostics-test-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $temp | Out-Null
$listener = New-Object System.Net.HttpListener
$server = [powershell]::Create()
$realHome = $HOME
try {
    foreach ($case in @(
            @{ Name = "warning first"; Run = "echo a warning>&2& echo the output" },
            @{ Name = "warning last"; Run = "echo the output& echo a warning>&2" })) {
        Invoke-CaptureCommand -Path $temp -FileName "capture.txt" -Command "cmd.exe" -Arguments @("/d", "/c", $case.Run)
        $kept = Get-Content -LiteralPath (Join-Path $temp "capture.txt") -Raw
        Assert-That ($kept -match "the output") "$($case.Name): the output is kept, got: $kept"
        Assert-That ($kept -match "a warning") "$($case.Name): the warning is kept, got: $kept"
    }

    Invoke-CaptureCommand -Path $temp -FileName "capture.txt" -Command "mesh-test-no-such-command" -Arguments @()
    $kept = Get-Content -LiteralPath (Join-Path $temp "capture.txt") -Raw
    Assert-That ($kept -match "^command failed: ") "a command that cannot start is reported, got: $kept"

    # A host name with an accent, by code point: Windows PowerShell 5.1 would
    # read this file, which has no byte order mark, in the ANSI code page.
    $hostName = "PC-de-Jos" + [char]0xE9
    $probe = New-Object System.Net.Sockets.TcpListener([System.Net.IPAddress]::Loopback, 0)
    $probe.Start()
    $port = $probe.LocalEndpoint.Port
    $probe.Stop()
    $listener.Prefixes.Add("http://localhost:$port/")
    $listener.Start()
    [void]$server.AddScript({
        param($listener, [byte[]]$answer)
        $context = $listener.GetContext()
        $context.Response.ContentType = "application/json"
        $context.Response.OutputStream.Write($answer, 0, $answer.Length)
        $context.Response.Close()
    }).AddArgument($listener).AddArgument([System.Text.Encoding]::UTF8.GetBytes("{`"token`": `"secret`", `"hostname`": `"$hostName`"}"))
    $pending = $server.BeginInvoke()
    Invoke-HttpCapture -Path $temp -Name "status" -Url "http://localhost:$port/api/status"
    Assert-That ($pending.AsyncWaitHandle.WaitOne(10000)) "the server got a request"
    $status = Get-Content -LiteralPath (Join-Path $temp "status.json") -Raw -Encoding UTF8 | ConvertFrom-Json
    Assert-That ($status.hostname -ceq $hostName) "the answer is read as UTF-8, got: $($status.hostname)"
    Assert-That ($status.token -ceq "<redacted>") "the token stays out of the capture"

    # The script looks for the logs of the node under $HOME.
    Set-Variable -Name HOME -Value $temp -Force
    $runtime = Join-Path $temp ".mesh-llm\runtime"
    New-Item -ItemType Directory -Path $runtime | Out-Null
    [System.IO.File]::WriteAllText((Join-Path $runtime "skippy-native.log"), "loaded on $hostName")
    Copy-RuntimeLogTails -Path $temp
    $kept = Get-ChildItem -LiteralPath (Join-Path $temp "logs") | Get-Content -Raw -Encoding UTF8
    Assert-That ($kept -match "loaded on $hostName") "the log is read as UTF-8, got: $kept"
} finally {
    Set-Variable -Name HOME -Value $realHome -Force
    $listener.Close()
    $server.Dispose()
    Remove-Item -LiteralPath $temp -Recurse -Force
}
Write-Host "windows-split-diagnostics-test: all checks passed"
