# Runs StartChat.ps1 against a local server and checks the bytes both ways.
param([string]$Script = (Join-Path $PSScriptRoot "../../mesh/deploy/windows/StartChat.ps1"))
$ErrorActionPreference = "Stop"

function Assert-That {
    param([bool]$Condition, [string]$Message)
    if (-not $Condition) { throw "FAILED: $Message" }
}

# Characters are written by code point: Windows PowerShell 5.1 would read this
# file, which has no byte order mark, in the ANSI code page.
$question = "r" + [char]0xE9 + "sume l" + [char]0x2019 + "essai " + [char]0x65E5
$reply = "d" + [char]0xE9 + "j" + [char]0xE0 + " " + [char]0x20AC

$utf8 = New-Object System.Text.UTF8Encoding($false, $true)
$probe = New-Object System.Net.Sockets.TcpListener([System.Net.IPAddress]::Loopback, 0)
$probe.Start()
$port = $probe.LocalEndpoint.Port
$probe.Stop()
$listener = New-Object System.Net.HttpListener
$listener.Prefixes.Add("http://localhost:$port/")
$listener.Start()

$temp = Join-Path ([System.IO.Path]::GetTempPath()) ("mesh-start-chat-test-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $temp | Out-Null
$server = [powershell]::Create()
try {
    # Answers one request, as the API does: UTF-8 with no charset in the header.
    [void]$server.AddScript({
        param($listener, [byte[]]$answer)
        $context = $listener.GetContext()
        $body = New-Object System.IO.MemoryStream
        $context.Request.InputStream.CopyTo($body)
        $context.Response.ContentType = "application/json"
        $context.Response.OutputStream.Write($answer, 0, $answer.Length)
        $context.Response.Close()
        , $body.ToArray()
    }).AddArgument($listener).AddArgument($utf8.GetBytes("{`"choices`":[{`"message`":{`"content`":`"$reply`"}}]}"))
    $pending = $server.BeginInvoke()

    # The script asks for one message, then is told to stop. These functions run
    # in its scope, so they reach the variables here by name, not by $script:.
    $typed = New-Object System.Collections.Queue
    $typed.Enqueue($question)
    $typed.Enqueue("exit")
    function Read-Host { return $typed.Dequeue() }
    $shown = New-Object System.Collections.ArrayList
    function Write-Host {
        param([string]$Object, [string]$ForegroundColor)
        [void]$shown.Add($Object)
    }

    $log = Join-Path $temp "chat.jsonl"
    & $Script -Model "test" -BaseUrl "http://localhost:$port/v1" -LogFile $log

    Assert-That ($pending.AsyncWaitHandle.WaitOne(10000)) "the server got a request"
    $received = [byte[]]$server.EndInvoke($pending)[0]
    $request = $utf8.GetString($received) | ConvertFrom-Json
    Assert-That ($request.messages[0].content -ceq $question) "the question arrives as UTF-8"
    Assert-That (($shown -join "`n") -ceq "Assistant: $reply") "the answer is read as UTF-8, got: $shown"
    $logged = $utf8.GetString([System.IO.File]::ReadAllBytes($log)) | ConvertFrom-Json
    Assert-That ($logged.user -ceq $question -and $logged.assistant -ceq $reply) "the chat log keeps both"
} finally {
    $listener.Close()
    $server.Dispose()
    Remove-Item -LiteralPath $temp -Recurse -Force
}
Microsoft.PowerShell.Utility\Write-Host "windows-start-chat-test: all checks passed"
