# Starts the verified llama.cpp teacher server for the v0.5.0 experiment (loopback only).
# Runtime and weights live in the isolated data-dev folder; see data-dev/runtime/llama.cpp-b13053/PROVENANCE.txt.
# ImageVault never starts this server itself; a person (or this script, run deliberately) does.
param(
    [int]$Port = 8791,
    [int]$Parallel = 4,
    [int]$Context = 16384,
    [string]$Model = "Qwen3VL-4B-Instruct-Q4_K_M.gguf",
    [string]$Projector = "mmproj-Qwen3VL-4B-Instruct-F16.gguf"
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$runtime = Join-Path $root "data-dev\runtime\llama.cpp-b13053"
$models = Join-Path $root "data-dev\teacher\models"
$server = Join-Path $runtime "llama-server.exe"
if (-not (Test-Path $server)) { throw "llama-server.exe not found in $runtime" }
$expected = @{
    "Qwen3VL-4B-Instruct-Q4_K_M.gguf"     = "66358cb18bb6b3b1b6675aa412c7a88ef01d228f481184d13668e5201c730a0a"
    "mmproj-Qwen3VL-4B-Instruct-F16.gguf" = "256f3a43bd4205ffef48d6b92715e1e70b5b0e9aef06522584967513a9985331"
}
foreach ($f in @($Model, $Projector)) {
    $p = Join-Path $models $f
    if (-not (Test-Path $p)) { throw "missing $p" }
    if ($expected.ContainsKey($f)) {
        $h = (Get-FileHash -Algorithm SHA256 $p).Hash.ToLower()
        if ($h -ne $expected[$f]) { throw "checksum mismatch for $f" }
    }
}
$log = Join-Path $root "data-dev\runtime\llama-server.log"
# Per-install API key: without it any web page in a local browser could call the loopback server.
$keyFile = Join-Path $root "data-dev\runtime\teacher-api-key.txt"
if (-not (Test-Path $keyFile)) {
    $bytes = New-Object byte[] 24
    [Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($bytes)
    [IO.File]::WriteAllText($keyFile, ([BitConverter]::ToString($bytes) -replace '-', '').ToLower())
}
$key = (Get-Content $keyFile -Raw).Trim()
$q = { param($x) '"' + $x + '"' }   # Start-Process (PowerShell 5.1) does not quote arguments containing spaces
$args = @("-m", (& $q (Join-Path $models $Model)), "--mmproj", (& $q (Join-Path $models $Projector)),
          "--host", "127.0.0.1", "--port", "$Port", "-ngl", "99", "-c", "$Context", "-np", "$Parallel",
          "--no-webui", "--jinja", "--cache-ram", "0", "--api-key", $key)   # host prompt cache defaults to 8 GiB
$p = Start-Process -FilePath $server -ArgumentList $args -WorkingDirectory $runtime -WindowStyle Hidden `
     -RedirectStandardError $log -RedirectStandardOutput "$log.out" -PassThru
Write-Output "llama-server pid $($p.Id) on http://127.0.0.1:$Port (log: $log)"
