<#
.SYNOPSIS
  Starts the services the assistant needs, then the web UI (Member 5).

.DESCRIPTION
  1. Activates .venv (if present).
  2. Starts Ollama if it is not already answering on OLLAMA_BASE_URL.
  3. Starts a Neo4j Community server from -Neo4jHome if Neo4j is not reachable
     (sets the initial password from .env on first run), then seeds the demo graph.
  4. Runs python app.py and opens http://127.0.0.1:8501.

  Every step is optional: if a service cannot start, the UI still runs and shows a
  recoverable "service unavailable" message instead of crashing.

.EXAMPLE
  .\scripts\start_ui.ps1 -Neo4jHome "D:\Data Science Project\services\neo4j-community-5.26.16"
#>
param(
    [string]$Neo4jHome = $env:NEO4J_HOME,
    [int]$Port = 8501,
    [switch]$NoBrowser
)

$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

# --- read .env (KEY=VALUE lines) into this process
$envFile = Join-Path $Root ".env"
if (Test-Path $envFile) {
    foreach ($line in Get-Content $envFile) {
        if ($line -match '^\s*([A-Z0-9_]+)\s*=\s*(.*)\s*$') { Set-Item -Path "Env:$($Matches[1])" -Value $Matches[2] }
    }
} else {
    Write-Warning ".env not found. Copy .env.example to .env and fill it in."
}

$venvPy = Join-Path $Root ".venv\Scripts\python.exe"
$py = "python"
if (Test-Path $venvPy) { $py = $venvPy }

function Test-Port([string]$TargetHost, [int]$TargetPort) {
    try {
        $client = New-Object System.Net.Sockets.TcpClient
        $task = $client.ConnectAsync($TargetHost, $TargetPort)
        $ok = $task.Wait(800) -and $client.Connected
        $client.Close()
        return $ok
    } catch { return $false }
}

# --- Ollama
$ollamaUrl = if ($env:OLLAMA_BASE_URL) { $env:OLLAMA_BASE_URL } else { "http://localhost:11434" }
try {
    Invoke-RestMethod "$ollamaUrl/api/version" -TimeoutSec 2 | Out-Null
    Write-Host "[ok] Ollama is running at $ollamaUrl"
} catch {
    $ollama = (Get-Command ollama -ErrorAction SilentlyContinue).Source
    if (-not $ollama) { $ollama = Join-Path $env:LOCALAPPDATA "Programs\Ollama\ollama.exe" }
    if (Test-Path $ollama) {
        Write-Host "[..] Starting Ollama"
        Start-Process -FilePath $ollama -ArgumentList "serve" -WindowStyle Hidden
        Start-Sleep -Seconds 3
    } else {
        Write-Warning "Ollama is not installed (winget install Ollama.Ollama). The UI will show the LLM as unavailable."
    }
}

# --- Neo4j
$neoHost = "localhost"; $neoPort = 7687
if ($env:NEO4J_URI -match '://([^:/]+):(\d+)') { $neoHost = $Matches[1]; $neoPort = [int]$Matches[2] }
if (Test-Port $neoHost $neoPort) {
    Write-Host "[ok] Neo4j is reachable at ${neoHost}:${neoPort}"
} elseif ($Neo4jHome -and (Test-Path (Join-Path $Neo4jHome "bin\neo4j.bat"))) {
    # Neo4j 5 needs Java 17 or 21
    if (-not $env:JAVA_HOME -or -not (Test-Path (Join-Path $env:JAVA_HOME "bin\java.exe"))) {
        $jdk = Get-ChildItem "C:\Program Files\Microsoft" -Directory -Filter "jdk-21*" -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($jdk) { $env:JAVA_HOME = $jdk.FullName }
    }
    $marker = Join-Path $Neo4jHome "data\.initial-password-set"
    if (-not (Test-Path $marker) -and $env:NEO4J_PASSWORD) {
        & (Join-Path $Neo4jHome "bin\neo4j-admin.bat") dbms set-initial-password $env:NEO4J_PASSWORD | Out-Null
        New-Item -ItemType File -Path $marker -Force | Out-Null
    }
    Write-Host "[..] Starting Neo4j from $Neo4jHome (new window)"
    Start-Process -FilePath (Join-Path $Neo4jHome "bin\neo4j.bat") -ArgumentList "console" -WindowStyle Minimized
    for ($i = 0; $i -lt 40 -and -not (Test-Port $neoHost $neoPort); $i++) { Start-Sleep -Seconds 1 }
    if (Test-Port $neoHost $neoPort) {
        Start-Sleep -Seconds 3
        Write-Host "[..] Seeding the demo graph"
        & $py -m knowledge_graph.seed_graph
    } else {
        Write-Warning "Neo4j did not start in time. The UI will show the graph as unavailable."
    }
} else {
    Write-Warning "Neo4j is not reachable and -Neo4jHome was not given. Start Neo4j Desktop, or pass -Neo4jHome."
}

# --- UI
$env:UI_PORT = "$Port"
if (-not $NoBrowser) { Start-Job -ScriptBlock { param($p) Start-Sleep 4; Start-Process "http://127.0.0.1:$p" } -ArgumentList $Port | Out-Null }
Write-Host "[..] Starting the UI on http://127.0.0.1:$Port  (Ctrl+C to stop)"
& $py app.py
