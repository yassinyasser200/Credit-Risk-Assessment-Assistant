<#
.SYNOPSIS
  One-command demo bootstrap for Windows (Member 7). Safe to re-run: every step skips work that is done.

.DESCRIPTION
  1. Python venv + pinned dependencies      (automatic)
  2. .env from .env.example                 (MANUAL: you must type your Neo4j password once)
  3. Ollama models                          (automatic pull if Ollama is installed; install is MANUAL)
  4. Neo4j                                  (MANUAL: create/start an instance; this script only checks it)
  5. Artifacts: ChromaDB store, Neo4j seed  (automatic, scripts/build_artifacts.py)
  6. Release check + test suite             (automatic)
  7. Launch the web UI                      (only with -Launch)

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\setup_demo.ps1
  powershell -ExecutionPolicy Bypass -File scripts\setup_demo.ps1 -Launch
#>
param(
    [switch]$Launch,        # start python app.py at the end
    [switch]$SkipInstall,   # do not run pip install
    [switch]$SkipTests      # do not run pytest
)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

function Write-Step($n, $text) { Write-Host "`n[$n/7] $text" -ForegroundColor Cyan }
function Write-Ok($text)       { Write-Host "      OK  $text" -ForegroundColor Green }
function Write-Manual($text)   { Write-Host "  MANUAL  $text" -ForegroundColor Yellow }
function Test-Port($port) {
    try { $c = New-Object Net.Sockets.TcpClient; $c.Connect('127.0.0.1', $port); $c.Close(); return $true }
    catch { return $false }
}
function Get-EnvValue($name, $default) {
    $line = Get-Content .env -ErrorAction SilentlyContinue | Where-Object { $_ -match "^\s*$name\s*=" } | Select-Object -First 1
    if ($line) { $v = ($line -split '=', 2)[1].Trim().Trim('"').Trim("'"); if ($v) { return $v } }
    return $default
}

# ---------------------------------------------------------------- 1. Python
Write-Step 1 'Python environment'
$py = $null
foreach ($cand in @('py -3.13', 'py -3.12', 'py -3.11', 'py -3.10', 'python')) {
    $exe, $arg = $cand -split ' ', 2
    if (Get-Command $exe -ErrorAction SilentlyContinue) {
        $ver = $null
        try { $ver = & $exe $arg -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null } catch {}
        if ($ver -and [version]$ver -ge [version]'3.10' -and [version]$ver -le [version]'3.13') { $py = @($exe, $arg); break }
    }
}
if (-not $py) { throw 'Python 3.10 - 3.13 not found. Install it from https://www.python.org/downloads/ and re-run.' }
if (-not (Test-Path .venv\Scripts\python.exe)) {
    & $py[0] $py[1] -m venv .venv
    Write-Ok "created .venv with Python $ver"
} else { Write-Ok '.venv already exists' }
$venvPy = Join-Path $Root '.venv\Scripts\python.exe'
if (-not $SkipInstall) {
    & $venvPy -m pip install --upgrade pip --quiet
    & $venvPy -m pip install -r requirements.txt --quiet
    if ($LASTEXITCODE -ne 0) { throw 'pip install failed (see above).' }
    Write-Ok 'pinned dependencies installed (requirements.txt)'
}

# ---------------------------------------------------------------- 2. .env
Write-Step 2 'Configuration (.env)'
if (-not (Test-Path .env)) {
    Copy-Item .env.example .env
    Write-Manual 'Created .env from .env.example. Open .env, set NEO4J_PASSWORD to YOUR Neo4j password,'
    Write-Manual 'then run this script again.   notepad .env'
    exit 1
}
$pw = Get-EnvValue 'NEO4J_PASSWORD' ''
if (-not $pw -or $pw -in @('change-me', 'changeme', 'password')) {
    Write-Manual 'NEO4J_PASSWORD in .env is still a placeholder. Set it, then re-run:  notepad .env'
    exit 1
}
Write-Ok '.env present (values not printed)'

# ---------------------------------------------------------------- 3. Ollama
Write-Step 3 'Ollama (LLM + embeddings)'
$ollamaUrl = (Get-EnvValue 'OLLAMA_BASE_URL' 'http://localhost:11434').TrimEnd('/')
$model = Get-EnvValue 'OLLAMA_MODEL' 'qwen3:8b'
$embed = Get-EnvValue 'OLLAMA_EMBED_MODEL' 'nomic-embed-text'
$ollama = Get-Command ollama -ErrorAction SilentlyContinue
if (-not $ollama -and (Test-Path "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe")) { $ollama = "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe" }
$up = $false
try { Invoke-RestMethod "$ollamaUrl/api/tags" -TimeoutSec 3 | Out-Null; $up = $true } catch {}
if (-not $up -and $ollama) {
    Start-Process -WindowStyle Hidden -FilePath $ollama -ArgumentList 'serve'
    for ($i = 0; $i -lt 20 -and -not $up; $i++) { Start-Sleep 1; try { Invoke-RestMethod "$ollamaUrl/api/tags" -TimeoutSec 2 | Out-Null; $up = $true } catch {} }
}
if (-not $up) {
    Write-Manual 'Ollama is not running/installed. Install: https://ollama.com/download  (or: winget install Ollama.Ollama)'
} else {
    $have = (Invoke-RestMethod "$ollamaUrl/api/tags").models.name
    foreach ($m in @($model, $embed)) {
        if ($have -contains $m -or $have -contains "$m`:latest") { Write-Ok "model $m present" }
        elseif ($ollama) { Write-Host "      pulling $m (first time only, several GB for the LLM)..."; & $ollama pull $m }
        else { Write-Manual "run: ollama pull $m" }
    }
}

# ---------------------------------------------------------------- 4. Neo4j
Write-Step 4 'Neo4j (lending-policy graph)'
$neo4jUri = Get-EnvValue 'NEO4J_URI' 'bolt://localhost:7687'
$neo4jPort = if ($neo4jUri -match ':(\d+)\s*$') { [int]$Matches[1] } else { 7687 }
$neo4jUp = Test-Port $neo4jPort
if ($neo4jUp) { Write-Ok "Neo4j listening on port $neo4jPort" }
else {
    Write-Manual "Neo4j is not running on port $neo4jPort. Start it yourself:"
    Write-Manual '  Neo4j Desktop: create a local instance (5.x), set the password from .env, click Start.'
    Write-Manual '  Community server: scripts\start_ui.ps1 -Neo4jHome <neo4j folder> starts it for you.'
}

# ---------------------------------------------------------------- 5. Artifacts
Write-Step 5 'Artifacts (scripts/build_artifacts.py)'
if ($up) { & $venvPy scripts\build_artifacts.py --chroma } else { Write-Manual 'skipped ChromaDB check: needs Ollama' }
if ($neo4jUp) { & $venvPy scripts\build_artifacts.py --graph } else { Write-Manual 'skipped graph seed: start Neo4j, then: python scripts\build_artifacts.py --graph' }

# ---------------------------------------------------------------- 6. Checks
Write-Step 6 'Release check and tests'
& $venvPy scripts\check_release.py
$ready = ($LASTEXITCODE -eq 0)
if (-not $SkipTests) {
    & $venvPy -m pytest -q
    if ($LASTEXITCODE -ne 0) { $ready = $false }
}

# ---------------------------------------------------------------- 7. Launch
Write-Step 7 'Launch'
if (-not $ready) {
    Write-Host '  Not ready yet: fix the FAIL / MANUAL lines above and run this script again.' -ForegroundColor Red
    exit 1
}
$port = Get-EnvValue 'UI_PORT' '8501'
if ($Launch) {
    Write-Ok "starting the web UI on http://127.0.0.1:$port  (Ctrl+C to stop)"
    & $venvPy app.py
} else {
    Write-Ok 'Everything is ready. Start the demo with:'
    Write-Host "      .venv\Scripts\python.exe app.py      ->  http://127.0.0.1:$port"
}
