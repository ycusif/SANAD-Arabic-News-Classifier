param([string]$Python = 'python')
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
& $Python -m venv .venv
if ($LASTEXITCODE -ne 0) { throw 'Python 3.11 or newer is required.' }
& '.\.venv\Scripts\python.exe' -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed. Check network access and package availability.' }
& '.\.venv\Scripts\python.exe' src\test_system.py
if ($LASTEXITCODE -ne 0) { throw 'Software tests failed.' }
Write-Host 'Setup complete. Follow README.txt to prepare real SANAD data and train models.'
