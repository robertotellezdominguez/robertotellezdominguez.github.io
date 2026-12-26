# Builds the whole site into _site. Nothing is uploaded.
#   .\render.ps1            build
#   .\render.ps1 -Open      build, then serve _site at http://localhost:8000 and open it in the browser (fast to browse)
#   .\render.ps1 -Preview   quarto preview: updates when you save, but slow to move between pages
#   .\render.ps1 -Stop      stop previous previews and servers, build nothing
#   .\render.ps1 -Fresh     forget saved results, redo the card pictures, build everything
# Every mode first stops the previous quarto previews and the previous -Open server.
param([switch] $Preview, [switch] $Fresh, [switch] $Open, [switch] $Stop)
$env:Path = [Environment]::GetEnvironmentVariable('Path', 'Machine') + ';' + [Environment]::GetEnvironmentVariable('Path', 'User')
$python = "$env:USERPROFILE\venvs\waves\Scripts\python.exe"
$env:QUARTO_PYTHON = $python
$env:PYTHONUTF8 = '1'
$port = 8000
Set-Location $PSScriptRoot

function Stop-Previous {
    # quarto preview and the deno it starts; the static server of an earlier -Open (on $port)
    Get-Process -Name quarto, deno -ErrorAction SilentlyContinue | ForEach-Object {
        Write-Host "stopping $($_.ProcessName) $($_.Id)"
        Stop-Process -Id $_.Id -Force -ErrorAction SilentlyContinue
    }
    Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue | ForEach-Object {
        Write-Host "stopping the server on port $port (process $($_.OwningProcess))"
        Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue
    }
    Start-Sleep -Milliseconds 800   # let the files in _site and .quarto be released
}

Stop-Previous
if ($Stop) { Write-Host 'Stopped.'; exit 0 }

if ($Fresh) {
    if (Test-Path _freeze) { Remove-Item -Recurse -Force _freeze }
    & $python make_thumbs.py
}

if ($Preview) { quarto preview; exit 0 }

quarto render
if ($Open) {
    Start-Process -FilePath $python -ArgumentList @('-m', 'http.server', "$port", '--directory', "`"$PSScriptRoot\_site`"") -WindowStyle Hidden
    Start-Sleep -Seconds 2
    Start-Process "http://localhost:$port/"
    Write-Host "Open http://localhost:$port/ . Run '.\render.ps1 -Stop' to stop the server."
}
