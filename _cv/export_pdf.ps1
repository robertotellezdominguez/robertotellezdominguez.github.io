# Exports the general CV in .\html to an A4 PDF in .\pdf, with clickable links,
# and copies it one folder up, where the website serves it.
# Usage (from this folder):   .\export_pdf.ps1
# This folder starts with an underscore, so Quarto leaves it out of the built
# site: the source of the CV is kept with the website but is not published.
# Requires Microsoft Edge (or Google Chrome) and an internet connection (Inter font).
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$jobs = @(
    @{ Src = 'CV_Roberto_Tellez_Dominguez_EN.dc.html'; Pdf = 'CV_Roberto_Tellez_Dominguez.pdf' }
)
$browser = @("${env:ProgramFiles(x86)}\Microsoft\Edge\Application\msedge.exe",
             "$env:ProgramFiles\Microsoft\Edge\Application\msedge.exe",
             "$env:ProgramFiles\Google\Chrome\Application\chrome.exe") | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $browser) { throw 'Neither Edge nor Chrome found.' }

# Print styles: one design page per A4 sheet, no margins, keep background colours
$css = @'
<style>
@page{size:210mm 297mm;margin:0}
*{-webkit-print-color-adjust:exact;print-color-adjust:exact}
html,body{margin:0!important;padding:0!important;background:#fff!important}
x-dc,helmet{display:block}
x-dc > div{display:block!important;padding:0!important;gap:0!important;width:auto!important}
x-dc section, x-dc section > div{display:block!important;gap:0!important}
[data-screen-label]{break-inside:avoid}
[data-screen-label]:not(:last-child){break-after:page}
a:hover{color:inherit}
</style>
'@
$profile = Join-Path ([IO.Path]::GetTempPath()) 'cv_export_browser_profile'
$utf8 = New-Object Text.UTF8Encoding $false
foreach ($j in $jobs) {
    $src = Join-Path $root "html\$($j.Src)"
    $tmp = Join-Path $root "html\_print_$($j.Src -replace '\.dc\.html$','.html')"
    # printed straight into the website folder: keeping a second copy inside
    # _cv made Quarto carry it into the built site
    $out = Join-Path $root "..\$($j.Pdf)"
    $html = [IO.File]::ReadAllText($src, [Text.Encoding]::UTF8)
    $html = $html.Replace('</head>', $css + '</head>')
    [IO.File]::WriteAllText($tmp, $html, $utf8)
    $url = 'file:///' + ($tmp -replace '\\', '/')
    Start-Process -FilePath $browser -Wait -ArgumentList @('--headless=new', '--disable-gpu', '--no-pdf-header-footer',
        '--virtual-time-budget=10000', "--user-data-dir=$profile", "--print-to-pdf=$out", "`"$url`"")
    Remove-Item $tmp
    $raw = [Text.Encoding]::GetEncoding(28591).GetString([IO.File]::ReadAllBytes($out))
    $pages = [regex]::Matches($raw, '/Type\s*/Page[^s]').Count
    $links = [regex]::Matches($raw, '/URI\s*\(').Count
    "$($j.Pdf): $pages pages, $links links"
}
"Written into the website folder as $($jobs[0].Pdf)"
