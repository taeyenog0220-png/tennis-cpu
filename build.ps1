# One command: source -> match simulation -> highlight.mp4 + debug.mp4
#   powershell -ExecutionPolicy Bypass -File build.ps1 [-Seed 26] [-Spp 24] [-Resume]
param([int]$Seed = 26, [int]$Spp = 24, [switch]$Resume)
Set-Location -LiteralPath $PSScriptRoot
$py = $null
foreach ($c in @("$env:LOCALAPPDATA\Python\pythoncore-3.12-64\python.exe", 'python', 'py')) {
    $g = Get-Command $c -ErrorAction SilentlyContinue
    if ($g) { & $g.Source -c "import sys; sys.exit(sys.version_info < (3, 10))"; if ($LASTEXITCODE -eq 0) { $py = $g.Source; break } }
}
if (-not $py) { Write-Host 'Python 3.10 or newer is needed.'; exit 1 }
if (-not ((Test-Path lib\numpy) -and (Test-Path lib\ziglang) -and (Test-Path lib\imageio_ffmpeg))) {
    & $py -m pip install --quiet --target "\\?\$PSScriptRoot\lib" numpy ziglang==0.17.1 imageio-ffmpeg
    if ($LASTEXITCODE) { exit 1 }
}
$env:PYTHONPATH = 'lib'; $env:OPENBLAS_NUM_THREADS = '1'; $env:PYTHONIOENCODING = 'utf8'; $env:PYTHONWARNINGS = 'ignore'
New-Item -ItemType Directory -Force build | Out-Null
$log = @(); $all = Get-Date
function Invoke-Stage($name, [string[]]$a) {
    $t = Get-Date
    & $py @a
    if ($LASTEXITCODE) { Write-Host "$name failed"; exit 1 }
    $script:log += '{0}: {1:n0} s' -f $name, ((Get-Date) - $t).TotalSeconds
    Write-Host $script:log[-1]
}
if (-not $Resume) { Get-ChildItem build\frames -Filter *.npy -ErrorAction SilentlyContinue | Remove-Item }
$h = @('src\highlight.py', 'build/match.npz', 'highlight.mp4')
if (-not $Resume) {
    Invoke-Stage 'match simulation' @('src\match.py', "$Seed", '5', '200')
    Invoke-Stage 'cloth, water, impact simulation' ($h + '--simonly')
    Invoke-Stage 'light metering' ($h + @('--nosim', '--spp', '12', '--frames', '36', '--sheet', 'build/meter.png'))      # the exposure of every shot is set on its middle
}
Invoke-Stage 'debug film' @('src\debug.py', 'build/match.npz', 'debug.mp4')
Invoke-Stage 'path tracing' ($h + @('--nosim', '--resume', '--spp', "$Spp"))
$log += 'total: {0:n0} s' -f ((Get-Date) - $all).TotalSeconds
$log | Out-File -Encoding utf8 build\timing.txt
Get-Content build\timing.txt
