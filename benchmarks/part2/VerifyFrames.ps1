param(
    [string]$Exe = (Join-Path $PSScriptRoot '..\..\build\Release\AdaptiveClusterRendering.exe'),
    [string]$OutDir = (Join-Path $PSScriptRoot '..\..\build\part2-frames')
)

$ErrorActionPreference = 'Stop'
$binary = (Resolve-Path -LiteralPath $Exe).Path
$out = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutDir)
New-Item -ItemType Directory -Path $out | Out-Null
$images = (New-Item -ItemType Directory -Path (Join-Path $out 'ppm')).FullName
$checks = Join-Path $out 'checks'
$previousLayers = $env:VK_INSTANCE_LAYERS
$previousFrames = $env:VK_SCREENSHOT_FRAMES
$previousDir = $env:VK_SCREENSHOT_DIR
try {
    $env:VK_INSTANCE_LAYERS = 'VK_LAYER_LUNARG_screenshot'
    $env:VK_SCREENSHOT_FRAMES = 'all'
    $env:VK_SCREENSHOT_DIR = $images
    & $binary --measure-part2 $checks --frames-only
    if ($LASTEXITCODE -ne 0) { throw "Renderer exited with code $LASTEXITCODE." }
} finally {
    $env:VK_INSTANCE_LAYERS = $previousLayers
    $env:VK_SCREENSHOT_FRAMES = $previousFrames
    $env:VK_SCREENSHOT_DIR = $previousDir
}

$views = @(Import-Csv -LiteralPath (Join-Path $checks 'views.csv'))
if ($views.Count -ne 8 -or @(Get-ChildItem -LiteralPath $images -Filter '*.ppm').Count -ne $views.Count) {
    throw 'Expected eight rendered PPM files. Check that the Vulkan SDK screenshot layer is installed.'
}
$hashes = @{}
$report = foreach ($row in $views) {
    $hash = (Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $images ($row.frame + '.ppm'))).Hash
    $hashes[$row.view] = $hash
    [PSCustomObject]@{ frame = $row.frame; view = $row.view; sha256 = $hash }
}
if ($hashes.Iceland_OBJ -ne $hashes.Iceland_ACR -or $hashes.Iceland_OBJ -eq $hashes.edge_flat_culled) {
    throw 'Expected matching, non-empty terrain renders for OBJ and ACR.'
}
if ($hashes.L1_flat -eq $hashes.L4_flat -or $hashes.L4_flat -eq $hashes.L4_raised) {
    throw 'Expected both tessellation and displacement to change the centered wireframe.'
}
if ($hashes.edge_raised_unculled -ne $hashes.edge_raised_culled -or $hashes.edge_flat_culled -eq $hashes.edge_raised_culled) {
    throw 'Expected identical raised edge renders with culling off and on, and a different flat frame.'
}
$report | Export-Csv -LiteralPath (Join-Path $out 'frames.csv') -Encoding ASCII -NoTypeInformation
Write-Output "Pixel checks passed. Frame hashes and captures are in $out."
