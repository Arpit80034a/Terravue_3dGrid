param(
    [int]$Camera = 0,
    [switch]$InvertDepth,
    [ValidateSet("depth_anything", "zoedepth")]
    [string]$ModelBackend = "depth_anything",
    [ValidateSet("auto", "cpu", "cuda")]
    [string]$Device = "auto",
    [string]$ModelId = "",
    [switch]$DownloadModel,
    [string]$MetricModel = "",
    [string]$References = "",
    [float]$CameraHeight = 0
)

$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$python = Join-Path $root ".terravue-venv\Scripts\python.exe"
$exe = Join-Path $root "build-mingw\GRID_GL.exe"
$worker = Join-Path $root "src\realtime\depth_worker.py"
$log = Join-Path $env:TEMP "terravue_depth_worker.log"
$errorLog = Join-Path $env:TEMP "terravue_depth_worker_error.log"

if (!(Test-Path -LiteralPath $python)) {
    & python -m venv --system-site-packages (Join-Path $root ".terravue-venv")
    if ($LASTEXITCODE -ne 0) {
        throw "Could not create the TerraVue Python environment."
    }
}

& $python -m pip install --disable-pip-version-check -r `
    (Join-Path $root "requirements-live.txt")
if ($LASTEXITCODE -ne 0) {
    throw "Could not install the live depth requirements."
}
if (!(Test-Path -LiteralPath $exe)) {
    throw "GRID_GL.exe is missing. Build it first with cmake --build build-mingw."
}

$workerArguments = @(
    $worker, "--camera", "$Camera",
    "--model-backend", $ModelBackend,
    "--device", $Device,
    "--norm-mode", "fixed_reference"
)
if ($ModelId) {
    $workerArguments += @("--model-id", $ModelId)
}
if ($DownloadModel) {
    $workerArguments += "--download-model"
}
if ($InvertDepth) {
    $workerArguments += "--invert-depth"
}
$depthWorker = Start-Process -FilePath $python `
    -ArgumentList $workerArguments `
    -WorkingDirectory $root -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput $log -RedirectStandardError $errorLog

Start-Sleep -Seconds 2
$depthWorker.Refresh()
if ($depthWorker.HasExited) {
    Get-Content $errorLog -ErrorAction SilentlyContinue
    throw "The depth worker exited during startup. Check the worker logs in $env:TEMP."
}

try {
    $applicationArguments = @("--live", "--camera-id", "webcam:$Camera")
    if ($MetricModel) {
        $applicationArguments += @("--metric-model", $MetricModel)
    }
    if ($References) {
        $applicationArguments += @("--references", "`"$References`"")
    }
    if ($CameraHeight -gt 0) {
        $applicationArguments += @("--camera-height", "$CameraHeight")
    }
    $application = Start-Process -FilePath $exe -ArgumentList $applicationArguments `
        -WorkingDirectory $root -PassThru -Wait
    exit $application.ExitCode
}
finally {
    $depthWorker.Refresh()
    if (!$depthWorker.HasExited) {
        Stop-Process -Id $depthWorker.Id
    }
}
