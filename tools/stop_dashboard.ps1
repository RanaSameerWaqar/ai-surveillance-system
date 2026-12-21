param([switch]$Webcam)
# Select only surveillance processes launched from this project's Python environments.
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$interpreters = foreach ($environment in ".runtime", ".venv") {
    foreach ($binary in "python.exe", "pythonw.exe") {
        Join-Path $root "$environment\Scripts\$binary"
    }
}

function Get-SurveillanceProcesses {
    $python = @(Get-CimInstance Win32_Process -Filter "Name='python.exe' OR Name='pythonw.exe'" |
        Where-Object { $_.CommandLine -match '\s-m\s+surveillance\.(dashboard|camera|monitor)(\s|$)' -and
            ($_.CommandLine -match '\s--webcam(?:\s|=|$)') -eq $Webcam.IsPresent })
    $owned = @($python | Where-Object {
        $_.ExecutablePath -in $interpreters -or
        ($_.CommandLine -match '^"?([^"]+?\.exe)"?\s' -and $Matches[1] -in $interpreters)
    })
    # Windows virtual environments can launch a child using the base Python executable.
    do {
        $count = $owned.Count
        $owned = @($python | Where-Object {
            $_.ProcessId -in $owned.ProcessId -or $_.ParentProcessId -in $owned.ProcessId
        })
    } while ($owned.Count -gt $count)
    return $owned
}

$targets = @(Get-SurveillanceProcesses)
if (!$targets.Count) {
    Write-Host "No active dashboard or capture process found."
    exit 0
}
# Stop the server first so its capture worker can release the recorder.
foreach ($item in ($targets | Sort-Object CreationDate -Descending)) {
    if ($item.CommandLine -match '\s-m\s+surveillance\.camera\b') { continue }
    $process = Get-Process -Id $item.ProcessId -ErrorAction SilentlyContinue
    if ($process -and !$process.HasExited) { $process.Kill() }
}
Start-Sleep -Milliseconds 750
foreach ($item in $targets) {
    $process = Get-Process -Id $item.ProcessId -ErrorAction SilentlyContinue
    if ($process -and !$process.HasExited -and
        [Math]::Abs(($process.StartTime - $item.CreationDate).TotalSeconds) -lt 1) {
        $process.Kill()
        if (!$process.WaitForExit(5000)) { throw "A capture process is still running." }
    }
}
if (@(Get-SurveillanceProcesses).Count) { throw "Dashboard still running. Restart cancelled." }
Write-Host "Dashboard and capture stopped."
