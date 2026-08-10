param(
    [string]$ProjectRoot = "C:\Users\Anubha\Documents\projects\gaitai-incidentgraph",
    [double]$MinimumFreeGB = 2.0,
    [switch]$NoAutoStart,
    [switch]$RemoveAutoStart,
    [switch]$SummaryOnly
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$TaskName = "GaitAI_MEVA_Autopilot"
$ScriptPath = $MyInvocation.MyCommand.Path
if (-not $ScriptPath) {
    throw "Save this script as a .ps1 file before running it."
}

function Write-Section([string]$Text) {
    Write-Host ""
    Write-Host ("=" * 72)
    Write-Host $Text
    Write-Host ("=" * 72)
}

function Get-FreeGB {
    $driveName = ([System.IO.Path]::GetPathRoot($ProjectRoot)).TrimEnd('\').TrimEnd(':')
    $drive = Get-PSDrive -Name $driveName
    return [math]::Round($drive.Free / 1GB, 3)
}

function Write-State([string]$Status, [string]$Current = "", [string]$Message = "") {
    $payload = [ordered]@{
        status = $Status
        current_experiment = $Current
        message = $Message
        updated_at = (Get-Date).ToString("o")
        machine = $env:COMPUTERNAME
        process_id = $PID
    }
    $tmp = "$StatePath.tmp"
    $payload | ConvertTo-Json -Depth 5 | Set-Content -Path $tmp -Encoding UTF8
    Move-Item -Path $tmp -Destination $StatePath -Force
}

function Install-AutoStart {
    if ($NoAutoStart) { return }
    $startup = [Environment]::GetFolderPath("Startup")
    if (-not $startup) {
        Write-Warning "Windows Startup folder could not be resolved. Resume will still work when you rerun this script manually."
        return
    }
    $launcher = Join-Path $startup "$TaskName.cmd"
    $escapedScript = $ScriptPath.Replace('"','\"')
    $escapedProject = $ProjectRoot.Replace('"','\"')
    $content = @"
@echo off
cd /d "$escapedProject"
start "$TaskName" /min powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$escapedScript" -ProjectRoot "$escapedProject"
"@
    Set-Content -Path $launcher -Value $content -Encoding ASCII
    Write-Host "Auto-resume installed: $launcher"
}

function Remove-AutoStartLauncher {
    $startup = [Environment]::GetFolderPath("Startup")
    if ($startup) {
        $launcher = Join-Path $startup "$TaskName.cmd"
        Remove-Item $launcher -Force -ErrorAction SilentlyContinue
        Write-Host "Auto-resume launcher removed: $launcher"
    }
}

function Enable-KeepAwake {
    try {
        if (-not ("KeepAwake.NativeMethods" -as [type])) {
            Add-Type @"
using System;
using System.Runtime.InteropServices;
namespace KeepAwake {
    public static class NativeMethods {
        [DllImport("kernel32.dll", SetLastError = true)]
        public static extern uint SetThreadExecutionState(uint esFlags);
    }
}
"@
        }

        # ES_CONTINUOUS (0x80000000) | ES_SYSTEM_REQUIRED (0x00000001)
        # Decimal UInt32 values avoid PowerShell treating 0x80000001 as a negative Int32.
        $flags = [uint32]2147483649
        $result = [KeepAwake.NativeMethods]::SetThreadExecutionState($flags)
        if ($result -eq 0) {
            Write-Warning "Windows keep-awake request was not accepted. Training will continue, but disable sleep manually."
        }
    }
    catch {
        Write-Warning "Could not enable keep-awake: $($_.Exception.Message). Training will continue."
    }
}

function Disable-KeepAwake {
    try {
        if ("KeepAwake.NativeMethods" -as [type]) {
            $flags = [uint32]2147483648  # ES_CONTINUOUS
            [void][KeepAwake.NativeMethods]::SetThreadExecutionState($flags)
        }
    }
    catch {
        Write-Warning "Could not reset keep-awake state: $($_.Exception.Message)"
    }
}

function Deploy-Helper([string]$Path, [string]$Base64) {
    $bytes = [Convert]::FromBase64String($Base64)
    [System.IO.File]::WriteAllBytes($Path, $bytes)
}

function Invoke-NativeLogged {
    param(
        [Parameter(Mandatory=$true)][string]$Executable,
        [Parameter(Mandatory=$true)][string[]]$Arguments,
        [Parameter(Mandatory=$true)][string]$Title
    )
    Write-Section $Title
    Write-Host "$Executable $($Arguments -join ' ')"
    & $Executable @Arguments 2>&1 | Tee-Object -FilePath $LogPath -Append
    $exitCode = $LASTEXITCODE
    if ($exitCode -ne 0) {
        throw "$Title failed with exit code $exitCode."
    }
}

function Test-TrainingComplete {
    param([hashtable]$Experiment)
    $folder = $Experiment.Folder
    if (Test-Path (Join-Path $folder "evaluation_extended\metrics.json")) { return $true }
    if (Test-Path (Join-Path $folder "evaluation\metrics.json")) { return $true }
    if (Test-Path (Join-Path $folder "training_complete.json")) { return $true }
    $historyPath = Join-Path $folder "history.csv"
    $bestPath = Join-Path $folder "best.pt"
    if ((Test-Path $historyPath) -and (Test-Path $bestPath)) {
        $history = @(Import-Csv $historyPath)
        if ($history.Count -gt 0) {
            $lastEpoch = [int]$history[-1].epoch
            $best = $history | Sort-Object {[double]$_.val_macro_f1} -Descending | Select-Object -First 1
            $bestEpoch = [int]$best.epoch
            if (($lastEpoch -ge [int]$Experiment.Epochs) -or (($lastEpoch - $bestEpoch) -ge [int]$Experiment.Patience)) {
                return $true
            }
        }
    }
    return $false
}

function Remove-CompletedLastCheckpoints {
    param([array]$Experiments)
    foreach ($exp in $Experiments) {
        $last = Join-Path $exp.Folder "last.pt"
        $best = Join-Path $exp.Folder "best.pt"
        $metrics1 = Join-Path $exp.Folder "evaluation\metrics.json"
        $metrics2 = Join-Path $exp.Folder "evaluation_extended\metrics.json"
        if ((Test-Path $last) -and (Test-Path $best) -and ((Test-Path $metrics1) -or (Test-Path $metrics2))) {
            Remove-Item $last -Force -ErrorAction SilentlyContinue
            Write-Host "Freed completed last checkpoint: $last"
        }
    }
}

function Assert-DiskSpace {
    param([array]$Experiments)
    $free = Get-FreeGB
    if ($free -lt $MinimumFreeGB) {
        Write-Warning "Only $free GB is free. Removing last.pt only from completed/evaluated runs."
        Remove-CompletedLastCheckpoints $Experiments
        $free = Get-FreeGB
    }
    if ($free -lt $MinimumFreeGB) {
        throw "Only $free GB is free. At least $MinimumFreeGB GB is required. No experiment folders were deleted."
    }
    Write-Host "Free disk space: $free GB"
}

function Ensure-BasicEvaluation {
    param([hashtable]$Experiment)
    $checkpoint = Join-Path $Experiment.Folder "best.pt"
    if (-not (Test-Path $checkpoint)) {
        throw "Missing checkpoint: $checkpoint"
    }
    $basicMetrics = Join-Path $Experiment.Folder "evaluation\metrics.json"
    if (-not (Test-Path $basicMetrics)) {
        $args = @(
            ".\scripts\evaluate_meva_activity.py",
            "--manifest", ".\data\processed\meva_activity\manifest.jsonl",
            "--checkpoint", $checkpoint,
            "--split", "test",
            "--output", (Join-Path $Experiment.Folder "evaluation")
        )
        Invoke-NativeLogged -Executable $Python -Arguments $args -Title "Basic test evaluation: $($Experiment.Name)"
    } else {
        Write-Host "Basic evaluation already complete: $($Experiment.Name)"
    }
}

function Ensure-ExtendedEvaluation {
    param([hashtable]$Experiment)
    $checkpoint = Join-Path $Experiment.Folder "best.pt"
    $extendedMetrics = Join-Path $Experiment.Folder "evaluation_extended\metrics.json"
    if (Test-Path $extendedMetrics) {
        Write-Host "Extended evaluation already complete: $($Experiment.Name)"
        return
    }
    $args = @(
        ".\scripts\evaluate_meva_activity_extended.py",
        "--manifest", ".\data\processed\meva_activity\manifest.jsonl",
        "--checkpoint", $checkpoint,
        "--split", "test",
        "--calibration-split", "val",
        "--output", (Join-Path $Experiment.Folder "evaluation_extended"),
        "--batch-size", "1",
        "--workers", "0",
        "--bootstrap", "500",
        "--seed", "2026"
    )
    Invoke-NativeLogged -Executable $Python -Arguments $args -Title "Calibration, confidence intervals and per-class analysis: $($Experiment.Name)"
}

function Ensure-Training {
    param([hashtable]$Experiment)
    if (Test-TrainingComplete $Experiment) {
        Write-Host "Training already complete: $($Experiment.Name)"
        return
    }
    Assert-DiskSpace $Experiments
    New-Item -ItemType Directory -Force -Path $Experiment.Folder | Out-Null
    $args = @(
        ".\scripts\train_meva_activity_resumable.py",
        "--manifest", ".\data\processed\meva_activity\manifest.jsonl",
        "--labels", ".\data\processed\meva_activity\labels.json",
        "--output", $Experiment.Folder,
        "--epochs", ([string]$Experiment.Epochs),
        "--batch-size", "1",
        "--workers", "0",
        "--balance-mode", $Experiment.Balance,
        "--class-weight-power", "0.5",
        "--max-class-weight", "5",
        "--lr", "0.0001",
        "--weight-decay", "0.0001",
        "--patience", ([string]$Experiment.Patience),
        "--lr-patience", "1",
        "--grad-clip", "1",
        "--seed", ([string]$Experiment.Seed),
        "--resume"
    )
    Invoke-NativeLogged -Executable $Python -Arguments $args -Title "Training/resuming: $($Experiment.Name)"
}

function New-FinalSummary {
    param([array]$Experiments)
    Write-Section "Generating consolidated paper report"
    $runRows = @()
    foreach ($exp in $Experiments) {
        $metricsPath = Join-Path $exp.Folder "evaluation_extended\metrics.json"
        if (-not (Test-Path $metricsPath)) {
            $metricsPath = Join-Path $exp.Folder "evaluation\metrics.json"
        }
        if (-not (Test-Path $metricsPath)) { continue }
        $metrics = Get-Content $metricsPath -Raw | ConvertFrom-Json
        $historyPath = Join-Path $exp.Folder "history.csv"
        $bestEpoch = $null
        $bestVal = $null
        if (Test-Path $historyPath) {
            $best = Import-Csv $historyPath | Sort-Object {[double]$_.val_macro_f1} -Descending | Select-Object -First 1
            if ($best) {
                $bestEpoch = [int]$best.epoch
                $bestVal = [double]$best.val_macro_f1
            }
        }
        $raw = if ($metrics.raw) { $metrics.raw } else { $metrics }
        $cal = if ($metrics.calibrated) { $metrics.calibrated } else { $null }
        $runRows += [PSCustomObject]@{
            Method = $exp.Method
            Experiment = $exp.Name
            Seed = [int]$exp.Seed
            Folder = $exp.Folder
            BestEpoch = $bestEpoch
            BestValMacroF1 = $bestVal
            Accuracy = [double]$raw.accuracy
            MacroF1 = [double]$raw.macro_f1
            WeightedF1 = [double]$raw.weighted_f1
            MacroMAP = [double]$raw.macro_map
            ECE = [double]$raw.ece
            Brier = [double]$raw.brier
            CalibratedECE = if ($cal) { [double]$cal.ece } else { $null }
            CalibratedBrier = if ($cal) { [double]$cal.brier } else { $null }
            Temperature = if ($metrics.temperature) { [double]$metrics.temperature } else { $null }
            SecondsPerClip = if ($metrics.seconds_per_clip) { [double]$metrics.seconds_per_clip } else { $null }
        }
    }
    $allRunsPath = Join-Path $ReportRoot "all_runs.csv"
    $runRows | Sort-Object Method, Seed | Export-Csv $allRunsPath -NoTypeInformation

    $metricNames = @("BestValMacroF1","Accuracy","MacroF1","WeightedF1","MacroMAP","ECE","Brier","CalibratedECE","CalibratedBrier","SecondsPerClip")
    $methodRows = @()
    foreach ($group in ($runRows | Group-Object Method)) {
        foreach ($metricName in $metricNames) {
            $values = @($group.Group | ForEach-Object { $_.$metricName } | Where-Object { $null -ne $_ -and -not [double]::IsNaN([double]$_) } | ForEach-Object { [double]$_ })
            if ($values.Count -eq 0) { continue }
            $mean = ($values | Measure-Object -Average).Average
            $sumSq = 0.0
            foreach ($value in $values) { $sumSq += [math]::Pow($value - $mean, 2) }
            $sd = if ($values.Count -gt 1) { [math]::Sqrt($sumSq / ($values.Count - 1)) } else { 0.0 }
            $methodRows += [PSCustomObject]@{
                Method = $group.Name
                Metric = $metricName
                Runs = $values.Count
                Mean = [math]::Round($mean, 6)
                StdDev = [math]::Round($sd, 6)
                Result = "{0:F4} ± {1:F4}" -f $mean, $sd
            }
        }
    }
    $methodSummaryPath = Join-Path $ReportRoot "method_summary.csv"
    $methodRows | Sort-Object Method, Metric | Export-Csv $methodSummaryPath -NoTypeInformation

    $macroTable = $methodRows | Where-Object {$_.Metric -eq "MacroF1"} | Sort-Object Mean -Descending
    $report = @()
    $report += "# MEVA Activity Experiments — Resumable Autopilot Report"
    $report += ""
    $report += "Generated: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
    $report += ""
    $report += "## Method ranking by test macro-F1"
    $report += ""
    $report += "| Method | Runs | Macro-F1 mean ± SD |"
    $report += "|---|---:|---:|"
    foreach ($row in $macroTable) {
        $report += "| $($row.Method) | $($row.Runs) | $($row.Result) |"
    }
    $report += ""
    $report += "## Files"
    $report += ""
    $report += "- `all_runs.csv`: every completed run"
    $report += "- `method_summary.csv`: mean and sample standard deviation by method"
    $report += "- Every `evaluation_extended` folder contains per-class metrics, confusion matrix, calibration results, reliability diagrams, predictions, efficiency, and bootstrap 95% confidence intervals."
    $report += ""
    $report += "## Scientific boundary"
    $report += ""
    $report += "This report covers the real-MEVA activity-classification experiments. Real cross-camera identity association and real end-to-end IncidentGraph reconstruction require additional annotated data and learned modules and are not fabricated by this runner."
    $reportPath = Join-Path $ReportRoot "final_report.md"
    $report | Set-Content $reportPath -Encoding UTF8
    Write-Host "Final report: $reportPath"
    Write-Host "All runs: $allRunsPath"
    Write-Host "Method summary: $methodSummaryPath"
}

if ($RemoveAutoStart) {
    Remove-AutoStartLauncher
    exit 0
}

if (-not (Test-Path $ProjectRoot)) { throw "Project folder not found: $ProjectRoot" }
Set-Location $ProjectRoot

$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) { throw "Virtual-environment Python not found: $Python" }
if (-not (Test-Path ".\scripts\evaluate_meva_activity.py")) { throw "Missing scripts\evaluate_meva_activity.py" }
if (-not (Test-Path ".\data\processed\meva_activity\manifest.jsonl")) { throw "Missing MEVA manifest." }
if (-not (Test-Path ".\data\processed\meva_activity\labels.json")) { throw "Missing MEVA labels file." }

$ReportRoot = Join-Path $ProjectRoot "outputs\paper_autopilot"
$LogRoot = Join-Path $ReportRoot "logs"
New-Item -ItemType Directory -Force -Path $LogRoot | Out-Null
$StatePath = Join-Path $ReportRoot "state.json"
$LogPath = Join-Path $LogRoot ("autopilot_{0}.log" -f (Get-Date -Format "yyyyMMdd_HHmmss"))
New-Item -ItemType File -Force -Path $LogPath | Out-Null

$mutex = New-Object System.Threading.Mutex($false, "GaitAI_MEVA_Autopilot_$($env:USERNAME)")
$hasMutex = $false
try {
    $hasMutex = $mutex.WaitOne(0, $false)
}
catch [System.Threading.AbandonedMutexException] {
    # A previous PowerShell process ended unexpectedly. The current process now owns the mutex.
    $hasMutex = $true
    Write-Warning "Recovered an abandoned autopilot lock from a previous interrupted process."
}

if (-not $hasMutex) {
    Write-Host "Another GaitAI MEVA autopilot process is already running."
    Write-Host "To inspect it, run: Get-CimInstance Win32_Process | Where-Object { `$_.CommandLine -match 'run_meva_all_resumable' }"
    $mutex.Dispose()
    exit 0
}

$TrainerBase64 = 'ZnJvbSBfX2Z1dHVyZV9fIGltcG9ydCBhbm5vdGF0aW9ucwoKaW1wb3J0IHN5cwpmcm9tIHBhdGhsaWIgaW1wb3J0IFBhdGggYXMgX0Jvb3RzdHJhcFBhdGgKCl9QUk9KRUNUX1JPT1QgPSBfQm9vdHN0cmFwUGF0aChfX2ZpbGVfXykucmVzb2x2ZSgpLnBhcmVudHNbMV0KaWYgc3RyKF9QUk9KRUNUX1JPT1QpIG5vdCBpbiBzeXMucGF0aDoKICAgIHN5cy5wYXRoLmluc2VydCgwLCBzdHIoX1BST0pFQ1RfUk9PVCkpCgppbXBvcnQgYXJncGFyc2UKaW1wb3J0IGpzb24KaW1wb3J0IG9zCmltcG9ydCByYW5kb20KZnJvbSBwYXRobGliIGltcG9ydCBQYXRoCmZyb20gdHlwaW5nIGltcG9ydCBBbnkKCmltcG9ydCBudW1weSBhcyBucAppbXBvcnQgcGFuZGFzIGFzIHBkCmltcG9ydCB0b3JjaApmcm9tIHNrbGVhcm4ubWV0cmljcyBpbXBvcnQgY29uZnVzaW9uX21hdHJpeCwgcHJlY2lzaW9uX3JlY2FsbF9mc2NvcmVfc3VwcG9ydApmcm9tIHRvcmNoIGltcG9ydCBubgpmcm9tIHRvcmNoLnV0aWxzLmRhdGEgaW1wb3J0IERhdGFMb2FkZXIsIFdlaWdodGVkUmFuZG9tU2FtcGxlcgoKZnJvbSBpbmNpZGVudGdyYXBoLmRlZXAuYWN0aXZpdHlfbW9kZWwgaW1wb3J0IGJ1aWxkX2FjdGl2aXR5X21vZGVsCmZyb20gaW5jaWRlbnRncmFwaC5kZWVwLm1ldHJpY3MgaW1wb3J0IGNsYXNzaWZpY2F0aW9uX21ldHJpY3MKZnJvbSBpbmNpZGVudGdyYXBoLmRlZXAudmlkZW9fZGF0YXNldCBpbXBvcnQgTWV2YUFjdGl2aXR5RGF0YXNldAoKUkVTVU1FX1ZFUlNJT04gPSAxCgoKZGVmIHNlZWRfZXZlcnl0aGluZyhzZWVkOiBpbnQpIC0+IE5vbmU6CiAgICByYW5kb20uc2VlZChzZWVkKQogICAgbnAucmFuZG9tLnNlZWQoc2VlZCkKICAgIHRvcmNoLm1hbnVhbF9zZWVkKHNlZWQpCiAgICBpZiB0b3JjaC5jdWRhLmlzX2F2YWlsYWJsZSgpOgogICAgICAgIHRvcmNoLmN1ZGEubWFudWFsX3NlZWRfYWxsKHNlZWQpCgoKZGVmIGF0b21pY190b3JjaF9zYXZlKHBheWxvYWQ6IEFueSwgcGF0aDogUGF0aCkgLT4gTm9uZToKICAgIHRlbXBvcmFyeSA9IHBhdGgud2l0aF9zdWZmaXgocGF0aC5zdWZmaXggKyAiLnRtcCIpCiAgICB0b3JjaC5zYXZlKHBheWxvYWQsIHRlbXBvcmFyeSkKICAgIG9zLnJlcGxhY2UodGVtcG9yYXJ5LCBwYXRoKQoKCmRlZiBhdG9taWNfd3JpdGVfanNvbihwYXlsb2FkOiBBbnksIHBhdGg6IFBhdGgpIC0+IE5vbmU6CiAgICB0ZW1wb3JhcnkgPSBwYXRoLndpdGhfc3VmZml4KHBhdGguc3VmZml4ICsgIi50bXAiKQogICAgdGVtcG9yYXJ5LndyaXRlX3RleHQoanNvbi5kdW1wcyhwYXlsb2FkLCBpbmRlbnQ9MiksIGVuY29kaW5nPSJ1dGYtOCIpCiAgICBvcy5yZXBsYWNlKHRlbXBvcmFyeSwgcGF0aCkKCgpkZWYgY29sbGF0ZShiYXRjaCk6CiAgICBjbGlwcywgbGFiZWxzLCBtZXRhZGF0YSA9IHppcCgqYmF0Y2gpCiAgICByZXR1cm4gdG9yY2guc3RhY2soY2xpcHMpLCB0b3JjaC5zdGFjayhsYWJlbHMpLCBsaXN0KG1ldGFkYXRhKQoKCmRlZiByZWFkX3NwbGl0X2xhYmVsX2luZGljZXMobWFuaWZlc3RfcGF0aDogc3RyIHwgUGF0aCwgc3BsaXQ6IHN0cikgLT4gbGlzdFtpbnRdOgogICAgbGFiZWxzOiBsaXN0W2ludF0gPSBbXQogICAgd2l0aCBQYXRoKG1hbmlmZXN0X3BhdGgpLm9wZW4oInIiLCBlbmNvZGluZz0idXRmLTgiKSBhcyBoYW5kbGU6CiAgICAgICAgZm9yIGxpbmUgaW4gaGFuZGxlOgogICAgICAgICAgICBpZiBub3QgbGluZS5zdHJpcCgpOgogICAgICAgICAgICAgICAgY29udGludWUKICAgICAgICAgICAgcm93ID0ganNvbi5sb2FkcyhsaW5lKQogICAgICAgICAgICBpZiBzdHIocm93LmdldCgic3BsaXQiKSkgIT0gc3BsaXQ6CiAgICAgICAgICAgICAgICBjb250aW51ZQogICAgICAgICAgICBpZiAibGFiZWxfaW5kZXgiIG5vdCBpbiByb3c6CiAgICAgICAgICAgICAgICByYWlzZSBLZXlFcnJvcigiTWFuaWZlc3Qgcm93cyBtdXN0IGNvbnRhaW4gYSAnbGFiZWxfaW5kZXgnIGZpZWxkLiIpCiAgICAgICAgICAgIGxhYmVscy5hcHBlbmQoaW50KHJvd1sibGFiZWxfaW5kZXgiXSkpCiAgICBpZiBub3QgbGFiZWxzOgogICAgICAgIHJhaXNlIFZhbHVlRXJyb3IoZiJObyBzYW1wbGVzIGZvdW5kIGZvciBzcGxpdCAne3NwbGl0fScuIikKICAgIHJldHVybiBsYWJlbHMKCgpkZWYgcmVzb2x2ZV9jbGFzc19uYW1lcyhsYWJlbF9tYXA6IG9iamVjdCwgbnVtX2NsYXNzZXM6IGludCkgLT4gbGlzdFtzdHJdOgogICAgbmFtZXMgPSBbZiJjbGFzc197aW5kZXh9IiBmb3IgaW5kZXggaW4gcmFuZ2UobnVtX2NsYXNzZXMpXQogICAgaWYgaXNpbnN0YW5jZShsYWJlbF9tYXAsIGxpc3QpOgogICAgICAgIGZvciBpbmRleCwgbmFtZSBpbiBlbnVtZXJhdGUobGFiZWxfbWFwWzpudW1fY2xhc3Nlc10pOgogICAgICAgICAgICBuYW1lc1tpbmRleF0gPSBzdHIobmFtZSkKICAgICAgICByZXR1cm4gbmFtZXMKICAgIGlmIG5vdCBpc2luc3RhbmNlKGxhYmVsX21hcCwgZGljdCk6CiAgICAgICAgcmV0dXJuIG5hbWVzCiAgICBpZiBhbGwoaXNpbnN0YW5jZSh2YWx1ZSwgaW50KSBmb3IgdmFsdWUgaW4gbGFiZWxfbWFwLnZhbHVlcygpKToKICAgICAgICBmb3IgbmFtZSwgaW5kZXggaW4gbGFiZWxfbWFwLml0ZW1zKCk6CiAgICAgICAgICAgIGlmIDAgPD0gaW50KGluZGV4KSA8IG51bV9jbGFzc2VzOgogICAgICAgICAgICAgICAgbmFtZXNbaW50KGluZGV4KV0gPSBzdHIobmFtZSkKICAgICAgICByZXR1cm4gbmFtZXMKICAgIGZvciBpbmRleF90ZXh0LCBuYW1lIGluIGxhYmVsX21hcC5pdGVtcygpOgogICAgICAgIHRyeToKICAgICAgICAgICAgaW5kZXggPSBpbnQoaW5kZXhfdGV4dCkKICAgICAgICBleGNlcHQgKFR5cGVFcnJvciwgVmFsdWVFcnJvcik6CiAgICAgICAgICAgIGNvbnRpbnVlCiAgICAgICAgaWYgMCA8PSBpbmRleCA8IG51bV9jbGFzc2VzOgogICAgICAgICAgICBuYW1lc1tpbmRleF0gPSBzdHIobmFtZSkKICAgIHJldHVybiBuYW1lcwoKCmRlZiBjb21wdXRlX2NsYXNzX3dlaWdodHMoCiAgICB0cmFpbl9sYWJlbHM6IGxpc3RbaW50XSwKICAgIG51bV9jbGFzc2VzOiBpbnQsCiAgICBwb3dlcjogZmxvYXQsCiAgICBtYXhfd2VpZ2h0OiBmbG9hdCwKKSAtPiB0dXBsZVtucC5uZGFycmF5LCBucC5uZGFycmF5XToKICAgIGNvdW50cyA9IG5wLmJpbmNvdW50KG5wLmFzYXJyYXkodHJhaW5fbGFiZWxzLCBkdHlwZT1ucC5pbnQ2NCksIG1pbmxlbmd0aD1udW1fY2xhc3NlcykKICAgIGlmIG5wLmFueShjb3VudHMgPT0gMCk6CiAgICAgICAgbWlzc2luZyA9IG5wLmZsYXRub256ZXJvKGNvdW50cyA9PSAwKS50b2xpc3QoKQogICAgICAgIHJhaXNlIFZhbHVlRXJyb3IoZiJUcmFpbmluZyBzcGxpdCBoYXMgbm8gc2FtcGxlcyBmb3IgY2xhc3MgaW5kaWNlczoge21pc3Npbmd9IikKICAgIHdlaWdodHMgPSBucC5wb3dlcihjb3VudHMubWVhbigpIC8gY291bnRzLmFzdHlwZShucC5mbG9hdDY0KSwgcG93ZXIpCiAgICB3ZWlnaHRzID0gd2VpZ2h0cyAvIHdlaWdodHMubWVhbigpCiAgICBpZiBtYXhfd2VpZ2h0ID4gMDoKICAgICAgICB3ZWlnaHRzID0gbnAubWluaW11bSh3ZWlnaHRzLCBtYXhfd2VpZ2h0KQogICAgICAgIHdlaWdodHMgPSB3ZWlnaHRzIC8gd2VpZ2h0cy5tZWFuKCkKICAgIHJldHVybiBjb3VudHMsIHdlaWdodHMuYXN0eXBlKG5wLmZsb2F0MzIpCgoKZGVmIHBlcl9jbGFzc19kYXRhZnJhbWUobGFiZWxzOiBucC5uZGFycmF5LCBsb2dpdHM6IG5wLm5kYXJyYXksIGNsYXNzX25hbWVzOiBsaXN0W3N0cl0pIC0+IHBkLkRhdGFGcmFtZToKICAgIHByZWRpY3Rpb25zID0gbG9naXRzLmFyZ21heChheGlzPTEpCiAgICBpbmRpY2VzID0gbnAuYXJhbmdlKGxlbihjbGFzc19uYW1lcykpCiAgICBwcmVjaXNpb24sIHJlY2FsbCwgZjEsIHN1cHBvcnQgPSBwcmVjaXNpb25fcmVjYWxsX2ZzY29yZV9zdXBwb3J0KAogICAgICAgIGxhYmVscywgcHJlZGljdGlvbnMsIGxhYmVscz1pbmRpY2VzLCB6ZXJvX2RpdmlzaW9uPTAKICAgICkKICAgIHJldHVybiBwZC5EYXRhRnJhbWUoCiAgICAgICAgewogICAgICAgICAgICAibGFiZWxfaW5kZXgiOiBpbmRpY2VzLAogICAgICAgICAgICAibGFiZWwiOiBjbGFzc19uYW1lcywKICAgICAgICAgICAgInByZWNpc2lvbiI6IHByZWNpc2lvbiwKICAgICAgICAgICAgInJlY2FsbCI6IHJlY2FsbCwKICAgICAgICAgICAgImYxIjogZjEsCiAgICAgICAgICAgICJzdXBwb3J0Ijogc3VwcG9ydC5hc3R5cGUoaW50KSwKICAgICAgICB9CiAgICApCgoKZGVmIHJ1bl9lcG9jaCgKICAgIG1vZGVsOiBubi5Nb2R1bGUsCiAgICBsb2FkZXI6IERhdGFMb2FkZXIsCiAgICBjcml0ZXJpb246IG5uLk1vZHVsZSwKICAgIGRldmljZTogdG9yY2guZGV2aWNlLAogICAgb3B0aW1pemVyOiB0b3JjaC5vcHRpbS5PcHRpbWl6ZXIgfCBOb25lID0gTm9uZSwKICAgIHNjYWxlcjogdG9yY2guYW1wLkdyYWRTY2FsZXIgfCBOb25lID0gTm9uZSwKICAgIGdyYWRfY2xpcDogZmxvYXQgPSAwLjAsCikgLT4gdHVwbGVbZGljdCwgbnAubmRhcnJheSwgbnAubmRhcnJheV06CiAgICB0cmFpbmluZyA9IG9wdGltaXplciBpcyBub3QgTm9uZQogICAgbW9kZWwudHJhaW4odHJhaW5pbmcpCiAgICBsb3NzZXM6IGxpc3RbZmxvYXRdID0gW10KICAgIGxvZ2l0c19hbGw6IGxpc3RbbnAubmRhcnJheV0gPSBbXQogICAgbGFiZWxzX2FsbDogbGlzdFtucC5uZGFycmF5XSA9IFtdCgogICAgZm9yIGNsaXBzLCBsYWJlbHMsIF8gaW4gbG9hZGVyOgogICAgICAgIGNsaXBzID0gY2xpcHMudG8oZGV2aWNlLCBub25fYmxvY2tpbmc9VHJ1ZSkKICAgICAgICBsYWJlbHMgPSBsYWJlbHMudG8oZGV2aWNlLCBub25fYmxvY2tpbmc9VHJ1ZSkKICAgICAgICBpZiB0cmFpbmluZzoKICAgICAgICAgICAgb3B0aW1pemVyLnplcm9fZ3JhZChzZXRfdG9fbm9uZT1UcnVlKQogICAgICAgIHdpdGggdG9yY2guYXV0b2Nhc3QoZGV2aWNlX3R5cGU9ZGV2aWNlLnR5cGUsIGVuYWJsZWQ9ZGV2aWNlLnR5cGUgPT0gImN1ZGEiKToKICAgICAgICAgICAgbG9naXRzID0gbW9kZWwoY2xpcHMpCiAgICAgICAgICAgIGxvc3MgPSBjcml0ZXJpb24obG9naXRzLCBsYWJlbHMpCiAgICAgICAgaWYgdHJhaW5pbmc6CiAgICAgICAgICAgIGlmIHNjYWxlciBpcyBOb25lOgogICAgICAgICAgICAgICAgcmFpc2UgUnVudGltZUVycm9yKCJBIGdyYWRpZW50IHNjYWxlciBpcyByZXF1aXJlZCBmb3IgdHJhaW5pbmcuIikKICAgICAgICAgICAgc2NhbGVyLnNjYWxlKGxvc3MpLmJhY2t3YXJkKCkKICAgICAgICAgICAgaWYgZ3JhZF9jbGlwID4gMDoKICAgICAgICAgICAgICAgIHNjYWxlci51bnNjYWxlXyhvcHRpbWl6ZXIpCiAgICAgICAgICAgICAgICBubi51dGlscy5jbGlwX2dyYWRfbm9ybV8obW9kZWwucGFyYW1ldGVycygpLCBncmFkX2NsaXApCiAgICAgICAgICAgIHNjYWxlci5zdGVwKG9wdGltaXplcikKICAgICAgICAgICAgc2NhbGVyLnVwZGF0ZSgpCiAgICAgICAgbG9zc2VzLmFwcGVuZChmbG9hdChsb3NzLmRldGFjaCgpLmNwdSgpKSkKICAgICAgICBsb2dpdHNfYWxsLmFwcGVuZChsb2dpdHMuZGV0YWNoKCkuY3B1KCkubnVtcHkoKSkKICAgICAgICBsYWJlbHNfYWxsLmFwcGVuZChsYWJlbHMuZGV0YWNoKCkuY3B1KCkubnVtcHkoKSkKCiAgICBpZiBub3QgbG9naXRzX2FsbDoKICAgICAgICByYWlzZSBSdW50aW1lRXJyb3IoIlRoZSBkYXRhIGxvYWRlciB5aWVsZGVkIG5vIGJhdGNoZXMuIikKICAgIGxvZ2l0c19ucCA9IG5wLmNvbmNhdGVuYXRlKGxvZ2l0c19hbGwpCiAgICBsYWJlbHNfbnAgPSBucC5jb25jYXRlbmF0ZShsYWJlbHNfYWxsKQogICAgcmVzdWx0ID0gY2xhc3NpZmljYXRpb25fbWV0cmljcyhsb2dpdHNfbnAsIGxhYmVsc19ucCkKICAgIHJlc3VsdFsibG9zcyJdID0gZmxvYXQobnAubWVhbihsb3NzZXMpKQogICAgcmV0dXJuIHJlc3VsdCwgbGFiZWxzX25wLCBsb2dpdHNfbnAKCgpkZWYgbG9hZF9jaGVja3BvaW50KHBhdGg6IFBhdGgsIGRldmljZTogdG9yY2guZGV2aWNlKSAtPiBkaWN0OgogICAgdHJ5OgogICAgICAgIHJldHVybiB0b3JjaC5sb2FkKHBhdGgsIG1hcF9sb2NhdGlvbj1kZXZpY2UsIHdlaWdodHNfb25seT1GYWxzZSkKICAgIGV4Y2VwdCBUeXBlRXJyb3I6CiAgICAgICAgcmV0dXJuIHRvcmNoLmxvYWQocGF0aCwgbWFwX2xvY2F0aW9uPWRldmljZSkKCgpkZWYgbWFpbigpIC0+IE5vbmU6CiAgICBwYXJzZXIgPSBhcmdwYXJzZS5Bcmd1bWVudFBhcnNlcihkZXNjcmlwdGlvbj0iUmVzdW1hYmxlIGJhbGFuY2VkIDNELUNOTiB0cmFpbmluZyBvbiBNRVZBLiIpCiAgICBwYXJzZXIuYWRkX2FyZ3VtZW50KCItLW1hbmlmZXN0IiwgZGVmYXVsdD0iZGF0YS9wcm9jZXNzZWQvbWV2YV9hY3Rpdml0eS9tYW5pZmVzdC5qc29ubCIpCiAgICBwYXJzZXIuYWRkX2FyZ3VtZW50KCItLWxhYmVscyIsIGRlZmF1bHQ9ImRhdGEvcHJvY2Vzc2VkL21ldmFfYWN0aXZpdHkvbGFiZWxzLmpzb24iKQogICAgcGFyc2VyLmFkZF9hcmd1bWVudCgiLS1vdXRwdXQiLCBkZWZhdWx0PSJvdXRwdXRzL21ldmFfYWN0aXZpdHlfcmVzdW1hYmxlIikKICAgIHBhcnNlci5hZGRfYXJndW1lbnQoIi0tYmFja2JvbmUiLCBjaG9pY2VzPVsicjNkXzE4IiwgInRpbnkzZCJdLCBkZWZhdWx0PSJyM2RfMTgiKQogICAgcGFyc2VyLmFkZF9hcmd1bWVudCgiLS1lcG9jaHMiLCB0eXBlPWludCwgZGVmYXVsdD04KQogICAgcGFyc2VyLmFkZF9hcmd1bWVudCgiLS1iYXRjaC1zaXplIiwgdHlwZT1pbnQsIGRlZmF1bHQ9MSkKICAgIHBhcnNlci5hZGRfYXJndW1lbnQoIi0td29ya2VycyIsIHR5cGU9aW50LCBkZWZhdWx0PTApCiAgICBwYXJzZXIuYWRkX2FyZ3VtZW50KCItLWZyYW1lcyIsIHR5cGU9aW50LCBkZWZhdWx0PTE2KQogICAgcGFyc2VyLmFkZF9hcmd1bWVudCgiLS1zaXplIiwgdHlwZT1pbnQsIGRlZmF1bHQ9MTEyKQogICAgcGFyc2VyLmFkZF9hcmd1bWVudCgiLS1sciIsIHR5cGU9ZmxvYXQsIGRlZmF1bHQ9MWUtNCkKICAgIHBhcnNlci5hZGRfYXJndW1lbnQoIi0td2VpZ2h0LWRlY2F5IiwgdHlwZT1mbG9hdCwgZGVmYXVsdD0xZS00KQogICAgcGFyc2VyLmFkZF9hcmd1bWVudCgiLS1uby1wcmV0cmFpbmVkIiwgYWN0aW9uPSJzdG9yZV90cnVlIikKICAgIHBhcnNlci5hZGRfYXJndW1lbnQoIi0tZnJlZXplLWJhY2tib25lIiwgYWN0aW9uPSJzdG9yZV90cnVlIikKICAgIHBhcnNlci5hZGRfYXJndW1lbnQoIi0tZnVsbC1mcmFtZSIsIGFjdGlvbj0ic3RvcmVfdHJ1ZSIpCiAgICBwYXJzZXIuYWRkX2FyZ3VtZW50KCItLXNlZWQiLCB0eXBlPWludCwgZGVmYXVsdD00MikKICAgIHBhcnNlci5hZGRfYXJndW1lbnQoIi0tZGV2aWNlIiwgZGVmYXVsdD0iYXV0byIpCiAgICBwYXJzZXIuYWRkX2FyZ3VtZW50KCItLXJlc3VtZSIsIGFjdGlvbj0ic3RvcmVfdHJ1ZSIpCiAgICBwYXJzZXIuYWRkX2FyZ3VtZW50KCItLWJhbGFuY2UtbW9kZSIsIGNob2ljZXM9WyJub25lIiwgImxvc3MiLCAic2FtcGxlciIsICJib3RoIl0sIGRlZmF1bHQ9Imxvc3MiKQogICAgcGFyc2VyLmFkZF9hcmd1bWVudCgiLS1jbGFzcy13ZWlnaHQtcG93ZXIiLCB0eXBlPWZsb2F0LCBkZWZhdWx0PTAuNSkKICAgIHBhcnNlci5hZGRfYXJndW1lbnQoIi0tbWF4LWNsYXNzLXdlaWdodCIsIHR5cGU9ZmxvYXQsIGRlZmF1bHQ9NS4wKQogICAgcGFyc2VyLmFkZF9hcmd1bWVudCgiLS1sYWJlbC1zbW9vdGhpbmciLCB0eXBlPWZsb2F0LCBkZWZhdWx0PTAuMDUpCiAgICBwYXJzZXIuYWRkX2FyZ3VtZW50KCItLWdyYWQtY2xpcCIsIHR5cGU9ZmxvYXQsIGRlZmF1bHQ9MS4wKQogICAgcGFyc2VyLmFkZF9hcmd1bWVudCgiLS1wYXRpZW5jZSIsIHR5cGU9aW50LCBkZWZhdWx0PTMpCiAgICBwYXJzZXIuYWRkX2FyZ3VtZW50KCItLW1pbi1kZWx0YSIsIHR5cGU9ZmxvYXQsIGRlZmF1bHQ9MWUtNCkKICAgIHBhcnNlci5hZGRfYXJndW1lbnQoIi0tbHItcGF0aWVuY2UiLCB0eXBlPWludCwgZGVmYXVsdD0xKQogICAgcGFyc2VyLmFkZF9hcmd1bWVudCgiLS1sci1mYWN0b3IiLCB0eXBlPWZsb2F0LCBkZWZhdWx0PTAuNSkKICAgIHBhcnNlci5hZGRfYXJndW1lbnQoIi0tbWluLWxyIiwgdHlwZT1mbG9hdCwgZGVmYXVsdD0xZS02KQogICAgYXJncyA9IHBhcnNlci5wYXJzZV9hcmdzKCkKCiAgICBpZiBhcmdzLmVwb2NocyA8IDEgb3IgYXJncy5iYXRjaF9zaXplIDwgMSBvciBhcmdzLnBhdGllbmNlIDwgMToKICAgICAgICByYWlzZSBTeXN0ZW1FeGl0KCJlcG9jaHMsIGJhdGNoLXNpemUgYW5kIHBhdGllbmNlIG11c3QgYmUgcG9zaXRpdmUuIikKICAgIGlmIG5vdCAwLjAgPD0gYXJncy5jbGFzc193ZWlnaHRfcG93ZXIgPD0gMS4wOgogICAgICAgIHJhaXNlIFN5c3RlbUV4aXQoIi0tY2xhc3Mtd2VpZ2h0LXBvd2VyIG11c3QgYmUgYmV0d2VlbiAwIGFuZCAxLiIpCgogICAgb3V0cHV0ID0gUGF0aChhcmdzLm91dHB1dCkKICAgIG91dHB1dC5ta2RpcihwYXJlbnRzPVRydWUsIGV4aXN0X29rPVRydWUpCiAgICBjb21wbGV0ZV9wYXRoID0gb3V0cHV0IC8gInRyYWluaW5nX2NvbXBsZXRlLmpzb24iCiAgICBpZiBjb21wbGV0ZV9wYXRoLmV4aXN0cygpOgogICAgICAgIHByaW50KGYiVHJhaW5pbmcgYWxyZWFkeSBjb21wbGV0ZToge2NvbXBsZXRlX3BhdGh9IikKICAgICAgICByZXR1cm4KCiAgICBzZWVkX2V2ZXJ5dGhpbmcoYXJncy5zZWVkKQogICAgbGFiZWxfbWFwID0ganNvbi5sb2FkcyhQYXRoKGFyZ3MubGFiZWxzKS5yZWFkX3RleHQoZW5jb2Rpbmc9InV0Zi04IikpCiAgICBudW1fY2xhc3NlcyA9IGxlbihsYWJlbF9tYXApCiAgICBjbGFzc19uYW1lcyA9IHJlc29sdmVfY2xhc3NfbmFtZXMobGFiZWxfbWFwLCBudW1fY2xhc3NlcykKCiAgICB0cmFpbl9kYXRhID0gTWV2YUFjdGl2aXR5RGF0YXNldChhcmdzLm1hbmlmZXN0LCAidHJhaW4iLCBhcmdzLmZyYW1lcywgYXJncy5zaXplLCBub3QgYXJncy5mdWxsX2ZyYW1lLCBUcnVlKQogICAgdHJ5OgogICAgICAgIHZhbF9kYXRhID0gTWV2YUFjdGl2aXR5RGF0YXNldChhcmdzLm1hbmlmZXN0LCAidmFsIiwgYXJncy5mcmFtZXMsIGFyZ3Muc2l6ZSwgbm90IGFyZ3MuZnVsbF9mcmFtZSwgRmFsc2UpCiAgICBleGNlcHQgVmFsdWVFcnJvcjoKICAgICAgICB2YWxfZGF0YSA9IE1ldmFBY3Rpdml0eURhdGFzZXQoYXJncy5tYW5pZmVzdCwgInRlc3QiLCBhcmdzLmZyYW1lcywgYXJncy5zaXplLCBub3QgYXJncy5mdWxsX2ZyYW1lLCBGYWxzZSkKCiAgICB0cmFpbl9sYWJlbHMgPSByZWFkX3NwbGl0X2xhYmVsX2luZGljZXMoYXJncy5tYW5pZmVzdCwgInRyYWluIikKICAgIGlmIGxlbih0cmFpbl9sYWJlbHMpICE9IGxlbih0cmFpbl9kYXRhKToKICAgICAgICByYWlzZSBSdW50aW1lRXJyb3IoIk1hbmlmZXN0IGFuZCBkYXRhc2V0IHRyYWluIGxlbmd0aHMgZGlmZmVyLiIpCiAgICBjbGFzc19jb3VudHMsIGNsYXNzX3dlaWdodHMgPSBjb21wdXRlX2NsYXNzX3dlaWdodHMoCiAgICAgICAgdHJhaW5fbGFiZWxzLCBudW1fY2xhc3NlcywgYXJncy5jbGFzc193ZWlnaHRfcG93ZXIsIGFyZ3MubWF4X2NsYXNzX3dlaWdodAogICAgKQogICAgcGQuRGF0YUZyYW1lKAogICAgICAgIHsKICAgICAgICAgICAgImxhYmVsX2luZGV4IjogbnAuYXJhbmdlKG51bV9jbGFzc2VzKSwKICAgICAgICAgICAgImxhYmVsIjogY2xhc3NfbmFtZXMsCiAgICAgICAgICAgICJ0cmFpbl9jb3VudCI6IGNsYXNzX2NvdW50cywKICAgICAgICAgICAgImNsYXNzX3dlaWdodCI6IGNsYXNzX3dlaWdodHMsCiAgICAgICAgfQogICAgKS50b19jc3Yob3V0cHV0IC8gImNsYXNzX2JhbGFuY2UuY3N2IiwgaW5kZXg9RmFsc2UpCgogICAgZGF0YV9nZW5lcmF0b3IgPSB0b3JjaC5HZW5lcmF0b3IoKQogICAgZGF0YV9nZW5lcmF0b3IubWFudWFsX3NlZWQoYXJncy5zZWVkKQogICAgc2FtcGxlciA9IE5vbmUKICAgIHNodWZmbGUgPSBUcnVlCiAgICBpZiBhcmdzLmJhbGFuY2VfbW9kZSBpbiB7InNhbXBsZXIiLCAiYm90aCJ9OgogICAgICAgIHNhbXBsZV93ZWlnaHRzID0gY2xhc3Nfd2VpZ2h0c1tucC5hc2FycmF5KHRyYWluX2xhYmVscywgZHR5cGU9bnAuaW50NjQpXQogICAgICAgIHNhbXBsZXIgPSBXZWlnaHRlZFJhbmRvbVNhbXBsZXIoCiAgICAgICAgICAgIHRvcmNoLmFzX3RlbnNvcihzYW1wbGVfd2VpZ2h0cywgZHR5cGU9dG9yY2guZG91YmxlKSwKICAgICAgICAgICAgbnVtX3NhbXBsZXM9bGVuKHRyYWluX2xhYmVscyksCiAgICAgICAgICAgIHJlcGxhY2VtZW50PVRydWUsCiAgICAgICAgICAgIGdlbmVyYXRvcj1kYXRhX2dlbmVyYXRvciwKICAgICAgICApCiAgICAgICAgc2h1ZmZsZSA9IEZhbHNlCgogICAgdHJhaW5fbG9hZGVyID0gRGF0YUxvYWRlcigKICAgICAgICB0cmFpbl9kYXRhLAogICAgICAgIGJhdGNoX3NpemU9YXJncy5iYXRjaF9zaXplLAogICAgICAgIHNodWZmbGU9c2h1ZmZsZSwKICAgICAgICBzYW1wbGVyPXNhbXBsZXIsCiAgICAgICAgbnVtX3dvcmtlcnM9YXJncy53b3JrZXJzLAogICAgICAgIHBpbl9tZW1vcnk9dG9yY2guY3VkYS5pc19hdmFpbGFibGUoKSwKICAgICAgICBjb2xsYXRlX2ZuPWNvbGxhdGUsCiAgICAgICAgZ2VuZXJhdG9yPWRhdGFfZ2VuZXJhdG9yIGlmIHNhbXBsZXIgaXMgTm9uZSBlbHNlIE5vbmUsCiAgICApCiAgICB2YWxfbG9hZGVyID0gRGF0YUxvYWRlcigKICAgICAgICB2YWxfZGF0YSwKICAgICAgICBiYXRjaF9zaXplPWFyZ3MuYmF0Y2hfc2l6ZSwKICAgICAgICBzaHVmZmxlPUZhbHNlLAogICAgICAgIG51bV93b3JrZXJzPWFyZ3Mud29ya2VycywKICAgICAgICBwaW5fbWVtb3J5PXRvcmNoLmN1ZGEuaXNfYXZhaWxhYmxlKCksCiAgICAgICAgY29sbGF0ZV9mbj1jb2xsYXRlLAogICAgKQoKICAgIGRldmljZSA9IHRvcmNoLmRldmljZSgiY3VkYSIgaWYgYXJncy5kZXZpY2UgPT0gImF1dG8iIGFuZCB0b3JjaC5jdWRhLmlzX2F2YWlsYWJsZSgpIGVsc2UgKCJjcHUiIGlmIGFyZ3MuZGV2aWNlID09ICJhdXRvIiBlbHNlIGFyZ3MuZGV2aWNlKSkKICAgIHByaW50KGYiRGV2aWNlOiB7ZGV2aWNlfSIpCiAgICBwcmludChmIlRyYWluIHNhbXBsZXM6IHtsZW4odHJhaW5fZGF0YSl9IHwgVmFsaWRhdGlvbiBzYW1wbGVzOiB7bGVuKHZhbF9kYXRhKX0gfCBDbGFzc2VzOiB7bnVtX2NsYXNzZXN9IikKICAgIHByaW50KAogICAgICAgIGYiQmFsYW5jZSBtb2RlOiB7YXJncy5iYWxhbmNlX21vZGV9IHwgdHJhaW4gY291bnQgcmFuZ2U6IHtpbnQoY2xhc3NfY291bnRzLm1pbigpKX0te2ludChjbGFzc19jb3VudHMubWF4KCkpfSB8ICIKICAgICAgICBmIndlaWdodCByYW5nZToge2Zsb2F0KGNsYXNzX3dlaWdodHMubWluKCkpOi4zZn0te2Zsb2F0KGNsYXNzX3dlaWdodHMubWF4KCkpOi4zZn0iCiAgICApCgogICAgbW9kZWwgPSBidWlsZF9hY3Rpdml0eV9tb2RlbCgKICAgICAgICBudW1fY2xhc3NlcywKICAgICAgICBiYWNrYm9uZT1hcmdzLmJhY2tib25lLAogICAgICAgIHByZXRyYWluZWQ9bm90IGFyZ3Mubm9fcHJldHJhaW5lZCwKICAgICAgICBmcmVlemVfYmFja2JvbmU9YXJncy5mcmVlemVfYmFja2JvbmUsCiAgICApLnRvKGRldmljZSkKICAgIHRyYWluYWJsZV9wYXJhbWV0ZXJzID0gW3AgZm9yIHAgaW4gbW9kZWwucGFyYW1ldGVycygpIGlmIHAucmVxdWlyZXNfZ3JhZF0KICAgIG9wdGltaXplciA9IHRvcmNoLm9wdGltLkFkYW1XKHRyYWluYWJsZV9wYXJhbWV0ZXJzLCBscj1hcmdzLmxyLCB3ZWlnaHRfZGVjYXk9YXJncy53ZWlnaHRfZGVjYXkpCiAgICBzY2hlZHVsZXIgPSB0b3JjaC5vcHRpbS5scl9zY2hlZHVsZXIuUmVkdWNlTFJPblBsYXRlYXUoCiAgICAgICAgb3B0aW1pemVyLCBtb2RlPSJtYXgiLCBmYWN0b3I9YXJncy5scl9mYWN0b3IsIHBhdGllbmNlPWFyZ3MubHJfcGF0aWVuY2UsIG1pbl9scj1hcmdzLm1pbl9scgogICAgKQogICAgbG9zc193ZWlnaHQgPSBOb25lCiAgICBpZiBhcmdzLmJhbGFuY2VfbW9kZSBpbiB7Imxvc3MiLCAiYm90aCJ9OgogICAgICAgIGxvc3Nfd2VpZ2h0ID0gdG9yY2guYXNfdGVuc29yKGNsYXNzX3dlaWdodHMsIGR0eXBlPXRvcmNoLmZsb2F0MzIsIGRldmljZT1kZXZpY2UpCiAgICB0cmFpbl9jcml0ZXJpb24gPSBubi5Dcm9zc0VudHJvcHlMb3NzKHdlaWdodD1sb3NzX3dlaWdodCwgbGFiZWxfc21vb3RoaW5nPWFyZ3MubGFiZWxfc21vb3RoaW5nKQogICAgZXZhbF9jcml0ZXJpb24gPSBubi5Dcm9zc0VudHJvcHlMb3NzKGxhYmVsX3Ntb290aGluZz1hcmdzLmxhYmVsX3Ntb290aGluZykKICAgIHNjYWxlciA9IHRvcmNoLmFtcC5HcmFkU2NhbGVyKCJjdWRhIiwgZW5hYmxlZD1kZXZpY2UudHlwZSA9PSAiY3VkYSIpCgogICAgY29uZmlnID0gdmFycyhhcmdzKSB8IHsKICAgICAgICAibnVtX2NsYXNzZXMiOiBudW1fY2xhc3NlcywKICAgICAgICAibGFiZWxfbWFwIjogbGFiZWxfbWFwLAogICAgICAgICJkZXZpY2VfcmVzb2x2ZWQiOiBzdHIoZGV2aWNlKSwKICAgICAgICAidHJhaW5fY2xhc3NfY291bnRzIjogY2xhc3NfY291bnRzLnRvbGlzdCgpLAogICAgICAgICJyZXNvbHZlZF9jbGFzc193ZWlnaHRzIjogY2xhc3Nfd2VpZ2h0cy50b2xpc3QoKSwKICAgICAgICAicmVzdW1lX3ZlcnNpb24iOiBSRVNVTUVfVkVSU0lPTiwKICAgIH0KICAgIGF0b21pY193cml0ZV9qc29uKGNvbmZpZywgb3V0cHV0IC8gImNvbmZpZy5qc29uIikKCiAgICBoaXN0b3J5OiBsaXN0W2RpY3RdID0gW10KICAgIGJlc3RfZjEgPSAtMS4wCiAgICBiZXN0X2Vwb2NoID0gMAogICAgZXBvY2hzX3dpdGhvdXRfaW1wcm92ZW1lbnQgPSAwCiAgICBzdGFydF9lcG9jaCA9IDEKICAgIGxhc3RfcGF0aCA9IG91dHB1dCAvICJsYXN0LnB0IgoKICAgIGlmIGFyZ3MucmVzdW1lIGFuZCBsYXN0X3BhdGguZXhpc3RzKCk6CiAgICAgICAgY2hlY2twb2ludCA9IGxvYWRfY2hlY2twb2ludChsYXN0X3BhdGgsIGRldmljZSkKICAgICAgICBpZiBjaGVja3BvaW50LmdldCgicmVzdW1lX3ZlcnNpb24iKSA9PSBSRVNVTUVfVkVSU0lPTiBhbmQgIm9wdGltaXplciIgaW4gY2hlY2twb2ludDoKICAgICAgICAgICAgbW9kZWwubG9hZF9zdGF0ZV9kaWN0KGNoZWNrcG9pbnRbIm1vZGVsIl0pCiAgICAgICAgICAgIG9wdGltaXplci5sb2FkX3N0YXRlX2RpY3QoY2hlY2twb2ludFsib3B0aW1pemVyIl0pCiAgICAgICAgICAgIHNjaGVkdWxlci5sb2FkX3N0YXRlX2RpY3QoY2hlY2twb2ludFsic2NoZWR1bGVyIl0pCiAgICAgICAgICAgIGlmIGNoZWNrcG9pbnQuZ2V0KCJzY2FsZXIiKToKICAgICAgICAgICAgICAgIHNjYWxlci5sb2FkX3N0YXRlX2RpY3QoY2hlY2twb2ludFsic2NhbGVyIl0pCiAgICAgICAgICAgIGJlc3RfZjEgPSBmbG9hdChjaGVja3BvaW50LmdldCgiYmVzdF9mMSIsIC0xLjApKQogICAgICAgICAgICBiZXN0X2Vwb2NoID0gaW50KGNoZWNrcG9pbnQuZ2V0KCJiZXN0X2Vwb2NoIiwgMCkpCiAgICAgICAgICAgIGVwb2Noc193aXRob3V0X2ltcHJvdmVtZW50ID0gaW50KGNoZWNrcG9pbnQuZ2V0KCJlcG9jaHNfd2l0aG91dF9pbXByb3ZlbWVudCIsIDApKQogICAgICAgICAgICBzdGFydF9lcG9jaCA9IGludChjaGVja3BvaW50WyJlcG9jaCJdKSArIDEKICAgICAgICAgICAgaWYgKG91dHB1dCAvICJoaXN0b3J5LmNzdiIpLmV4aXN0cygpOgogICAgICAgICAgICAgICAgaGlzdG9yeSA9IHBkLnJlYWRfY3N2KG91dHB1dCAvICJoaXN0b3J5LmNzdiIpLnRvX2RpY3QoInJlY29yZHMiKQogICAgICAgICAgICBpZiBjaGVja3BvaW50LmdldCgicHl0aG9uX3JhbmRvbV9zdGF0ZSIpIGlzIG5vdCBOb25lOgogICAgICAgICAgICAgICAgcmFuZG9tLnNldHN0YXRlKGNoZWNrcG9pbnRbInB5dGhvbl9yYW5kb21fc3RhdGUiXSkKICAgICAgICAgICAgaWYgY2hlY2twb2ludC5nZXQoIm51bXB5X3JhbmRvbV9zdGF0ZSIpIGlzIG5vdCBOb25lOgogICAgICAgICAgICAgICAgbnAucmFuZG9tLnNldF9zdGF0ZShjaGVja3BvaW50WyJudW1weV9yYW5kb21fc3RhdGUiXSkKICAgICAgICAgICAgaWYgY2hlY2twb2ludC5nZXQoInRvcmNoX3JhbmRvbV9zdGF0ZSIpIGlzIG5vdCBOb25lOgogICAgICAgICAgICAgICAgdG9yY2guc2V0X3JuZ19zdGF0ZShjaGVja3BvaW50WyJ0b3JjaF9yYW5kb21fc3RhdGUiXSkKICAgICAgICAgICAgaWYgdG9yY2guY3VkYS5pc19hdmFpbGFibGUoKSBhbmQgY2hlY2twb2ludC5nZXQoImN1ZGFfcmFuZG9tX3N0YXRlIikgaXMgbm90IE5vbmU6CiAgICAgICAgICAgICAgICB0b3JjaC5jdWRhLnNldF9ybmdfc3RhdGVfYWxsKGNoZWNrcG9pbnRbImN1ZGFfcmFuZG9tX3N0YXRlIl0pCiAgICAgICAgICAgIGlmIGNoZWNrcG9pbnQuZ2V0KCJkYXRhX2dlbmVyYXRvcl9zdGF0ZSIpIGlzIG5vdCBOb25lOgogICAgICAgICAgICAgICAgZGF0YV9nZW5lcmF0b3Iuc2V0X3N0YXRlKGNoZWNrcG9pbnRbImRhdGFfZ2VuZXJhdG9yX3N0YXRlIl0pCiAgICAgICAgICAgIHByaW50KGYiUmVzdW1pbmcgZnJvbSBjb21wbGV0ZWQgZXBvY2gge3N0YXJ0X2Vwb2NoIC0gMX07IG5leHQgZXBvY2ggaXMge3N0YXJ0X2Vwb2NofS4iKQogICAgICAgIGVsc2U6CiAgICAgICAgICAgIHByaW50KCJFeGlzdGluZyBsYXN0LnB0IGlzIGZyb20gdGhlIG9sZGVyIG5vbi1yZXN1bWFibGUgdHJhaW5lcjsgc3RhcnRpbmcgdGhpcyBydW4gZnJvbSBlcG9jaCAxLiIpCgogICAgZmluYWxfZXBvY2ggPSBzdGFydF9lcG9jaCAtIDEKICAgIGZvciBlcG9jaCBpbiByYW5nZShzdGFydF9lcG9jaCwgYXJncy5lcG9jaHMgKyAxKToKICAgICAgICB0cmFpbl9tZXRyaWNzLCBfLCBfID0gcnVuX2Vwb2NoKAogICAgICAgICAgICBtb2RlbCwgdHJhaW5fbG9hZGVyLCB0cmFpbl9jcml0ZXJpb24sIGRldmljZSwgb3B0aW1pemVyLCBzY2FsZXIsIGFyZ3MuZ3JhZF9jbGlwCiAgICAgICAgKQogICAgICAgIHdpdGggdG9yY2gubm9fZ3JhZCgpOgogICAgICAgICAgICB2YWxfbWV0cmljcywgdmFsX2xhYmVscywgdmFsX2xvZ2l0cyA9IHJ1bl9lcG9jaChtb2RlbCwgdmFsX2xvYWRlciwgZXZhbF9jcml0ZXJpb24sIGRldmljZSkKICAgICAgICBzY2hlZHVsZXIuc3RlcCh2YWxfbWV0cmljc1sibWFjcm9fZjEiXSkKICAgICAgICBjdXJyZW50X2xyID0gZmxvYXQob3B0aW1pemVyLnBhcmFtX2dyb3Vwc1swXVsibHIiXSkKICAgICAgICByb3cgPSB7ImVwb2NoIjogZXBvY2gsICJsciI6IGN1cnJlbnRfbHJ9CiAgICAgICAgcm93LnVwZGF0ZSh7ZiJ0cmFpbl97a2V5fSI6IHZhbHVlIGZvciBrZXksIHZhbHVlIGluIHRyYWluX21ldHJpY3MuaXRlbXMoKX0pCiAgICAgICAgcm93LnVwZGF0ZSh7ZiJ2YWxfe2tleX0iOiB2YWx1ZSBmb3Iga2V5LCB2YWx1ZSBpbiB2YWxfbWV0cmljcy5pdGVtcygpfSkKICAgICAgICBoaXN0b3J5ID0gW3IgZm9yIHIgaW4gaGlzdG9yeSBpZiBpbnQoclsiZXBvY2giXSkgIT0gZXBvY2hdCiAgICAgICAgaGlzdG9yeS5hcHBlbmQocm93KQogICAgICAgIGhpc3Rvcnkuc29ydChrZXk9bGFtYmRhIHI6IGludChyWyJlcG9jaCJdKSkKICAgICAgICBwZC5EYXRhRnJhbWUoaGlzdG9yeSkudG9fY3N2KG91dHB1dCAvICJoaXN0b3J5LmNzdiIsIGluZGV4PUZhbHNlKQoKICAgICAgICB2YWxfcGVyX2NsYXNzID0gcGVyX2NsYXNzX2RhdGFmcmFtZSh2YWxfbGFiZWxzLCB2YWxfbG9naXRzLCBjbGFzc19uYW1lcykKICAgICAgICB2YWxfcGVyX2NsYXNzLnRvX2NzdihvdXRwdXQgLyAidmFsX3Blcl9jbGFzc19sYXRlc3QuY3N2IiwgaW5kZXg9RmFsc2UpCiAgICAgICAgcHJpbnQoCiAgICAgICAgICAgIGYiRXBvY2gge2Vwb2NoOjAzZH0ve2FyZ3MuZXBvY2hzfSBscj17Y3VycmVudF9scjouMmV9ICIKICAgICAgICAgICAgZiJ0cmFpbl9sb3NzPXt0cmFpbl9tZXRyaWNzWydsb3NzJ106LjRmfSB0cmFpbl9mMT17dHJhaW5fbWV0cmljc1snbWFjcm9fZjEnXTouNGZ9ICIKICAgICAgICAgICAgZiJ2YWxfbG9zcz17dmFsX21ldHJpY3NbJ2xvc3MnXTouNGZ9IHZhbF9mMT17dmFsX21ldHJpY3NbJ21hY3JvX2YxJ106LjRmfSAiCiAgICAgICAgICAgIGYidmFsX2FjYz17dmFsX21ldHJpY3NbJ2FjY3VyYWN5J106LjRmfSIKICAgICAgICApCgogICAgICAgIGltcHJvdmVkID0gdmFsX21ldHJpY3NbIm1hY3JvX2YxIl0gPiBiZXN0X2YxICsgYXJncy5taW5fZGVsdGEKICAgICAgICBpZiBpbXByb3ZlZDoKICAgICAgICAgICAgYmVzdF9mMSA9IGZsb2F0KHZhbF9tZXRyaWNzWyJtYWNyb19mMSJdKQogICAgICAgICAgICBiZXN0X2Vwb2NoID0gZXBvY2gKICAgICAgICAgICAgZXBvY2hzX3dpdGhvdXRfaW1wcm92ZW1lbnQgPSAwCiAgICAgICAgZWxzZToKICAgICAgICAgICAgZXBvY2hzX3dpdGhvdXRfaW1wcm92ZW1lbnQgKz0gMQoKICAgICAgICBjaGVja3BvaW50ID0gewogICAgICAgICAgICAicmVzdW1lX3ZlcnNpb24iOiBSRVNVTUVfVkVSU0lPTiwKICAgICAgICAgICAgIm1vZGVsIjogbW9kZWwuc3RhdGVfZGljdCgpLAogICAgICAgICAgICAib3B0aW1pemVyIjogb3B0aW1pemVyLnN0YXRlX2RpY3QoKSwKICAgICAgICAgICAgInNjaGVkdWxlciI6IHNjaGVkdWxlci5zdGF0ZV9kaWN0KCksCiAgICAgICAgICAgICJzY2FsZXIiOiBzY2FsZXIuc3RhdGVfZGljdCgpLAogICAgICAgICAgICAiZXBvY2giOiBlcG9jaCwKICAgICAgICAgICAgImJlc3RfZjEiOiBiZXN0X2YxLAogICAgICAgICAgICAiYmVzdF9lcG9jaCI6IGJlc3RfZXBvY2gsCiAgICAgICAgICAgICJlcG9jaHNfd2l0aG91dF9pbXByb3ZlbWVudCI6IGVwb2Noc193aXRob3V0X2ltcHJvdmVtZW50LAogICAgICAgICAgICAibGFiZWxfbWFwIjogbGFiZWxfbWFwLAogICAgICAgICAgICAiYmFja2JvbmUiOiBhcmdzLmJhY2tib25lLAogICAgICAgICAgICAiZnJhbWVzIjogYXJncy5mcmFtZXMsCiAgICAgICAgICAgICJzaXplIjogYXJncy5zaXplLAogICAgICAgICAgICAiYWN0b3JfY3JvcCI6IG5vdCBhcmdzLmZ1bGxfZnJhbWUsCiAgICAgICAgICAgICJtZXRyaWNzIjogdmFsX21ldHJpY3MsCiAgICAgICAgICAgICJiYWxhbmNlX21vZGUiOiBhcmdzLmJhbGFuY2VfbW9kZSwKICAgICAgICAgICAgImNsYXNzX2NvdW50cyI6IGNsYXNzX2NvdW50cy50b2xpc3QoKSwKICAgICAgICAgICAgImNsYXNzX3dlaWdodHMiOiBjbGFzc193ZWlnaHRzLnRvbGlzdCgpLAogICAgICAgICAgICAicHl0aG9uX3JhbmRvbV9zdGF0ZSI6IHJhbmRvbS5nZXRzdGF0ZSgpLAogICAgICAgICAgICAibnVtcHlfcmFuZG9tX3N0YXRlIjogbnAucmFuZG9tLmdldF9zdGF0ZSgpLAogICAgICAgICAgICAidG9yY2hfcmFuZG9tX3N0YXRlIjogdG9yY2guZ2V0X3JuZ19zdGF0ZSgpLAogICAgICAgICAgICAiY3VkYV9yYW5kb21fc3RhdGUiOiB0b3JjaC5jdWRhLmdldF9ybmdfc3RhdGVfYWxsKCkgaWYgdG9yY2guY3VkYS5pc19hdmFpbGFibGUoKSBlbHNlIE5vbmUsCiAgICAgICAgICAgICJkYXRhX2dlbmVyYXRvcl9zdGF0ZSI6IGRhdGFfZ2VuZXJhdG9yLmdldF9zdGF0ZSgpLAogICAgICAgIH0KICAgICAgICBhdG9taWNfdG9yY2hfc2F2ZShjaGVja3BvaW50LCBsYXN0X3BhdGgpCgogICAgICAgIGlmIGltcHJvdmVkOgogICAgICAgICAgICBhdG9taWNfdG9yY2hfc2F2ZShjaGVja3BvaW50LCBvdXRwdXQgLyAiYmVzdC5wdCIpCiAgICAgICAgICAgIHZhbF9wZXJfY2xhc3MudG9fY3N2KG91dHB1dCAvICJiZXN0X3ZhbF9wZXJfY2xhc3MuY3N2IiwgaW5kZXg9RmFsc2UpCiAgICAgICAgICAgIHByZWRpY3Rpb25zID0gdmFsX2xvZ2l0cy5hcmdtYXgoYXhpcz0xKQogICAgICAgICAgICBtYXRyaXggPSBjb25mdXNpb25fbWF0cml4KHZhbF9sYWJlbHMsIHByZWRpY3Rpb25zLCBsYWJlbHM9bnAuYXJhbmdlKG51bV9jbGFzc2VzKSkKICAgICAgICAgICAgcGQuRGF0YUZyYW1lKG1hdHJpeCwgaW5kZXg9Y2xhc3NfbmFtZXMsIGNvbHVtbnM9Y2xhc3NfbmFtZXMpLnRvX2NzdigKICAgICAgICAgICAgICAgIG91dHB1dCAvICJiZXN0X3ZhbF9jb25mdXNpb25fbWF0cml4LmNzdiIKICAgICAgICAgICAgKQoKICAgICAgICBmaW5hbF9lcG9jaCA9IGVwb2NoCiAgICAgICAgaWYgZXBvY2hzX3dpdGhvdXRfaW1wcm92ZW1lbnQgPj0gYXJncy5wYXRpZW5jZToKICAgICAgICAgICAgcHJpbnQoCiAgICAgICAgICAgICAgICBmIkVhcmx5IHN0b3BwaW5nIGF0IGVwb2NoIHtlcG9jaH06IG5vIG1hY3JvLUYxIGltcHJvdmVtZW50IGdyZWF0ZXIgdGhhbiAiCiAgICAgICAgICAgICAgICBmInthcmdzLm1pbl9kZWx0YTpnfSBmb3Ige2FyZ3MucGF0aWVuY2V9IGVwb2Nocy4iCiAgICAgICAgICAgICkKICAgICAgICAgICAgYnJlYWsKCiAgICBpZiBub3QgKG91dHB1dCAvICJiZXN0LnB0IikuZXhpc3RzKCk6CiAgICAgICAgcmFpc2UgUnVudGltZUVycm9yKCJUcmFpbmluZyBlbmRlZCB3aXRob3V0IGEgYmVzdC5wdCBjaGVja3BvaW50LiIpCiAgICBhdG9taWNfd3JpdGVfanNvbigKICAgICAgICB7CiAgICAgICAgICAgICJzdGF0dXMiOiAiY29tcGxldGUiLAogICAgICAgICAgICAiZmluYWxfZXBvY2giOiBmaW5hbF9lcG9jaCwKICAgICAgICAgICAgImJlc3RfZXBvY2giOiBiZXN0X2Vwb2NoLAogICAgICAgICAgICAiYmVzdF92YWxfbWFjcm9fZjEiOiBiZXN0X2YxLAogICAgICAgICAgICAiY29tcGxldGVkX2F0IjogcGQuVGltZXN0YW1wLnV0Y25vdygpLmlzb2Zvcm1hdCgpLAogICAgICAgIH0sCiAgICAgICAgY29tcGxldGVfcGF0aCwKICAgICkKICAgIHByaW50KGYiQmVzdCB2YWxpZGF0aW9uIG1hY3JvLUYxOiB7YmVzdF9mMTouNGZ9IGF0IGVwb2NoIHtiZXN0X2Vwb2NofSIpCiAgICBwcmludChmIkNoZWNrcG9pbnQ6IHtvdXRwdXQgLyAnYmVzdC5wdCd9IikKCgppZiBfX25hbWVfXyA9PSAiX19tYWluX18iOgogICAgbWFpbigpCg=='
$EvaluatorBase64 = 'ZnJvbSBfX2Z1dHVyZV9fIGltcG9ydCBhbm5vdGF0aW9ucwoKaW1wb3J0IHN5cwpmcm9tIHBhdGhsaWIgaW1wb3J0IFBhdGggYXMgX0Jvb3RzdHJhcFBhdGgKCl9QUk9KRUNUX1JPT1QgPSBfQm9vdHN0cmFwUGF0aChfX2ZpbGVfXykucmVzb2x2ZSgpLnBhcmVudHNbMV0KaWYgc3RyKF9QUk9KRUNUX1JPT1QpIG5vdCBpbiBzeXMucGF0aDoKICAgIHN5cy5wYXRoLmluc2VydCgwLCBzdHIoX1BST0pFQ1RfUk9PVCkpCgppbXBvcnQgYXJncGFyc2UKaW1wb3J0IGpzb24KaW1wb3J0IG1hdGgKaW1wb3J0IG9zCmltcG9ydCB0aW1lCmZyb20gcGF0aGxpYiBpbXBvcnQgUGF0aAoKaW1wb3J0IG1hdHBsb3RsaWIKbWF0cGxvdGxpYi51c2UoIkFnZyIpCmltcG9ydCBtYXRwbG90bGliLnB5cGxvdCBhcyBwbHQKaW1wb3J0IG51bXB5IGFzIG5wCmltcG9ydCBwYW5kYXMgYXMgcGQKaW1wb3J0IHRvcmNoCmZyb20gc2tsZWFybi5tZXRyaWNzIGltcG9ydCAoCiAgICBhY2N1cmFjeV9zY29yZSwKICAgIGF2ZXJhZ2VfcHJlY2lzaW9uX3Njb3JlLAogICAgY29uZnVzaW9uX21hdHJpeCwKICAgIGYxX3Njb3JlLAogICAgcHJlY2lzaW9uX3JlY2FsbF9mc2NvcmVfc3VwcG9ydCwKKQpmcm9tIHRvcmNoLnV0aWxzLmRhdGEgaW1wb3J0IERhdGFMb2FkZXIKCmZyb20gaW5jaWRlbnRncmFwaC5kZWVwLmFjdGl2aXR5X21vZGVsIGltcG9ydCBidWlsZF9hY3Rpdml0eV9tb2RlbApmcm9tIGluY2lkZW50Z3JhcGguZGVlcC52aWRlb19kYXRhc2V0IGltcG9ydCBNZXZhQWN0aXZpdHlEYXRhc2V0CgoKZGVmIGNvbGxhdGUoYmF0Y2gpOgogICAgY2xpcHMsIGxhYmVscywgbWV0YWRhdGEgPSB6aXAoKmJhdGNoKQogICAgcmV0dXJuIHRvcmNoLnN0YWNrKGNsaXBzKSwgdG9yY2guc3RhY2sobGFiZWxzKSwgbGlzdChtZXRhZGF0YSkKCgpkZWYgYXRvbWljX2pzb24ocGF5bG9hZCwgcGF0aDogUGF0aCkgLT4gTm9uZToKICAgIHRtcCA9IHBhdGgud2l0aF9zdWZmaXgocGF0aC5zdWZmaXggKyAiLnRtcCIpCiAgICB0bXAud3JpdGVfdGV4dChqc29uLmR1bXBzKHBheWxvYWQsIGluZGVudD0yKSwgZW5jb2Rpbmc9InV0Zi04IikKICAgIG9zLnJlcGxhY2UodG1wLCBwYXRoKQoKCmRlZiBsb2FkX2NoZWNrcG9pbnQocGF0aDogUGF0aCwgZGV2aWNlOiB0b3JjaC5kZXZpY2UpIC0+IGRpY3Q6CiAgICB0cnk6CiAgICAgICAgcmV0dXJuIHRvcmNoLmxvYWQocGF0aCwgbWFwX2xvY2F0aW9uPWRldmljZSwgd2VpZ2h0c19vbmx5PUZhbHNlKQogICAgZXhjZXB0IFR5cGVFcnJvcjoKICAgICAgICByZXR1cm4gdG9yY2gubG9hZChwYXRoLCBtYXBfbG9jYXRpb249ZGV2aWNlKQoKCmRlZiBjbGFzc19uYW1lc19mcm9tX21hcChsYWJlbF9tYXAsIG46IGludCkgLT4gbGlzdFtzdHJdOgogICAgbmFtZXMgPSBbZiJjbGFzc197aX0iIGZvciBpIGluIHJhbmdlKG4pXQogICAgaWYgaXNpbnN0YW5jZShsYWJlbF9tYXAsIGRpY3QpOgogICAgICAgIGlmIGFsbChpc2luc3RhbmNlKHYsIGludCkgZm9yIHYgaW4gbGFiZWxfbWFwLnZhbHVlcygpKToKICAgICAgICAgICAgZm9yIG5hbWUsIGlkeCBpbiBsYWJlbF9tYXAuaXRlbXMoKToKICAgICAgICAgICAgICAgIGlmIDAgPD0gaW50KGlkeCkgPCBuOgogICAgICAgICAgICAgICAgICAgIG5hbWVzW2ludChpZHgpXSA9IHN0cihuYW1lKQogICAgICAgIGVsc2U6CiAgICAgICAgICAgIGZvciBpZHgsIG5hbWUgaW4gbGFiZWxfbWFwLml0ZW1zKCk6CiAgICAgICAgICAgICAgICB0cnk6CiAgICAgICAgICAgICAgICAgICAgaWR4ID0gaW50KGlkeCkKICAgICAgICAgICAgICAgIGV4Y2VwdCBFeGNlcHRpb246CiAgICAgICAgICAgICAgICAgICAgY29udGludWUKICAgICAgICAgICAgICAgIGlmIDAgPD0gaWR4IDwgbjoKICAgICAgICAgICAgICAgICAgICBuYW1lc1tpZHhdID0gc3RyKG5hbWUpCiAgICBlbGlmIGlzaW5zdGFuY2UobGFiZWxfbWFwLCBsaXN0KToKICAgICAgICBuYW1lc1s6IG1pbihuLCBsZW4obGFiZWxfbWFwKSldID0gW3N0cih4KSBmb3IgeCBpbiBsYWJlbF9tYXBbOm5dXQogICAgcmV0dXJuIG5hbWVzCgoKZGVmIHNvZnRtYXgobG9naXRzOiBucC5uZGFycmF5KSAtPiBucC5uZGFycmF5OgogICAgeiA9IGxvZ2l0cyAtIGxvZ2l0cy5tYXgoYXhpcz0xLCBrZWVwZGltcz1UcnVlKQogICAgZXhwID0gbnAuZXhwKHopCiAgICByZXR1cm4gZXhwIC8gZXhwLnN1bShheGlzPTEsIGtlZXBkaW1zPVRydWUpCgoKZGVmIG1hY3JvX21hcChsYWJlbHM6IG5wLm5kYXJyYXksIHByb2JzOiBucC5uZGFycmF5LCBuX2NsYXNzZXM6IGludCkgLT4gZmxvYXQ6CiAgICB2YWx1ZXMgPSBbXQogICAgZm9yIGMgaW4gcmFuZ2Uobl9jbGFzc2VzKToKICAgICAgICB0cnV0aCA9IChsYWJlbHMgPT0gYykuYXN0eXBlKG5wLmludDMyKQogICAgICAgIGlmIHRydXRoLnN1bSgpID09IDA6CiAgICAgICAgICAgIGNvbnRpbnVlCiAgICAgICAgdmFsdWVzLmFwcGVuZChmbG9hdChhdmVyYWdlX3ByZWNpc2lvbl9zY29yZSh0cnV0aCwgcHJvYnNbOiwgY10pKSkKICAgIHJldHVybiBmbG9hdChucC5tZWFuKHZhbHVlcykpIGlmIHZhbHVlcyBlbHNlIGZsb2F0KCJuYW4iKQoKCmRlZiBjYWxpYnJhdGlvbl9zdGF0cyhsYWJlbHM6IG5wLm5kYXJyYXksIHByb2JzOiBucC5uZGFycmF5LCBiaW5zOiBpbnQgPSAxNSk6CiAgICBjb25maWRlbmNlID0gcHJvYnMubWF4KGF4aXM9MSkKICAgIHByZWRpY3Rpb24gPSBwcm9icy5hcmdtYXgoYXhpcz0xKQogICAgY29ycmVjdCA9IChwcmVkaWN0aW9uID09IGxhYmVscykuYXN0eXBlKG5wLmZsb2F0NjQpCiAgICByb3dzID0gW10KICAgIGVjZSA9IDAuMAogICAgZWRnZXMgPSBucC5saW5zcGFjZSgwLjAsIDEuMCwgYmlucyArIDEpCiAgICBmb3IgaSBpbiByYW5nZShiaW5zKToKICAgICAgICBsbywgaGkgPSBlZGdlc1tpXSwgZWRnZXNbaSArIDFdCiAgICAgICAgbWFzayA9IChjb25maWRlbmNlID4gbG8pICYgKGNvbmZpZGVuY2UgPD0gaGkpIGlmIGkgZWxzZSAoY29uZmlkZW5jZSA+PSBsbykgJiAoY29uZmlkZW5jZSA8PSBoaSkKICAgICAgICBjb3VudCA9IGludChtYXNrLnN1bSgpKQogICAgICAgIGlmIGNvdW50OgogICAgICAgICAgICBhdmdfY29uZiA9IGZsb2F0KGNvbmZpZGVuY2VbbWFza10ubWVhbigpKQogICAgICAgICAgICBhdmdfYWNjID0gZmxvYXQoY29ycmVjdFttYXNrXS5tZWFuKCkpCiAgICAgICAgICAgIGVjZSArPSBjb3VudCAvIGxlbihsYWJlbHMpICogYWJzKGF2Z19hY2MgLSBhdmdfY29uZikKICAgICAgICBlbHNlOgogICAgICAgICAgICBhdmdfY29uZiA9IGZsb2F0KCJuYW4iKQogICAgICAgICAgICBhdmdfYWNjID0gZmxvYXQoIm5hbiIpCiAgICAgICAgcm93cy5hcHBlbmQoeyJiaW4iOiBpICsgMSwgImxvd2VyIjogbG8sICJ1cHBlciI6IGhpLCAiY291bnQiOiBjb3VudCwgImFjY3VyYWN5IjogYXZnX2FjYywgImNvbmZpZGVuY2UiOiBhdmdfY29uZn0pCiAgICByZXR1cm4gZmxvYXQoZWNlKSwgcGQuRGF0YUZyYW1lKHJvd3MpCgoKZGVmIGJyaWVyX3Njb3JlKGxhYmVsczogbnAubmRhcnJheSwgcHJvYnM6IG5wLm5kYXJyYXksIG5fY2xhc3NlczogaW50KSAtPiBmbG9hdDoKICAgIG9uZV9ob3QgPSBucC5leWUobl9jbGFzc2VzLCBkdHlwZT1ucC5mbG9hdDY0KVtsYWJlbHNdCiAgICByZXR1cm4gZmxvYXQobnAubWVhbihucC5zdW0oKHByb2JzIC0gb25lX2hvdCkgKiogMiwgYXhpcz0xKSkpCgoKZGVmIG1ldHJpY3MobGFiZWxzOiBucC5uZGFycmF5LCBsb2dpdHM6IG5wLm5kYXJyYXksIG5fY2xhc3NlczogaW50KSAtPiBkaWN0OgogICAgcHJvYnMgPSBzb2Z0bWF4KGxvZ2l0cykKICAgIHByZWQgPSBwcm9icy5hcmdtYXgoYXhpcz0xKQogICAgZWNlLCBfID0gY2FsaWJyYXRpb25fc3RhdHMobGFiZWxzLCBwcm9icykKICAgIHJldHVybiB7CiAgICAgICAgImFjY3VyYWN5IjogZmxvYXQoYWNjdXJhY3lfc2NvcmUobGFiZWxzLCBwcmVkKSksCiAgICAgICAgIm1hY3JvX2YxIjogZmxvYXQoZjFfc2NvcmUobGFiZWxzLCBwcmVkLCBsYWJlbHM9bnAuYXJhbmdlKG5fY2xhc3NlcyksIGF2ZXJhZ2U9Im1hY3JvIiwgemVyb19kaXZpc2lvbj0wKSksCiAgICAgICAgIndlaWdodGVkX2YxIjogZmxvYXQoZjFfc2NvcmUobGFiZWxzLCBwcmVkLCBsYWJlbHM9bnAuYXJhbmdlKG5fY2xhc3NlcyksIGF2ZXJhZ2U9IndlaWdodGVkIiwgemVyb19kaXZpc2lvbj0wKSksCiAgICAgICAgImVjZSI6IGVjZSwKICAgICAgICAiYnJpZXIiOiBicmllcl9zY29yZShsYWJlbHMsIHByb2JzLCBuX2NsYXNzZXMpLAogICAgICAgICJtYWNyb19tYXAiOiBtYWNyb19tYXAobGFiZWxzLCBwcm9icywgbl9jbGFzc2VzKSwKICAgIH0KCgpkZWYgZml0X3RlbXBlcmF0dXJlKGxvZ2l0czogbnAubmRhcnJheSwgbGFiZWxzOiBucC5uZGFycmF5KSAtPiBmbG9hdDoKICAgIHggPSB0b3JjaC50ZW5zb3IobG9naXRzLCBkdHlwZT10b3JjaC5mbG9hdDY0KQogICAgeSA9IHRvcmNoLnRlbnNvcihsYWJlbHMsIGR0eXBlPXRvcmNoLmxvbmcpCiAgICBsb2dfdCA9IHRvcmNoLm5uLlBhcmFtZXRlcih0b3JjaC56ZXJvcygoKSwgZHR5cGU9dG9yY2guZmxvYXQ2NCkpCiAgICBvcHRpbWl6ZXIgPSB0b3JjaC5vcHRpbS5MQkZHUyhbbG9nX3RdLCBscj0wLjEsIG1heF9pdGVyPTgwLCBsaW5lX3NlYXJjaF9mbj0ic3Ryb25nX3dvbGZlIikKICAgIGNyaXRlcmlvbiA9IHRvcmNoLm5uLkNyb3NzRW50cm9weUxvc3MoKQogICAgZGVmIGNsb3N1cmUoKToKICAgICAgICBvcHRpbWl6ZXIuemVyb19ncmFkKCkKICAgICAgICB0ID0gbG9nX3QuZXhwKCkuY2xhbXAoMC4wNSwgMTAuMCkKICAgICAgICBsb3NzID0gY3JpdGVyaW9uKHggLyB0LCB5KQogICAgICAgIGxvc3MuYmFja3dhcmQoKQogICAgICAgIHJldHVybiBsb3NzCiAgICBvcHRpbWl6ZXIuc3RlcChjbG9zdXJlKQogICAgcmV0dXJuIGZsb2F0KGxvZ190LmV4cCgpLmRldGFjaCgpLmNsYW1wKDAuMDUsIDEwLjApKQoKCmRlZiBwZXJfY2xhc3MobGFiZWxzOiBucC5uZGFycmF5LCBsb2dpdHM6IG5wLm5kYXJyYXksIG5hbWVzOiBsaXN0W3N0cl0pIC0+IHBkLkRhdGFGcmFtZToKICAgIHByZWQgPSBsb2dpdHMuYXJnbWF4KGF4aXM9MSkKICAgIGlkeCA9IG5wLmFyYW5nZShsZW4obmFtZXMpKQogICAgcCwgciwgZiwgcyA9IHByZWNpc2lvbl9yZWNhbGxfZnNjb3JlX3N1cHBvcnQobGFiZWxzLCBwcmVkLCBsYWJlbHM9aWR4LCB6ZXJvX2RpdmlzaW9uPTApCiAgICByZXR1cm4gcGQuRGF0YUZyYW1lKHsibGFiZWxfaW5kZXgiOiBpZHgsICJsYWJlbCI6IG5hbWVzLCAicHJlY2lzaW9uIjogcCwgInJlY2FsbCI6IHIsICJmMSI6IGYsICJzdXBwb3J0Ijogcy5hc3R5cGUoaW50KX0pCgoKZGVmIGJvb3RzdHJhcChsYWJlbHM6IG5wLm5kYXJyYXksIGxvZ2l0czogbnAubmRhcnJheSwgbl9jbGFzc2VzOiBpbnQsIHJlcGV0aXRpb25zOiBpbnQsIHNlZWQ6IGludCkgLT4gZGljdDoKICAgIHJuZyA9IG5wLnJhbmRvbS5kZWZhdWx0X3JuZyhzZWVkKQogICAgbiA9IGxlbihsYWJlbHMpCiAgICB2YWx1ZXMgPSB7ImFjY3VyYWN5IjogW10sICJtYWNyb19mMSI6IFtdLCAid2VpZ2h0ZWRfZjEiOiBbXSwgIm1hY3JvX21hcCI6IFtdfQogICAgcHJvYnMgPSBzb2Z0bWF4KGxvZ2l0cykKICAgIHByZWQgPSBwcm9icy5hcmdtYXgoYXhpcz0xKQogICAgZm9yIF8gaW4gcmFuZ2UocmVwZXRpdGlvbnMpOgogICAgICAgIGlkeCA9IHJuZy5pbnRlZ2VycygwLCBuLCBuKQogICAgICAgIHkgPSBsYWJlbHNbaWR4XQogICAgICAgIHAgPSBwcmVkW2lkeF0KICAgICAgICBwciA9IHByb2JzW2lkeF0KICAgICAgICB2YWx1ZXNbImFjY3VyYWN5Il0uYXBwZW5kKGZsb2F0KGFjY3VyYWN5X3Njb3JlKHksIHApKSkKICAgICAgICB2YWx1ZXNbIm1hY3JvX2YxIl0uYXBwZW5kKGZsb2F0KGYxX3Njb3JlKHksIHAsIGxhYmVscz1ucC5hcmFuZ2Uobl9jbGFzc2VzKSwgYXZlcmFnZT0ibWFjcm8iLCB6ZXJvX2RpdmlzaW9uPTApKSkKICAgICAgICB2YWx1ZXNbIndlaWdodGVkX2YxIl0uYXBwZW5kKGZsb2F0KGYxX3Njb3JlKHksIHAsIGxhYmVscz1ucC5hcmFuZ2Uobl9jbGFzc2VzKSwgYXZlcmFnZT0id2VpZ2h0ZWQiLCB6ZXJvX2RpdmlzaW9uPTApKSkKICAgICAgICB2YWx1ZXNbIm1hY3JvX21hcCJdLmFwcGVuZChtYWNyb19tYXAoeSwgcHIsIG5fY2xhc3NlcykpCiAgICByZXN1bHQgPSB7fQogICAgZm9yIG5hbWUsIHZhbHMgaW4gdmFsdWVzLml0ZW1zKCk6CiAgICAgICAgYXJyID0gbnAuYXNhcnJheSh2YWxzLCBkdHlwZT1ucC5mbG9hdDY0KQogICAgICAgIHJlc3VsdFtuYW1lXSA9IHsKICAgICAgICAgICAgIm1lYW4iOiBmbG9hdChucC5uYW5tZWFuKGFycikpLAogICAgICAgICAgICAibG93ZXJfOTUiOiBmbG9hdChucC5uYW5wZXJjZW50aWxlKGFyciwgMi41KSksCiAgICAgICAgICAgICJ1cHBlcl85NSI6IGZsb2F0KG5wLm5hbnBlcmNlbnRpbGUoYXJyLCA5Ny41KSksCiAgICAgICAgfQogICAgcmV0dXJuIHJlc3VsdAoKCmRlZiBpbmZlcihtb2RlbCwgbG9hZGVyLCBkZXZpY2UpOgogICAgbW9kZWwuZXZhbCgpCiAgICBsb2dpdHNfYWxsLCBsYWJlbHNfYWxsID0gW10sIFtdCiAgICBzdGFydCA9IHRpbWUucGVyZl9jb3VudGVyKCkKICAgIHdpdGggdG9yY2guaW5mZXJlbmNlX21vZGUoKToKICAgICAgICBmb3IgY2xpcHMsIGxhYmVscywgXyBpbiBsb2FkZXI6CiAgICAgICAgICAgIGNsaXBzID0gY2xpcHMudG8oZGV2aWNlKQogICAgICAgICAgICBsb2dpdHNfYWxsLmFwcGVuZChtb2RlbChjbGlwcykuY3B1KCkubnVtcHkoKSkKICAgICAgICAgICAgbGFiZWxzX2FsbC5hcHBlbmQobGFiZWxzLm51bXB5KCkpCiAgICBlbGFwc2VkID0gdGltZS5wZXJmX2NvdW50ZXIoKSAtIHN0YXJ0CiAgICByZXR1cm4gbnAuY29uY2F0ZW5hdGUobGFiZWxzX2FsbCksIG5wLmNvbmNhdGVuYXRlKGxvZ2l0c19hbGwpLCBlbGFwc2VkCgoKZGVmIHNhdmVfcmVsaWFiaWxpdHkoZGY6IHBkLkRhdGFGcmFtZSwgcGF0aF9jc3Y6IFBhdGgsIHBhdGhfcG5nOiBQYXRoLCB0aXRsZTogc3RyKToKICAgIGRmLnRvX2NzdihwYXRoX2NzdiwgaW5kZXg9RmFsc2UpCiAgICB2YWxpZCA9IGRmW2RmWyJjb3VudCJdID4gMF0KICAgIHBsdC5maWd1cmUoZmlnc2l6ZT0oNS41LCA1LjApKQogICAgcGx0LnBsb3QoWzAsIDFdLCBbMCwgMV0sIGxpbmVzdHlsZT0iLS0iKQogICAgcGx0LnBsb3QodmFsaWRbImNvbmZpZGVuY2UiXSwgdmFsaWRbImFjY3VyYWN5Il0sIG1hcmtlcj0ibyIpCiAgICBwbHQueGxhYmVsKCJDb25maWRlbmNlIikKICAgIHBsdC55bGFiZWwoIkFjY3VyYWN5IikKICAgIHBsdC50aXRsZSh0aXRsZSkKICAgIHBsdC50aWdodF9sYXlvdXQoKQogICAgcGx0LnNhdmVmaWcocGF0aF9wbmcsIGRwaT0xNjApCiAgICBwbHQuY2xvc2UoKQoKCmRlZiBtYWluKCk6CiAgICBwYXJzZXIgPSBhcmdwYXJzZS5Bcmd1bWVudFBhcnNlcihkZXNjcmlwdGlvbj0iRXh0ZW5kZWQgTUVWQSBldmFsdWF0aW9uIHdpdGggY2FsaWJyYXRpb24gYW5kIGJvb3RzdHJhcCBDSXMuIikKICAgIHBhcnNlci5hZGRfYXJndW1lbnQoIi0tbWFuaWZlc3QiLCByZXF1aXJlZD1UcnVlKQogICAgcGFyc2VyLmFkZF9hcmd1bWVudCgiLS1jaGVja3BvaW50IiwgcmVxdWlyZWQ9VHJ1ZSkKICAgIHBhcnNlci5hZGRfYXJndW1lbnQoIi0tb3V0cHV0IiwgcmVxdWlyZWQ9VHJ1ZSkKICAgIHBhcnNlci5hZGRfYXJndW1lbnQoIi0tc3BsaXQiLCBkZWZhdWx0PSJ0ZXN0IikKICAgIHBhcnNlci5hZGRfYXJndW1lbnQoIi0tY2FsaWJyYXRpb24tc3BsaXQiLCBkZWZhdWx0PSJ2YWwiKQogICAgcGFyc2VyLmFkZF9hcmd1bWVudCgiLS1iYXRjaC1zaXplIiwgdHlwZT1pbnQsIGRlZmF1bHQ9MSkKICAgIHBhcnNlci5hZGRfYXJndW1lbnQoIi0td29ya2VycyIsIHR5cGU9aW50LCBkZWZhdWx0PTApCiAgICBwYXJzZXIuYWRkX2FyZ3VtZW50KCItLWRldmljZSIsIGRlZmF1bHQ9ImF1dG8iKQogICAgcGFyc2VyLmFkZF9hcmd1bWVudCgiLS1ib290c3RyYXAiLCB0eXBlPWludCwgZGVmYXVsdD01MDApCiAgICBwYXJzZXIuYWRkX2FyZ3VtZW50KCItLXNlZWQiLCB0eXBlPWludCwgZGVmYXVsdD0yMDI2KQogICAgYXJncyA9IHBhcnNlci5wYXJzZV9hcmdzKCkKCiAgICBvdXRwdXQgPSBQYXRoKGFyZ3Mub3V0cHV0KQogICAgb3V0cHV0Lm1rZGlyKHBhcmVudHM9VHJ1ZSwgZXhpc3Rfb2s9VHJ1ZSkKICAgIGRvbmUgPSBvdXRwdXQgLyAiZXh0ZW5kZWRfY29tcGxldGUuanNvbiIKICAgIGlmIGRvbmUuZXhpc3RzKCkgYW5kIChvdXRwdXQgLyAibWV0cmljcy5qc29uIikuZXhpc3RzKCk6CiAgICAgICAgcHJpbnQoZiJFeHRlbmRlZCBldmFsdWF0aW9uIGFscmVhZHkgY29tcGxldGU6IHtvdXRwdXR9IikKICAgICAgICByZXR1cm4KCiAgICBkZXZpY2UgPSB0b3JjaC5kZXZpY2UoImN1ZGEiIGlmIGFyZ3MuZGV2aWNlID09ICJhdXRvIiBhbmQgdG9yY2guY3VkYS5pc19hdmFpbGFibGUoKSBlbHNlICgiY3B1IiBpZiBhcmdzLmRldmljZSA9PSAiYXV0byIgZWxzZSBhcmdzLmRldmljZSkpCiAgICBjaGVja3BvaW50X3BhdGggPSBQYXRoKGFyZ3MuY2hlY2twb2ludCkKICAgIGNoZWNrcG9pbnQgPSBsb2FkX2NoZWNrcG9pbnQoY2hlY2twb2ludF9wYXRoLCBkZXZpY2UpCiAgICBsYWJlbF9tYXAgPSBjaGVja3BvaW50WyJsYWJlbF9tYXAiXQogICAgbl9jbGFzc2VzID0gbGVuKGxhYmVsX21hcCkKICAgIG5hbWVzID0gY2xhc3NfbmFtZXNfZnJvbV9tYXAobGFiZWxfbWFwLCBuX2NsYXNzZXMpCiAgICBmcmFtZXMgPSBpbnQoY2hlY2twb2ludC5nZXQoImZyYW1lcyIsIDE2KSkKICAgIHNpemUgPSBpbnQoY2hlY2twb2ludC5nZXQoInNpemUiLCAxMTIpKQogICAgYWN0b3JfY3JvcCA9IGJvb2woY2hlY2twb2ludC5nZXQoImFjdG9yX2Nyb3AiLCBUcnVlKSkKICAgIGJhY2tib25lID0gY2hlY2twb2ludC5nZXQoImJhY2tib25lIiwgInIzZF8xOCIpCgogICAgbW9kZWwgPSBidWlsZF9hY3Rpdml0eV9tb2RlbChuX2NsYXNzZXMsIGJhY2tib25lPWJhY2tib25lLCBwcmV0cmFpbmVkPUZhbHNlLCBmcmVlemVfYmFja2JvbmU9RmFsc2UpLnRvKGRldmljZSkKICAgIG1vZGVsLmxvYWRfc3RhdGVfZGljdChjaGVja3BvaW50WyJtb2RlbCJdKQoKICAgIGRlZiBtYWtlX2xvYWRlcihzcGxpdCk6CiAgICAgICAgZHMgPSBNZXZhQWN0aXZpdHlEYXRhc2V0KGFyZ3MubWFuaWZlc3QsIHNwbGl0LCBmcmFtZXMsIHNpemUsIGFjdG9yX2Nyb3AsIEZhbHNlKQogICAgICAgIHJldHVybiBkcywgRGF0YUxvYWRlcihkcywgYmF0Y2hfc2l6ZT1hcmdzLmJhdGNoX3NpemUsIHNodWZmbGU9RmFsc2UsIG51bV93b3JrZXJzPWFyZ3Mud29ya2VycywgY29sbGF0ZV9mbj1jb2xsYXRlKQoKICAgIHZhbF9kcywgdmFsX2xvYWRlciA9IG1ha2VfbG9hZGVyKGFyZ3MuY2FsaWJyYXRpb25fc3BsaXQpCiAgICB0ZXN0X2RzLCB0ZXN0X2xvYWRlciA9IG1ha2VfbG9hZGVyKGFyZ3Muc3BsaXQpCiAgICB2YWxfbGFiZWxzLCB2YWxfbG9naXRzLCB2YWxfc2Vjb25kcyA9IGluZmVyKG1vZGVsLCB2YWxfbG9hZGVyLCBkZXZpY2UpCiAgICB0ZXN0X2xhYmVscywgdGVzdF9sb2dpdHMsIHRlc3Rfc2Vjb25kcyA9IGluZmVyKG1vZGVsLCB0ZXN0X2xvYWRlciwgZGV2aWNlKQoKICAgIHJhdyA9IG1ldHJpY3ModGVzdF9sYWJlbHMsIHRlc3RfbG9naXRzLCBuX2NsYXNzZXMpCiAgICB0ZW1wZXJhdHVyZSA9IGZpdF90ZW1wZXJhdHVyZSh2YWxfbG9naXRzLCB2YWxfbGFiZWxzKQogICAgY2FsaWJyYXRlZF9sb2dpdHMgPSB0ZXN0X2xvZ2l0cyAvIHRlbXBlcmF0dXJlCiAgICBjYWxpYnJhdGVkID0gbWV0cmljcyh0ZXN0X2xhYmVscywgY2FsaWJyYXRlZF9sb2dpdHMsIG5fY2xhc3NlcykKICAgIGJvb3QgPSBib290c3RyYXAodGVzdF9sYWJlbHMsIHRlc3RfbG9naXRzLCBuX2NsYXNzZXMsIGFyZ3MuYm9vdHN0cmFwLCBhcmdzLnNlZWQpCgogICAgcmF3X3Blcl9jbGFzcyA9IHBlcl9jbGFzcyh0ZXN0X2xhYmVscywgdGVzdF9sb2dpdHMsIG5hbWVzKQogICAgcmF3X3Blcl9jbGFzcy50b19jc3Yob3V0cHV0IC8gInRlc3RfcGVyX2NsYXNzLmNzdiIsIGluZGV4PUZhbHNlKQogICAgbWF0cml4ID0gY29uZnVzaW9uX21hdHJpeCh0ZXN0X2xhYmVscywgdGVzdF9sb2dpdHMuYXJnbWF4KGF4aXM9MSksIGxhYmVscz1ucC5hcmFuZ2Uobl9jbGFzc2VzKSkKICAgIHBkLkRhdGFGcmFtZShtYXRyaXgsIGluZGV4PW5hbWVzLCBjb2x1bW5zPW5hbWVzKS50b19jc3Yob3V0cHV0IC8gInRlc3RfY29uZnVzaW9uX21hdHJpeC5jc3YiKQogICAgbnAuc2F2ZXpfY29tcHJlc3NlZChvdXRwdXQgLyAicHJlZGljdGlvbnMubnB6IiwgbGFiZWxzPXRlc3RfbGFiZWxzLCBsb2dpdHM9dGVzdF9sb2dpdHMsIGNhbGlicmF0ZWRfbG9naXRzPWNhbGlicmF0ZWRfbG9naXRzKQoKICAgIHJhd19lY2UsIHJhd19iaW5zID0gY2FsaWJyYXRpb25fc3RhdHModGVzdF9sYWJlbHMsIHNvZnRtYXgodGVzdF9sb2dpdHMpKQogICAgY2FsX2VjZSwgY2FsX2JpbnMgPSBjYWxpYnJhdGlvbl9zdGF0cyh0ZXN0X2xhYmVscywgc29mdG1heChjYWxpYnJhdGVkX2xvZ2l0cykpCiAgICBzYXZlX3JlbGlhYmlsaXR5KHJhd19iaW5zLCBvdXRwdXQgLyAicmVsaWFiaWxpdHlfcmF3LmNzdiIsIG91dHB1dCAvICJyZWxpYWJpbGl0eV9yYXcucG5nIiwgIlJlbGlhYmlsaXR5IGJlZm9yZSBjYWxpYnJhdGlvbiIpCiAgICBzYXZlX3JlbGlhYmlsaXR5KGNhbF9iaW5zLCBvdXRwdXQgLyAicmVsaWFiaWxpdHlfY2FsaWJyYXRlZC5jc3YiLCBvdXRwdXQgLyAicmVsaWFiaWxpdHlfY2FsaWJyYXRlZC5wbmciLCAiUmVsaWFiaWxpdHkgYWZ0ZXIgdGVtcGVyYXR1cmUgc2NhbGluZyIpCgogICAgcGFyYW1ldGVycyA9IGludChzdW0ocC5udW1lbCgpIGZvciBwIGluIG1vZGVsLnBhcmFtZXRlcnMoKSkpCiAgICBwYXlsb2FkID0gZGljdChyYXcpCiAgICBwYXlsb2FkLnVwZGF0ZSgKICAgICAgICB7CiAgICAgICAgICAgICJyYXciOiByYXcsCiAgICAgICAgICAgICJjYWxpYnJhdGVkIjogY2FsaWJyYXRlZCwKICAgICAgICAgICAgInRlbXBlcmF0dXJlIjogdGVtcGVyYXR1cmUsCiAgICAgICAgICAgICJib290c3RyYXBfOTVfY2kiOiBib290LAogICAgICAgICAgICAic2FtcGxlcyI6IGxlbih0ZXN0X2RzKSwKICAgICAgICAgICAgImNhbGlicmF0aW9uX3NhbXBsZXMiOiBsZW4odmFsX2RzKSwKICAgICAgICAgICAgImluZmVyZW5jZV9zZWNvbmRzIjogdGVzdF9zZWNvbmRzLAogICAgICAgICAgICAic2Vjb25kc19wZXJfY2xpcCI6IHRlc3Rfc2Vjb25kcyAvIG1heCgxLCBsZW4odGVzdF9kcykpLAogICAgICAgICAgICAiY2FsaWJyYXRpb25faW5mZXJlbmNlX3NlY29uZHMiOiB2YWxfc2Vjb25kcywKICAgICAgICAgICAgInBhcmFtZXRlcl9jb3VudCI6IHBhcmFtZXRlcnMsCiAgICAgICAgICAgICJjaGVja3BvaW50X3NpemVfbWIiOiBjaGVja3BvaW50X3BhdGguc3RhdCgpLnN0X3NpemUgLyAoMTAyNCAqKiAyKSwKICAgICAgICAgICAgImRldmljZSI6IHN0cihkZXZpY2UpLAogICAgICAgICAgICAicmF3X2VjZV9jaGVjayI6IHJhd19lY2UsCiAgICAgICAgICAgICJjYWxpYnJhdGVkX2VjZV9jaGVjayI6IGNhbF9lY2UsCiAgICAgICAgfQogICAgKQogICAgYXRvbWljX2pzb24ocGF5bG9hZCwgb3V0cHV0IC8gIm1ldHJpY3MuanNvbiIpCiAgICByZXBvcnQgPSBbCiAgICAgICAgIiMgRXh0ZW5kZWQgTUVWQSBBY3Rpdml0eSBFdmFsdWF0aW9uIiwKICAgICAgICAiIiwKICAgICAgICBmIi0gU2FtcGxlczogKip7bGVuKHRlc3RfZHMpfSoqIiwKICAgICAgICBmIi0gQWNjdXJhY3k6ICoqe3Jhd1snYWNjdXJhY3knXTouNGZ9KioiLAogICAgICAgIGYiLSBNYWNyby1GMTogKip7cmF3WydtYWNyb19mMSddOi40Zn0qKiIsCiAgICAgICAgZiItIFdlaWdodGVkLUYxOiAqKntyYXdbJ3dlaWdodGVkX2YxJ106LjRmfSoqIiwKICAgICAgICBmIi0gTWFjcm8tbUFQOiAqKntyYXdbJ21hY3JvX21hcCddOi40Zn0qKiIsCiAgICAgICAgZiItIEVDRSBiZWZvcmUgY2FsaWJyYXRpb246ICoqe3Jhd1snZWNlJ106LjRmfSoqIiwKICAgICAgICBmIi0gRUNFIGFmdGVyIGNhbGlicmF0aW9uOiAqKntjYWxpYnJhdGVkWydlY2UnXTouNGZ9KioiLAogICAgICAgIGYiLSBUZW1wZXJhdHVyZTogKip7dGVtcGVyYXR1cmU6LjRmfSoqIiwKICAgICAgICBmIi0gU2Vjb25kcyBwZXIgY2xpcDogKip7cGF5bG9hZFsnc2Vjb25kc19wZXJfY2xpcCddOi40Zn0qKiIsCiAgICAgICAgIiIsCiAgICAgICAgIkNhbGlicmF0aW9uIHVzZXMgb25seSB0aGUgdmFsaWRhdGlvbiBzcGxpdC4gQWNjdXJhY3kgYW5kIEYxIGFyZSB1bmNoYW5nZWQgYnkgdGVtcGVyYXR1cmUgc2NhbGluZy4iLAogICAgXQogICAgKG91dHB1dCAvICJyZXBvcnQubWQiKS53cml0ZV90ZXh0KCJcbiIuam9pbihyZXBvcnQpLCBlbmNvZGluZz0idXRmLTgiKQogICAgYXRvbWljX2pzb24oeyJzdGF0dXMiOiAiY29tcGxldGUiLCAiY29tcGxldGVkX2F0IjogcGQuVGltZXN0YW1wLnV0Y25vdygpLmlzb2Zvcm1hdCgpfSwgZG9uZSkKICAgIHByaW50KGpzb24uZHVtcHMocGF5bG9hZCwgaW5kZW50PTIpKQoKCmlmIF9fbmFtZV9fID09ICJfX21haW5fXyI6CiAgICBtYWluKCkK'
Deploy-Helper -Path (Join-Path $ProjectRoot "scripts\train_meva_activity_resumable.py") -Base64 $TrainerBase64
Deploy-Helper -Path (Join-Path $ProjectRoot "scripts\evaluate_meva_activity_extended.py") -Base64 $EvaluatorBase64

$Experiments = @(
    @{ Name="weighted_actor_frozen_seed42"; Method="weighted_actor_frozen"; Seed=42; Folder=".\outputs\meva_activity_balanced_head"; Balance="loss"; Epochs=8; Patience=3; Train=$false },
    @{ Name="weighted_actor_full_seed42"; Method="weighted_actor_full"; Seed=42; Folder=".\outputs\meva_activity_balanced_full"; Balance="loss"; Epochs=8; Patience=3; Train=$false },
    @{ Name="weighted_fullframe_frozen_seed42"; Method="weighted_fullframe_frozen"; Seed=42; Folder=".\outputs\meva_activity_balanced_fullframe_head"; Balance="loss"; Epochs=8; Patience=3; Train=$false },
    @{ Name="weighted_fullframe_full_seed42"; Method="weighted_fullframe_full"; Seed=42; Folder=".\outputs\meva_activity_balanced_fullframe_full"; Balance="loss"; Epochs=8; Patience=3; Train=$false },

    @{ Name="sampler_actor_full_seed1"; Method="sampler_actor_full"; Seed=1; Folder=".\outputs\meva_activity_sampler_seed_1"; Balance="sampler"; Epochs=8; Patience=3; Train=$true },
    @{ Name="sampler_actor_full_seed21"; Method="sampler_actor_full"; Seed=21; Folder=".\outputs\meva_activity_sampler_seed_21"; Balance="sampler"; Epochs=8; Patience=3; Train=$true },
    @{ Name="sampler_actor_full_seed42"; Method="sampler_actor_full"; Seed=42; Folder=".\outputs\meva_activity_sampler_full"; Balance="sampler"; Epochs=8; Patience=3; Train=$true },

    @{ Name="weighted_actor_full_seed1"; Method="weighted_actor_full"; Seed=1; Folder=".\outputs\meva_activity_loss_seed_1"; Balance="loss"; Epochs=8; Patience=3; Train=$true },
    @{ Name="weighted_actor_full_seed21"; Method="weighted_actor_full"; Seed=21; Folder=".\outputs\meva_activity_loss_seed_21"; Balance="loss"; Epochs=8; Patience=3; Train=$true },

    @{ Name="unweighted_actor_full_seed1"; Method="unweighted_actor_full"; Seed=1; Folder=".\outputs\meva_activity_none_seed_1"; Balance="none"; Epochs=8; Patience=3; Train=$true },
    @{ Name="unweighted_actor_full_seed21"; Method="unweighted_actor_full"; Seed=21; Folder=".\outputs\meva_activity_none_seed_21"; Balance="none"; Epochs=8; Patience=3; Train=$true },
    @{ Name="unweighted_actor_full_seed42"; Method="unweighted_actor_full"; Seed=42; Folder=".\outputs\meva_activity_none_seed_42"; Balance="none"; Epochs=8; Patience=3; Train=$true },

    @{ Name="combined_actor_full_seed1"; Method="loss_plus_sampler_actor_full"; Seed=1; Folder=".\outputs\meva_activity_both_seed_1"; Balance="both"; Epochs=8; Patience=3; Train=$true },
    @{ Name="combined_actor_full_seed21"; Method="loss_plus_sampler_actor_full"; Seed=21; Folder=".\outputs\meva_activity_both_seed_21"; Balance="both"; Epochs=8; Patience=3; Train=$true },
    @{ Name="combined_actor_full_seed42"; Method="loss_plus_sampler_actor_full"; Seed=42; Folder=".\outputs\meva_activity_both_seed_42"; Balance="both"; Epochs=8; Patience=3; Train=$true }
)

try {
    Install-AutoStart
    Enable-KeepAwake
    Write-State -Status "starting" -Message "Autopilot initialized."
    Write-Section "GaitAI MEVA RESUMABLE AUTOPILOT"
    Write-Host "Project: $ProjectRoot"
    Write-Host "Log: $LogPath"
    Write-Host "State: $StatePath"
    Write-Host "A shutdown can lose at most the current unfinished epoch. On next login this script starts again and resumes from last.pt."

    Invoke-NativeLogged -Executable $Python -Arguments @("-c", "import torch; print('Torch OK:', torch.__version__)") -Title "Environment check"

    if (-not $SummaryOnly) {
        foreach ($exp in $Experiments) {
            Write-State -Status "running" -Current $exp.Name -Message "Checking training and evaluation."
            if ($exp.Train) {
                Ensure-Training $exp
            } elseif (-not (Test-Path (Join-Path $exp.Folder "best.pt"))) {
                Write-Warning "Optional completed ablation is absent; skipping: $($exp.Name)"
                continue
            }
            Ensure-BasicEvaluation $exp
            Ensure-ExtendedEvaluation $exp
            Remove-CompletedLastCheckpoints @($exp)
            Write-State -Status "completed_experiment" -Current $exp.Name -Message "Experiment complete."
        }
    }

    New-FinalSummary $Experiments
    Write-State -Status "complete" -Message "All currently runnable MEVA activity experiments are complete."
    Write-Section "ALL CURRENTLY RUNNABLE MEVA EXPERIMENTS COMPLETE"
    Write-Host "Open: .\outputs\paper_autopilot\final_report.md"
}
catch {
    Write-State -Status "stopped_with_error" -Message $_.Exception.Message
    Write-Error $_
    Write-Host "Progress already saved. Fix the reported issue and rerun the same script; it will skip completed work and resume resumable runs."
    exit 1
}
finally {
    Disable-KeepAwake
    if ($mutex) {
        if ($hasMutex) {
            try { $mutex.ReleaseMutex() } catch {}
        }
        $mutex.Dispose()
    }
}
