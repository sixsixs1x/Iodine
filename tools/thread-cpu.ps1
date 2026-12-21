param(
  [Parameter(Mandatory = $true)][string]$Out,
  [int]$IntervalSec = 20
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$buildDir = Join-Path $root 'build'
if (-not (Test-Path $buildDir)) { New-Item -ItemType Directory -Force $buildDir | Out-Null }
$buildItem = Get-Item $buildDir
if ($buildItem.Attributes -band [System.IO.FileAttributes]::ReparsePoint) {
  throw "refusing to write into symlink/junction build/: $buildDir"
}
$outFull = [System.IO.Path]::GetFullPath((Join-Path $root $Out))
if (-not $outFull.StartsWith($buildDir + [System.IO.Path]::DirectorySeparatorChar, [System.StringComparison]::OrdinalIgnoreCase)) {
  throw "refusing to write outside build/: $outFull"
}
$curDir = [System.IO.Path]::GetDirectoryName($outFull)
while ($curDir -and $curDir.Length -gt $buildDir.Length) {
  if (Test-Path $curDir) {
    $it = Get-Item $curDir
    if ($it.Attributes -band [System.IO.FileAttributes]::ReparsePoint) {
      throw "refusing to write across symlink/junction inside build/: $curDir"
    }
  }
  $curDir = [System.IO.Path]::GetDirectoryName($curDir)
}

function Get-HarnessProcs {
  Get-CimInstance Win32_Process -Filter "Name = 'msedge.exe'" |
    Where-Object { $_.CommandLine -and $_.CommandLine.IndexOf($buildDir, [System.StringComparison]::OrdinalIgnoreCase) -ge 0 }
}
function Get-ProcType($cmd) {
  if ($cmd -match '--type=([a-z-]+)') { return $Matches[1] }
  return 'browser'
}
function Get-Snapshot($procs) {
  $snap = @{}
  foreach ($p in $procs) {
    try { $gp = Get-Process -Id $p.ProcessId -ErrorAction Stop } catch { continue }
    $threads = @{}
    foreach ($t in $gp.Threads) {
      try { $threads[$t.Id] = @{ ms = $t.TotalProcessorTime.TotalMilliseconds; state = "$($t.ThreadState)"; wait = "$($t.WaitReason)" } } catch {}
    }
    $snap[$p.ProcessId] = @{ type = (Get-ProcType $p.CommandLine); totalMs = $gp.TotalProcessorTime.TotalMilliseconds; threads = $threads }
  }
  return $snap
}

$procs = @(Get-HarnessProcs)
if ($procs.Count -eq 0) { throw 'no harness msedge processes found (is a headless boot running?)' }
$sw = [System.Diagnostics.Stopwatch]::StartNew()
$a = Get-Snapshot $procs
$t0 = $sw.Elapsed.TotalMilliseconds
Start-Sleep -Seconds $IntervalSec
$b = Get-Snapshot $procs
$wallMs = $sw.Elapsed.TotalMilliseconds - $t0

$rows = @()
$procRows = @()
foreach ($procId in $b.Keys) {
  if (-not $a.ContainsKey($procId)) { continue }
  $pa = $a[$procId]; $pb = $b[$procId]
  $procRows += [pscustomobject]@{ pid = $procId; type = $pb.type; cpuPct = [math]::Round(100 * ($pb.totalMs - $pa.totalMs) / $wallMs, 1); threads = $pb.threads.Count }
  foreach ($tid in $pb.threads.Keys) {
    if (-not $pa.threads.ContainsKey($tid)) { continue }
    $d = $pb.threads[$tid].ms - $pa.threads[$tid].ms
    $rows += [pscustomobject]@{ pid = $procId; type = $pb.type; tid = $tid; cpuPct = [math]::Round(100 * $d / $wallMs, 1); state = $pb.threads[$tid].state; wait = $pb.threads[$tid].wait }
  }
}
$cpu = Get-CimInstance Win32_Processor
$result = [pscustomobject]@{
  sampledAt = (Get-Date).ToString('o')
  wallMs = [math]::Round($wallMs)
  logicalProcessors = ($cpu | Measure-Object -Property NumberOfLogicalProcessors -Sum).Sum
  physicalCores = ($cpu | Measure-Object -Property NumberOfCores -Sum).Sum
  machineLoadPct = [math]::Round((Get-CimInstance Win32_Processor | Measure-Object -Property LoadPercentage -Average).Average, 1)
  processes = @($procRows | Sort-Object cpuPct -Descending)
  threads = @($rows | Where-Object { $_.cpuPct -gt 0 } | Sort-Object cpuPct -Descending)
}
New-Item -ItemType Directory -Force -Path (Split-Path $outFull) | Out-Null
$result | ConvertTo-Json -Depth 5 | Out-File -FilePath $outFull -Encoding utf8
$sumPct = ($procRows | Measure-Object -Property cpuPct -Sum).Sum
"harness CPU {0}% of one core over {1:N1} s ({2} logical processors = {3}%), machine load {4}%" -f $sumPct, ($wallMs / 1000), $result.logicalProcessors, (100 * $result.logicalProcessors), $result.machineLoadPct
$procRows | Sort-Object cpuPct -Descending | Format-Table -AutoSize | Out-String
$rows | Sort-Object cpuPct -Descending | Select-Object -First 25 | Format-Table -AutoSize | Out-String
