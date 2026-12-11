param([string]$Repo, [string]$Name, [string]$Specs, [int]$Seconds = 600)
$s = $PSScriptRoot; $py = Join-Path $Repo ".venv\Scripts\python.exe"
$stop = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds() + $Seconds
$procs = @(); $i = 0
foreach ($sp in $Specs.Split(";")) {
  $d, $n, $t = $sp.Split(":")
  $a = "`"$s\bench2.py`" --repo `"$Repo`" --n-envs $n --device $d --torch-threads $t --stop-at $stop --out `"$s\win_${Name}_$i.jsonl`" --ckpt `"$s\ckpt\w$Name$i`""
  $procs += Start-Process -FilePath $py -ArgumentList $a -NoNewWindow -PassThru -RedirectStandardOutput "$s\winout_${Name}_$i.txt" -RedirectStandardError "$s\winerr_${Name}_$i.txt"
  $i++
}
$gpu = @(); $cpu = @()
while ($procs | Where-Object { -not $_.HasExited }) {
  $cpu += (Get-Counter '\Processor(_Total)\% Processor Time' -SampleInterval 5).CounterSamples[0].CookedValue
  $gpu += [int](nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits)
}
$j = & $py "$s\analyze_window.py" $Name | ConvertFrom-Json
$j | Add-Member gpu_util ([int](($gpu | Measure-Object -Average).Average)); $j | Add-Member cpu_util ([int](($cpu | Measure-Object -Average).Average))
($j | ConvertTo-Json -Compress) | Tee-Object -Append -FilePath "$s\win_summary.jsonl"
