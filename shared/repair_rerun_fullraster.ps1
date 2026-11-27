$ErrorActionPreference = "Continue"
$PY = "D:\anaconda3\envs\py313\python.exe"
$Root = "D:\Grok_working_space\apmcm-26"
$Log = "$Root\shared\repair_rerun_fullraster_20261127.log"
$Status = "$Root\shared\repair_rerun_fullraster_20261127.status.txt"
Set-Location $Root

"==== RUN START $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ====" | Tee-Object -FilePath $Log -Append

$steps = @(
  @{ name = "p3_final"; script = "$Root\shared\p3\p3_final.py" },
  @{ name = "p3_threshold_sensitivity"; script = "$Root\shared\p3\p3_threshold_sensitivity.py" },
  @{ name = "p4_grid"; script = "$Root\shared\p4\p4_grid.py" },
  @{ name = "exposure_osm"; script = "$Root\shared\p4\exposure_osm.py" },
  @{ name = "p4_terrain"; script = "$Root\shared\p4\p4_terrain.py" },
  @{ name = "p4_terrain_figure"; script = "$Root\shared\p4\p4_terrain_figure.py" },
  @{ name = "p4_figure"; script = "$Root\shared\p4\p4_figure.py" },
  @{ name = "p5_model"; script = "$Root\shared\p5\p5_model.py" },
  @{ name = "p5_figure"; script = "$Root\shared\p5\p5_figure.py" }
)

foreach ($s in $steps) {
  $msg = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') START $($s.name)"
  $msg | Tee-Object -FilePath $Log -Append
  Set-Content -Encoding UTF8 $Status $msg
  & $PY $s.script *>&1 | Tee-Object -FilePath $Log -Append
  $code = $LASTEXITCODE
  $end = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') END $($s.name) EXIT=$code"
  $end | Tee-Object -FilePath $Log -Append
  if ($code -ne 0) {
    $fail = "FAILED $($s.name) EXIT=$code"
    $fail | Tee-Object -FilePath $Log -Append
    Set-Content -Encoding UTF8 $Status $fail
    exit $code
  }
}

$done = "ALL_DONE $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
$done | Tee-Object -FilePath $Log -Append
Set-Content -Encoding UTF8 $Status $done
