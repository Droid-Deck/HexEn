param(
  [Parameter(Mandatory=$true)][string]$Core,
  [Parameter(Mandatory=$true)][string]$Model,
  [Parameter(Mandatory=$true)][int]$Adapter,
  [Parameter(Mandatory=$true)][UInt64]$ApplicationId,
  [ValidateSet('camera','chelsea')][string]$Scene='camera',
  [string]$Output='capture-camera'
)
$ErrorActionPreference='Stop'
& "$PSScriptRoot/capture_nr.exe" --adapter $Adapter --app-id $ApplicationId --core $Core --model $Model --category unmodified-nvidia-interface --request "$PSScriptRoot/requests/$Scene/request.json" --out $Output --repeats 3 --fresh-features 2 --timeout-ms 30000 --job-timeout-ms 300000
if ($LASTEXITCODE -ne 0) { throw "Capture stopped with exit code $LASTEXITCODE; retain the output folder and logs." }
