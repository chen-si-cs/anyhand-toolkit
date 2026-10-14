param(
    [ValidateSet('discover', 'run', 'status', 'retry-quarantine', 'prepare-readme', 'publish-readme')]
    [string]$Action = 'run',
    [string]$Config = (Join-Path $PSScriptRoot '..\..\transfer.test.local.json'),
    [ValidateRange(0, 2147483647)]
    [int]$MaxBundles = 0,
    [switch]$NoProgress,
    [string]$PythonExe
)

$ErrorActionPreference = 'Stop'
$launcherArgs = @{ Action = $Action; Config = $Config; TestSet = $true }
if ($MaxBundles -gt 0) { $launcherArgs.MaxBundles = $MaxBundles }
if ($NoProgress) { $launcherArgs.NoProgress = $true }
if ($PythonExe) { $launcherArgs.PythonExe = $PythonExe }
& (Join-Path $PSScriptRoot 'migrate.ps1') @launcherArgs
exit $LASTEXITCODE
