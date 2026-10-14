param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('discover', 'fill', 'run', 'status', 'prepare-card', 'publish-card', 'retry-quarantine', 'repair-layout', 'reset-smoke', 'prepare-readme', 'publish-readme')]
    [string]$Action,
    [Parameter(Mandatory = $true)]
    [string]$Config,
    [ValidateRange(0, 2147483647)]
    [int]$MaxBundles = 0,
    [switch]$NoProgress,
    [string]$PythonExe,
    [switch]$DryRun,
    [switch]$DeleteHFFiles,
    [switch]$TestSet
)

$ErrorActionPreference = 'Stop'
if ($TestSet -and $Action -notin @('discover', 'run', 'status', 'retry-quarantine', 'prepare-readme', 'publish-readme')) {
    throw 'Use discover, run, status, retry-quarantine, prepare-readme, or publish-readme for the test set.'
}
if (-not $TestSet -and $Action -in @('prepare-readme', 'publish-readme')) { throw 'These README actions require -TestSet.' }
if ($DryRun -and $Action -notin @('repair-layout', 'reset-smoke')) { throw 'DryRun applies only to repair-layout or reset-smoke.' }
if ($DeleteHFFiles -and $Action -ne 'reset-smoke') { throw 'DeleteHFFiles applies only to reset-smoke.' }
if ($MaxBundles -gt 0 -and $Action -notin @('fill', 'run', 'reset-smoke')) {
    throw 'MaxBundles applies only to fill, run, or reset-smoke.'
}
if ($NoProgress -and $Action -notin @('fill', 'run')) { throw 'NoProgress applies only to fill or run.' }
$toolkitRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$configPath = (Resolve-Path -LiteralPath $Config).Path
$venvPath = Join-Path $toolkitRoot '.venv-transfer'
$pythonPath = Join-Path $venvPath 'Scripts\python.exe'
$hfPath = Join-Path $venvPath 'Scripts\hf.exe'
$promptedDataverseToken = $false

if ($env:CONDA_PREFIX -and -not $PythonExe) {
    $condaPython = Join-Path $env:CONDA_PREFIX 'python.exe'
    if (Test-Path -LiteralPath $condaPython) {
        $pythonPath = $condaPython
        $hfPath = Join-Path $env:CONDA_PREFIX 'Scripts\hf.exe'
        & $pythonPath -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)'
        if ($LASTEXITCODE -ne 0) { throw 'The active Conda environment needs Python 3.10 or newer.' }
        Write-Host "Using active Conda environment: $env:CONDA_PREFIX"
    }
}

if (-not (Test-Path -LiteralPath $pythonPath)) {
    $bootstrapPython = $null
    $bootstrapArguments = @()
    if ($PythonExe) {
        $bootstrapPython = (Get-Command $PythonExe -CommandType Application -ErrorAction Stop | Select-Object -First 1).Source
    }
    else {
        # Prefer Python from the active environment, including Conda. The
        # optional Windows launcher is only a fallback; Store aliases are not
        # usable interpreters and can open an unrelated UI when invoked.
        foreach ($candidateName in @('python.exe', 'python3.exe', 'py.exe')) {
            $candidate = Get-Command $candidateName -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
            if (-not $candidate -or $candidate.Source -like '*\Microsoft\WindowsApps\*') { continue }
            $candidateArguments = @()
            if ($candidateName -eq 'py.exe') { $candidateArguments = @('-3') }
            & $candidate.Source @candidateArguments -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)'
            if ($LASTEXITCODE -eq 0) {
                $bootstrapPython = $candidate.Source
                $bootstrapArguments = $candidateArguments
                break
            }
        }
    }
    if (-not $bootstrapPython) {
        throw 'Python 3.10+ is required. Activate a Python/Conda environment or pass -PythonExe C:\path\to\python.exe. Python 3.12 is recommended.'
    }
    & $bootstrapPython @bootstrapArguments -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)'
    if ($LASTEXITCODE -ne 0) { throw 'The selected Python must be version 3.10 or newer.' }
    Write-Host "Creating transfer environment using $bootstrapPython"
    & $bootstrapPython @bootstrapArguments -m venv $venvPath
    if ($LASTEXITCODE -ne 0) { throw 'Could not create the transfer environment. Ensure the selected Python has the venv module.' }
}
& $pythonPath -c "import importlib.util, sys; sys.exit(0 if all(importlib.util.find_spec(n) for n in ('anyhand_toolkit', 'requests', 'huggingface_hub', 'tqdm')) else 1)"
if ($LASTEXITCODE -ne 0) {
    & $pythonPath -m pip install -e ($toolkitRoot + '[transfer]')
    if ($LASTEXITCODE -ne 0) { throw 'Toolkit installation failed.' }
}

try {
    $settings = Get-Content -LiteralPath $configPath -Raw | ConvertFrom-Json
    if ($Action -in @('discover', 'fill', 'run') -and $settings.version -eq ':draft' -and -not $env:DATAVERSE_TOKEN) {
        $dvSecureToken = Read-Host 'Dataverse API token (hidden; not the preview-link token)' -AsSecureString
        $dvTokenPointer = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($dvSecureToken)
        try {
            $env:DATAVERSE_TOKEN = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($dvTokenPointer)
            $promptedDataverseToken = $true
        }
        finally {
            [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($dvTokenPointer)
        }
    }
    if (($Action -in @('run', 'publish-card', 'repair-layout', 'prepare-readme', 'publish-readme') -or ($Action -eq 'reset-smoke' -and $DeleteHFFiles)) -and -not $DryRun) {
        & $pythonPath -c 'from huggingface_hub import get_token; import sys; sys.exit(0 if get_token() else 1)'
        if ($LASTEXITCODE -ne 0) {
            Write-Host 'Authenticate with an HF token that can write to your target dataset.'
            & $hfPath auth login
            if ($LASTEXITCODE -ne 0) { throw 'HF authentication failed.' }
        }
    }
    $transferModule = 'anyhand_toolkit.transfer'
    if ($TestSet) { $transferModule = 'anyhand_toolkit.test_transfer' }
    $transferArguments = @('-m', $transferModule, $Action, '--config', $configPath)
    if ($MaxBundles -gt 0) { $transferArguments += @('--max-bundles', $MaxBundles.ToString()) }
    if ($NoProgress) { $transferArguments += '--no-progress' }
    if ($DryRun) { $transferArguments += '--dry-run' }
    if ($DeleteHFFiles) { $transferArguments += '--delete-hf-files' }
    & $pythonPath @transferArguments
    $transferExitCode = $LASTEXITCODE
}
finally {
    if ($promptedDataverseToken) {
        Remove-Item Env:\DATAVERSE_TOKEN -ErrorAction SilentlyContinue
    }
}
exit $transferExitCode
