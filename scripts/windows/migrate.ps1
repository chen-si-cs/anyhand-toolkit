param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('discover', 'fill', 'run', 'status', 'prepare-card', 'publish-card', 'retry-quarantine')]
    [string]$Action,
    [Parameter(Mandatory = $true)]
    [string]$Config,
    [ValidateRange(0, 2147483647)]
    [int]$MaxBundles = 0,
    [switch]$NoProgress
)

$ErrorActionPreference = 'Stop'
if (($MaxBundles -gt 0 -or $NoProgress) -and $Action -notin @('fill', 'run')) {
    throw 'MaxBundles and NoProgress apply only to fill or run.'
}
$toolkitRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$configPath = (Resolve-Path -LiteralPath $Config).Path
$venvPath = Join-Path $toolkitRoot '.venv-transfer'
$pythonPath = Join-Path $venvPath 'Scripts\python.exe'
$hfPath = Join-Path $venvPath 'Scripts\hf.exe'
$promptedDataverseToken = $false

if (-not (Test-Path -LiteralPath $pythonPath)) {
    & py -3.12 -m venv $venvPath
    if ($LASTEXITCODE -ne 0) { throw 'Install Python 3.12 with the Windows Python launcher first.' }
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
    if ($Action -in @('run', 'publish-card')) {
        & $pythonPath -c 'from huggingface_hub import get_token; import sys; sys.exit(0 if get_token() else 1)'
        if ($LASTEXITCODE -ne 0) {
            Write-Host 'Authenticate with an HF token that can write to your target dataset.'
            & $hfPath auth login
            if ($LASTEXITCODE -ne 0) { throw 'HF authentication failed.' }
        }
    }
    $transferArguments = @('-m', 'anyhand_toolkit.transfer', $Action, '--config', $configPath)
    if ($MaxBundles -gt 0) { $transferArguments += @('--max-bundles', $MaxBundles.ToString()) }
    if ($NoProgress) { $transferArguments += '--no-progress' }
    & $pythonPath @transferArguments
    $transferExitCode = $LASTEXITCODE
}
finally {
    if ($promptedDataverseToken) {
        Remove-Item Env:\DATAVERSE_TOKEN -ErrorAction SilentlyContinue
    }
}
exit $transferExitCode
