# Thin Windows convenience launcher (delegates directly to cross-platform suiai.py)
$py = Get-Command python -ErrorAction SilentlyContinue
if (-not $py) { throw "python not found in PATH." }
& $py.Source (Join-Path $PSScriptRoot "suiai.py") @args
exit $LASTEXITCODE
