# Launch the live interactive 4-part MorphCore UI/UX Engineering Showcase
$ErrorActionPreference = "Stop"
$venvPy = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$script = Join-Path $PSScriptRoot "examples\ui_ux_showcase.py"
& $venvPy $script @args
