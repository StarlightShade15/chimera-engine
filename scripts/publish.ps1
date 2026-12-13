# Creates the GitHub repository from this working tree and pushes both commits.
# Requires: GitHub CLI installed, and `gh auth login` already completed once.
#
#   powershell -ExecutionPolicy Bypass -File scripts\publish.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\publish.ps1 -Name chimera-engine -Private

param(
    [string]$Name = "chimera-engine",
    [string]$Description = "Native C++20 engine for the Chimera language-model architecture",
    [switch]$Private
)

$ErrorActionPreference = "Stop"

function Find-Gh {
    $command = Get-Command gh -ErrorAction SilentlyContinue
    if ($command) { return $command.Source }
    $candidates = @(
        "$env:ProgramFiles\GitHub CLI\gh.exe",
        "${env:ProgramFiles(x86)}\GitHub CLI\gh.exe",
        "$env:LOCALAPPDATA\Programs\GitHub CLI\gh.exe"
    )
    foreach ($candidate in $candidates) {
        if (Test-Path $candidate) { return $candidate }
    }
    throw "GitHub CLI not found. Install it with: winget install --id GitHub.cli -e"
}

$gh = Find-Gh
Write-Host "gh: $gh"

& $gh auth status *> $null
if ($LASTEXITCODE -ne 0) {
    Write-Host ""
    Write-Host "Not authenticated. Run this once, then re-run the script:" -ForegroundColor Yellow
    Write-Host "  & '$gh' auth login"
    exit 1
}

if (-not (Test-Path ".git")) { throw "Run this from the repository root (.git missing)." }

$existing = & git remote 2>$null
if ($existing -contains "origin") {
    Write-Host "origin already configured:" -ForegroundColor Yellow
    & git remote get-url origin
    Write-Host "Pushing current branch instead of creating a new repository."
    & git push -u origin HEAD
    exit $LASTEXITCODE
}

$visibility = if ($Private) { "--private" } else { "--public" }
Write-Host "Creating $Name ($visibility) and pushing..."

& $gh repo create $Name $visibility --description $Description --source . --remote origin --push
if ($LASTEXITCODE -ne 0) { throw "gh repo create failed with exit code $LASTEXITCODE" }

Write-Host ""
Write-Host "Done:" -ForegroundColor Green
& git remote get-url origin
