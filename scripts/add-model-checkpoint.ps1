param(
    [Parameter(Mandatory = $true)]
    [string]$CheckpointPath
)

$ErrorActionPreference = "Stop"

$branch = "diagnostics/integrate-ui-and-ai"
$targetDirectory = Join-Path $PSScriptRoot "..\ai_v2\checkpoints"
$targetFile = Join-Path $targetDirectory "shlepa_sft_v1_best.pt"

if (-not (Test-Path -LiteralPath $CheckpointPath -PathType Leaf)) {
    throw "Checkpoint file not found: $CheckpointPath"
}

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $repoRoot

$currentBranch = (git branch --show-current).Trim()
if ($currentBranch -ne $branch) {
    throw "Switch to branch '$branch' first. Current branch: '$currentBranch'"
}

git lfs version | Out-Null
if ($LASTEXITCODE -ne 0) {
    throw "Git LFS is not installed. Install Git LFS, then run: git lfs install"
}

git lfs install
New-Item -ItemType Directory -Force -Path $targetDirectory | Out-Null
Copy-Item -LiteralPath $CheckpointPath -Destination $targetFile -Force

git check-attr filter -- ai_v2/checkpoints/shlepa_sft_v1_best.pt
git add -- .gitattributes ai_v2/checkpoints/shlepa_sft_v1_best.pt

Write-Host ""
Write-Host "Checkpoint staged. Review the LFS pointer before committing:"
git lfs ls-files

Write-Host ""
Write-Host "If the file is listed above, run:"
Write-Host 'git commit -m "Add Shlepa SFT checkpoint"'
Write-Host "git push origin $branch"
