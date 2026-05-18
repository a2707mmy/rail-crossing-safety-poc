# RailCrossing_PoC 啟動腳本
#
# 用法 (在此資料夾下):
#   . .\activate.ps1
#
# 同 RailCrossing_Trainer 採 dot-source 模式繞過 CFA 限制

$CondaRoot = "D:\Miniforge3"
$EnvName = "rail_poc"

# 設定 conda 必要環境變數
$Env:CONDA_EXE = "$CondaRoot\Scripts\conda.exe"
$Env:_CONDA_EXE = "$CondaRoot\Scripts\conda.exe"
$Env:_CE_M = $null
$Env:_CE_CONDA = $null
$Env:CONDA_PYTHON_EXE = "$CondaRoot\python.exe"
$Env:_CONDA_ROOT = $CondaRoot

# 防止 Python 寫 .pyc 到 OneDrive
$Env:PYTHONDONTWRITEBYTECODE = "1"

Import-Module "$CondaRoot\shell\condabin\Conda.psm1" -ArgumentList @{ChangePs1 = $true}

if (Test-Path "$CondaRoot\envs\$EnvName") {
    conda activate $EnvName
    Write-Host "[OK] Activated conda env '$EnvName'" -ForegroundColor Green
    Write-Host "     Python: $(python --version 2>&1)"
} else {
    Write-Host "[WARN] Conda env '$EnvName' not found at $CondaRoot\envs\$EnvName" -ForegroundColor Yellow
    Write-Host "       Run from this folder: conda env create -f environment.yml" -ForegroundColor Yellow
}
