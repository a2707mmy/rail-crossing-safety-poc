# RailCrossing_Trainer 啟動腳本
#
# 用法 (在此資料夾下):
#   . .\activate.ps1
#
# 為何用 dot-source 而非 conda init:
#   本機啟用了 Windows Defender Controlled Folder Access,
#   阻擋 conda init 寫入 Documents\WindowsPowerShell\
#   詳見專案規劃文件 §3「環境限制」段落

$CondaRoot = "D:\Miniforge3"
$EnvName = "rail_train"

# 設定 conda 必要環境變數 (等同 conda-hook.ps1)
$Env:CONDA_EXE = "$CondaRoot\Scripts\conda.exe"
$Env:_CONDA_EXE = "$CondaRoot\Scripts\conda.exe"
$Env:_CE_M = $null
$Env:_CE_CONDA = $null
$Env:CONDA_PYTHON_EXE = "$CondaRoot\python.exe"
$Env:_CONDA_ROOT = $CondaRoot

# 載入 Conda PowerShell 模組 (讓 conda activate / deactivate 可用)
Import-Module "$CondaRoot\shell\condabin\Conda.psm1" -ArgumentList @{ChangePs1 = $true}

if (Test-Path "$CondaRoot\envs\$EnvName") {
    conda activate $EnvName
    Write-Host "[OK] Activated conda env '$EnvName'" -ForegroundColor Green
    Write-Host "     Python: $(python --version 2>&1)"
} else {
    Write-Host "[WARN] Conda env '$EnvName' not found at $CondaRoot\envs\$EnvName" -ForegroundColor Yellow
    Write-Host "       Run from this folder: conda env create -f environment.yml" -ForegroundColor Yellow
}
