# launch_phase2.ps1 - Phase 2 自動觸發包裝 (供 Windows Task Scheduler 呼叫)
#
# 功能:
#   - 啟動 capture_cctv.py 多目標模式 (車輛 + 行人 + 火車)
#   - 運行 2 小時 (--duration-minutes 120)
#   - 所有輸出寫入 _phase2_run.log
#
# 由 schtasks 註冊的一次性任務於 2026-05-17 20:00 自動執行

$ErrorActionPreference = "Continue"

$LogFile = "D:\rail_data_workspace\taiwan_manual_raw\_phase2_run.log"
$PythonExe = "D:\Miniforge3\envs\rail_train\python.exe"
$ProjectDir = "d:\OneDrive - 交通部鐵道局\專案開發\RailCrossing_Trainer"
$Script = "$ProjectDir\scripts\capture_cctv.py"

Set-Location $ProjectDir

"=== Phase 2 launch start: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ===" |
    Out-File $LogFile -Append -Encoding utf8

& $PythonExe $Script `
    --stream-url "https://trafficvideo3.tainan.gov.tw/eecc9a70" `
    --output-dir "D:\rail_data_workspace\taiwan_manual_raw" `
    --max-captures 999 `
    --duration-minutes 120 `
    --detection-interval-frames 15 `
    --confidence 0.30 `
    --periodic-seconds 180 `
    --filename-prefix "kangchiao" `
    *>> $LogFile

"=== Phase 2 finished: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ===" |
    Out-File $LogFile -Append -Encoding utf8
