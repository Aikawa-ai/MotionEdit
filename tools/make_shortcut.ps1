# デスクトップに MotionEdit のショートカットを作る(作り直しても可)。
#   powershell -ExecutionPolicy Bypass -File tools\make_shortcut.ps1
$root = Split-Path -Parent $PSScriptRoot
$pythonw = Join-Path (Split-Path (Get-Command python).Source) 'pythonw.exe'
if (-not (Test-Path $pythonw)) { throw "pythonw.exe が見つかりません: $pythonw" }
$desktop = [Environment]::GetFolderPath('Desktop')
$lnk = Join-Path $desktop 'MotionEdit.lnk'
$sh = New-Object -ComObject WScript.Shell
$s = $sh.CreateShortcut($lnk)
$s.TargetPath = $pythonw
$s.Arguments = '"' + (Join-Path $root 'MotionEdit.pyw') + '"'
$s.WorkingDirectory = $root
$s.IconLocation = (Join-Path $root 'motionedit\gui\resources\motionedit.ico') + ',0'
$s.Description = 'MotionEdit - FBX のモーション編集'
$s.Save()
Write-Output "作成しました: $lnk"
