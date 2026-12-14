$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
$python = (Resolve-Path (Join-Path $project '.venv\Scripts\pythonw.exe')).Path
$action = New-ScheduledTaskAction -Execute $python -Argument ('-X utf8 "' + (Join-Path $PSScriptRoot 'archive.py') + '"') -WorkingDirectory $project
$user = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
$triggers = @((New-ScheduledTaskTrigger -Daily -At '15:45'),(New-ScheduledTaskTrigger -AtLogOn -User $user))
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit (New-TimeSpan -Hours 2)
$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Limited
Register-ScheduledTask -TaskName 'vnpy-NEW-Stock-Archive' -Action $action -Trigger $triggers -Settings $settings -Principal $principal -Force
