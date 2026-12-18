$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
$python = (Resolve-Path (Join-Path $project '.venv\Scripts\pythonw.exe')).Path
$action = New-ScheduledTaskAction -Execute $python -Argument ('-X utf8 "' + (Join-Path $PSScriptRoot 'archive.py') + '"') -WorkingDirectory $project
$user = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
$triggers = @((New-ScheduledTaskTrigger -Daily -At '15:45'),(New-ScheduledTaskTrigger -AtLogOn -User $user))
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit (New-TimeSpan -Hours 2)
$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Limited
Register-ScheduledTask -TaskName 'vnpy-NEW-Stock-Archive' -Action $action -Trigger $triggers -Settings $settings -Principal $principal -Force

$collect = New-ScheduledTaskAction -Execute $python -Argument ('-X utf8 "' + (Join-Path $PSScriptRoot 'collect.py') + '"') -WorkingDirectory $project
$poll = New-ScheduledTaskTrigger -Daily -At '09:00'
$repeat = New-ScheduledTaskTrigger -Once -At '09:00' -RepetitionInterval (New-TimeSpan -Minutes 5) -RepetitionDuration (New-TimeSpan -Minutes 400)
$poll.Repetition = $repeat.Repetition
Register-ScheduledTask -TaskName 'vnpy-NEW-Stock-Collect' -Action $collect -Trigger $poll -Settings $settings -Principal $principal -Force
