' Run run_daily_signal.bat with no visible window.
'
' Task Scheduler runs interactive tasks in a console window. Closing that
' window kills the job (exit 0xC000013A) -- on 2026-10-14 the 17:00 run was
' killed this way 40/44 factors into the recompute. Running the bat hidden
' leaves nothing to close. The bat's exit code is passed through so the
' scheduler history still shows success or failure.
Dim shell, here, rc
Set shell = CreateObject("WScript.Shell")
here = CreateObject("Scripting.FileSystemObject").GetParentFolderName(WScript.ScriptFullName)
rc = shell.Run("cmd /c """ & here & "\run_daily_signal.bat""", 0, True)
WScript.Quit rc
