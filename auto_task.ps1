# Registers or removes the weekday task. Mock trading only.
param([switch]$Off, [string]$Name = 'stock-ai mock trading', [switch]$Dry)
$ErrorActionPreference = 'Stop'
if ($Off) {
    Unregister-ScheduledTask -TaskName $Name -Confirm:$false
    Write-Output "OFF: '$Name' removed"
    exit 0
}
$arg = 'src\auto.py'
if ($Dry) { $arg += ' --dry' }
$action = New-ScheduledTaskAction -Execute "$PSScriptRoot\.venv\Scripts\pythonw.exe" -Argument $arg -WorkingDirectory $PSScriptRoot
$trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Monday, Tuesday, Wednesday, Thursday, Friday -At (Get-Date).Date.AddDays(1).AddHours(8).AddMinutes(50)
$logon = New-ScheduledTaskTrigger -AtLogOn -User "$env:USERDOMAIN\$env:USERNAME"
$logon.Delay = 'PT1M'
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Hours 8) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
$me = New-ScheduledTaskPrincipal -UserId "$env:USERDOMAIN\$env:USERNAME" -LogonType Interactive -RunLevel Limited
Register-ScheduledTask -TaskName $Name -Action $action -Trigger $trigger, $logon -Settings $settings -Principal $me -Force | Out-Null
Write-Output "ON: '$Name', next run $((Get-ScheduledTaskInfo -TaskName $Name).NextRunTime)"
