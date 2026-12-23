# DriftGuard - collect_state.ps1
# Reads the REAL security state of a Windows 11 machine and prints ONE JSON object.
# Run PowerShell as Administrator. Pure ASCII on purpose (Windows PowerShell 5.1 reads
# BOM-less files as ANSI). Any check that fails returns null; the Python side refuses nulls
# (except the audit check, which depends on the Windows language).
$ErrorActionPreference = 'Stop'

function Safe([scriptblock]$b) { try { & $b } catch { $null } }
function B($v) { if ($null -eq $v) { $null } elseif ($v) { 1 } else { 0 } }

$fw  = Safe { (Get-NetFirewallProfile -All | Where-Object { -not $_.Enabled }).Count -gt 0 }

$ts  = 'HKLM:\SYSTEM\CurrentControlSet\Control\Terminal Server'
$rdp = Safe { (Get-ItemProperty $ts).fDenyTSConnections -eq 0 }
$nla = Safe {
  if ((Get-ItemProperty $ts).fDenyTSConnections -ne 0) { $true }   # RDP off -> nothing to protect
  else { (Get-ItemProperty "$ts\WinStations\RDP-Tcp").UserAuthentication -eq 1 }
}

# password policy (secedit key names are not localized)
$len = $null; $cplx = $null
try {
  $f = Join-Path $env:TEMP 'dg_secpol.inf'
  secedit /export /cfg $f /areas SECURITYPOLICY | Out-Null
  $t = Get-Content $f
  $len  = [int](($t | Select-String '^MinimumPasswordLength').ToString().Split('=')[1].Trim())
  $cplx = [int](($t | Select-String '^PasswordComplexity').ToString().Split('=')[1].Trim())
  Remove-Item $f -Force
} catch { }

$smb1  = Safe { (Get-SmbServerConfiguration).EnableSMB1Protocol }
$guest = Safe { [bool](Get-LocalUser | Where-Object { $_.SID.Value -like '*-501' }).Enabled }   # SID: any language
$def   = Safe { -not (Get-MpComputerStatus).RealTimeProtectionEnabled }

$bl = Safe {
  $s = "$((Get-BitLockerVolume -MountPoint $env:SystemDrive).ProtectionStatus)"
  -not ($s -eq 'On' -or $s -eq '1')
}
$sb = Safe { -not (Confirm-SecureBootUEFI) }

# logon auditing, queried by subcategory GUID (language independent); the answer text is localized
$audit = Safe {
  $o = auditpol /get /subcategory:"{0CCE9215-28C9-11D2-A7CD-0000F87571E3}" /r | ConvertFrom-Csv
  $s = "$($o.'Inclusion Setting')"
  if ($s -match 'Success|Failure|Succ.s|Chec|R.ussite') { $false }
  elseif ($s -match 'No Auditing|Aucun') { $true }
  else { $null }
}

# days since the last installed update
$days = Safe {
  $d = (Get-HotFix | Where-Object { $_.InstalledOn } | Sort-Object InstalledOn -Descending | Select-Object -First 1).InstalledOn
  if ($null -eq $d) { throw 'none' }
  [int]((Get-Date) - $d).TotalDays
}
if ($null -eq $days) {
  $days = Safe {
    $k = (Get-ItemProperty 'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\WindowsUpdate\Auto Update\Results\Install').LastSuccessTime
    [int]((Get-Date) - [datetime]::Parse($k)).TotalDays
  }
}

$ports  = Safe { (Get-NetTCPConnection -State Listen | Select-Object -ExpandProperty LocalPort -Unique).Count }
$admins = Safe { (Get-LocalGroupMember -SID 'S-1-5-32-544').Count }

[ordered]@{
  firewall_disabled     = B $fw
  rdp_enabled           = B $rdp
  smbv1_enabled         = B $smb1
  guest_account_enabled = B $guest
  defender_disabled     = B $def
  bitlocker_disabled    = B $bl
  audit_policy_disabled = B $audit
  secure_boot_disabled  = B $sb
  rdp_nla_enabled       = B $nla
  min_password_length   = $len
  password_complexity   = $cplx
  days_since_patch      = $days
  open_ports            = $ports
  local_admin_count     = $admins
} | ConvertTo-Json -Compress
