# Run once by the owner: stores the APK signing key in this repository's GitHub Secrets (encrypted, never readable again).
#   pwsh -File tools/set_signing_secrets.ps1 -Keystore <path of the keystore>
# The values are never printed. To revoke: gh secret delete SIGNING_KEYSTORE and gh secret delete SIGNING_PASSWORD.
param([Parameter(Mandatory)][string]$Keystore)
$ErrorActionPreference = 'Stop'
$repo = 'HuSand/mornye-vocal'
$file = (Resolve-Path $Keystore).Path
$password = Read-Host 'Keystore password (Enter for the Android default)' -MaskInput
if (-not $password) { $password = 'android' }
[Convert]::ToBase64String([IO.File]::ReadAllBytes($file)) | gh secret set SIGNING_KEYSTORE --repo $repo
if ($LASTEXITCODE) { throw 'SIGNING_KEYSTORE could not be stored' }
$password | gh secret set SIGNING_PASSWORD --repo $repo
if ($LASTEXITCODE) { throw 'SIGNING_PASSWORD could not be stored' }
gh secret list --repo $repo
