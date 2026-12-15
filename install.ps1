# BaseRT one-shot installer for Windows.
#
#   irm https://raw.githubusercontent.com/basecompute/baseRT/main/install.ps1 | iex
#
# Downloads the newest prebuilt engine bundle for Windows x86-64 (AMD ROCm, for
# the integrated GPU of Strix Halo and Strix Point, through AMD's HIP runtime):
# the engine library, the basert CLI and the runtime tools. It checks the
# bundle's SHA-256 against the one the release publishes, unpacks it under
# %USERPROFILE%\.basert\versions\<v>\ and has the bundle's own basert place it
# there: versions\current is a directory junction to the version in use, and
# that folder is what goes on your PATH. Nothing needs an administrator.
# basert updates itself later (a command run in a terminal, or `basert self
# update` by hand), and `basert self use <v>` goes back. Re-running installs
# the target release the same way, and skips the download when you are
# already on it. The server `basert serve` runs, superfluid, is not in the
# bundle: the installed basert downloads the release that serves its engine
# beside itself, and does the same at its first `basert serve` when this step
# fails. Works in Windows PowerShell 5.1 and PowerShell 7.
#
# Environment overrides:
#   BASERT_INSTALL_DIR     install location         (default: %USERPROFILE%\.basert)
#   BASERT_VERSION         release tag, e.g. v0.6.0 (default: the newest with a Windows bundle)
#   BASERT_FORCE           set to 1 to reinstall even if already up to date
#   BASERT_NO_MODIFY_PATH  set to 1 to leave your PATH as it is
#   BASERT_RELEASES        a release listing in GitHub's form, a URL or a file, read in
#                          place of GitHub's (a mirror's): the one `basert self update`
#                          reads too. Its assets may be named by a path on this machine.
& {
$ErrorActionPreference = 'Stop'
# Windows PowerShell 5.1 draws a progress bar per chunk, which slows a download
# down many times over.
$ProgressPreference = 'SilentlyContinue'

function Say($m)  { Write-Host -NoNewline -ForegroundColor Blue 'basert '; Write-Host $m }
function Warn($m) { Write-Host -NoNewline -ForegroundColor Yellow 'basert '; Write-Host $m }
# A failure throws, so `irm | iex` leaves the user's PowerShell open.
function Fail($m) { throw "basert: $m" }
# A program run with its stderr as it is. When this script's output is
# redirected, Windows PowerShell turns each stderr line into an error, which
# 'Stop' would make fatal: a program's exit code is what decides here.
function Native([scriptblock] $run) {
  $was = $ErrorActionPreference
  $ErrorActionPreference = 'Continue'
  try { & $run } finally { $ErrorActionPreference = $was }
}
# A program's output with its stderr dropped.
function Quiet([scriptblock] $run) {
  $was = $ErrorActionPreference
  $ErrorActionPreference = 'Continue'
  try { & $run 2>$null } finally { $ErrorActionPreference = $was }
}

$repo = 'basecompute/baseRT'
$platform = 'windows-x64-rocm'
$root = if ($env:BASERT_INSTALL_DIR) { $env:BASERT_INSTALL_DIR } else { Join-Path $env:USERPROFILE '.basert' }
$root = [IO.Path]::GetFullPath($root)
$versions = Join-Path $root 'versions'
$current = Join-Path $versions 'current'
$stampFile = Join-Path $root '.release'

# --- this machine -------------------------------------------------------------
# The machine's architecture, also from a 32-bit PowerShell on a 64-bit Windows.
$arch = if ($env:PROCESSOR_ARCHITEW6432) { $env:PROCESSOR_ARCHITEW6432 } else { $env:PROCESSOR_ARCHITECTURE }
if ($arch -ne 'AMD64') {
  Fail "BaseRT on Windows runs on x86-64 with an AMD Strix Halo or Strix Point GPU; this is $arch."
}
$system32 = Join-Path $env:SystemRoot 'System32'
# Windows' own tar (bsdtar): a GNU tar from Git or MSYS on PATH reads C:\ as a host.
$tar = Join-Path $system32 'tar.exe'
if (-not (Test-Path $tar)) { Fail 'tar.exe is required (Windows 10 1803 and later have it).' }
$curl = Join-Path $system32 'curl.exe'
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

# The engine runs on the GPU through AMD's HIP runtime, which the display
# driver installs (amdhip64_7.dll). It also uses AMD's hipBLAS and hipBLASLt:
# a bundle from 0.6.0 on carries them, an older one takes them from AMD's HIP
# SDK (checked once the bundle is unpacked). This installer says what is
# missing; it installs neither.
$missing = @()
$gpus = @()
try { $gpus = @(Get-CimInstance Win32_VideoController | ForEach-Object { $_.Name }) } catch { }
$strix = $gpus | Where-Object { $_ -match 'Radeon\(TM\)? (8060S|8050S|8040S|890M|880M)' }
if ($gpus.Count -gt 0 -and -not $strix) {
  Warn "the engine is built for AMD Strix Halo (Radeon 8060S, 8050S, 8040S) and Strix Point (Radeon 890M, 880M) GPUs; this machine has: $($gpus -join ', ')."
}
if (-not (Test-Path (Join-Path $system32 'amdhip64_7.dll'))) {
  $missing += "- AMD's HIP runtime (amdhip64_7.dll), which AMD's display driver installs: AMD Software: Adrenalin Edition, https://www.amd.com/en/support"
}
foreach ($m in $missing) { Warn "the engine needs $($m.Substring(2))" }

# --- the release (one listing read) -----------------------------------------------
function Read-Listing($at) {
  if ($at -match '^https?://') { return Invoke-RestMethod -UseBasicParsing -Uri $at }
  if ($at -like 'file:*') { $at = ([Uri] $at).LocalPath }
  return Get-Content -Raw -LiteralPath $at | ConvertFrom-Json
}
# `0.6.1` (or `v0.6.1`) as a number that sorts as the version does; $null for anything else.
function Version-Key($v) {
  $parts = @($v.TrimStart('v').Split('.'))
  if ($parts.Count -gt 4) { return $null }
  $key = [decimal] 0
  for ($i = 0; $i -lt 4; $i++) {
    $n = 0
    if ($i -lt $parts.Count -and (-not [int]::TryParse($parts[$i], [ref] $n) -or $n -lt 0 -or $n -gt 9999)) { return $null }
    $key = $key * 10000 + $n
  }
  return $key
}

$want = $env:BASERT_VERSION
if ($env:BASERT_RELEASES) {
  $listing = $env:BASERT_RELEASES
} elseif ($want) {
  $listing = "https://api.github.com/repos/$repo/releases/tags/$want"
} else {
  $listing = "https://api.github.com/repos/$repo/releases?per_page=30"
}
if ($want) { Say "resolving release $want" } else { Say 'resolving the newest release with a Windows bundle' }
try { $releases = Read-Listing $listing } catch { Fail "could not read the release listing $listing ($($_.Exception.Message))." }

# The newest release (or the one named) that is neither a draft nor a
# pre-release and publishes the Windows bundle and its checksum: as `basert
# self update` chooses. ForEach, not a pipeline: Windows PowerShell passes a
# parsed JSON array down a pipeline as one object.
$chosen = $null
foreach ($r in $releases) {
  if ($r.draft -or $r.prerelease) { continue }
  $v = ([string] $r.tag_name).TrimStart('v')
  $key = Version-Key $v
  if ($null -eq $key) { continue }
  if ($want -and $v -ne $want.TrimStart('v')) { continue }
  $name = "basert-engine-$platform-$v.tar.gz"
  $tarball = $null; $checksum = $null
  foreach ($a in $r.assets) {
    if ($a.name -eq $name) { $tarball = $a }
    if ($a.name -eq "$name.sha256") { $checksum = $a }
  }
  if (-not ($tarball -and $checksum)) { continue }
  if ($null -eq $chosen -or $key -gt $chosen.key) {
    $chosen = [pscustomobject] @{ key = $key; version = $v; tag = [string] $r.tag_name; name = $name; tarball = $tarball; checksum = $checksum }
  }
}
if (-not $chosen) {
  if ($want) { Fail "release $want publishes no $platform bundle (basert-engine-$platform-*.tar.gz); Windows bundles start with 0.6.0." }
  Fail "no release in $listing publishes a $platform bundle yet."
}
$tag = $chosen.tag
Say "platform Windows/x86-64 -> basert-engine-$platform ($tag)"

# --- skip if already up to date ---------------------------------------------------
$launcher = Join-Path $current 'basert.exe'
if ($env:BASERT_FORCE -ne '1' -and (Test-Path $launcher) -and (Test-Path $stampFile) -and
    ((Get-Content -Raw $stampFile).Trim() -eq $tag)) {
  Say "already on $tag at $root - nothing to do (set BASERT_FORCE=1 to reinstall)."
  return
}

# --- download and check -------------------------------------------------------------
# Under versions\, so the release is moved into place on the same volume.
$staging = Join-Path $versions '.staging'
$work = Join-Path $staging "download-$PID"
$stage = Join-Path $staging "install-$PID"
function Fetch($url, $to) {
  if ($url -like 'file:*') { $url = ([Uri] $url).LocalPath }
  if ($url -notmatch '^https?://') { Copy-Item -LiteralPath $url -Destination $to; return }
  if (Test-Path $curl) {
    Native { & $curl -fL --progress-bar -o $to $url }
    if ($LASTEXITCODE -ne 0) { throw "curl.exe exited with $LASTEXITCODE" }
  } else {
    Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile $to
  }
}
try {
  foreach ($d in $work, $stage) {
    if (Test-Path $d) { Remove-Item -Recurse -Force $d }
    New-Item -ItemType Directory -Force -Path $d | Out-Null
  }
  $archive = Join-Path $work $chosen.name
  $size = if ($chosen.tarball.size) { ' ({0:N0} MB)' -f ($chosen.tarball.size / 1MB) } else { '' }
  Say "downloading $($chosen.name)$size"
  try { Fetch $chosen.tarball.browser_download_url $archive }
  catch { Fail "could not download $($chosen.tarball.browser_download_url) ($($_.Exception.Message))." }
  try { Fetch $chosen.checksum.browser_download_url "$archive.sha256" }
  catch { Fail "could not download its checksum ($($_.Exception.Message))." }
  $expect = ((Get-Content -Raw "$archive.sha256").Trim() -split '\s+')[0].ToLower()
  $have = (Get-FileHash -Algorithm SHA256 -LiteralPath $archive).Hash.ToLower()
  if ($expect -ne $have) { Fail "checksum mismatch for $($chosen.name): the release says $expect, the download is $have. Nothing was changed." }
  Say 'checksum verified'

  Native { & $tar -xzf $archive -C $stage }
  if ($LASTEXITCODE -ne 0) { Fail "could not unpack $($chosen.name)." }
  Remove-Item -Recurse -Force $work
  $new = Join-Path $stage 'basert.exe'
  if (-not (Test-Path $new)) { Fail "$($chosen.name) holds no basert.exe." }
  # A bundle without AMD's maths libraries beside the engine takes them from
  # the HIP SDK.
  if (-not (Test-Path (Join-Path $stage 'hipblaslt.dll'))) {
    $sdk = @()
    if ($env:HIP_PATH) { $sdk += Join-Path $env:HIP_PATH 'bin\hipblaslt.dll' }
    $sdkRoot = Join-Path ${env:ProgramFiles} 'AMD\ROCm'
    if (Test-Path $sdkRoot) { $sdk += @(Get-ChildItem $sdkRoot -Directory | ForEach-Object { Join-Path $_.FullName 'bin\hipblaslt.dll' }) }
    if (-not ($sdk | Where-Object { Test-Path $_ })) {
      $m = "- AMD's HIP SDK for Windows (7.2 is the tested one), for hipBLAS and hipBLASLt, which $tag does not carry: https://www.amd.com/en/developer/resources/rocm-hub/hip-sdk.html"
      $missing += $m
      Warn "the engine needs $($m.Substring(2))"
    }
  }
  # The release must start here before it takes the place of one that does.
  $said = Quiet { & $new --version }
  if ($LASTEXITCODE -ne 0 -or "$said" -ne "basert $($chosen.version)") {
    Fail "the basert in $($chosen.name) does not start on this machine (it said: $said); nothing was changed."
  }

  # --- install ---------------------------------------------------------------------
  # The release places itself: under versions\<v>, versions\current turned to
  # it, the version it replaces kept to go back to.
  Quiet { & $new self install --help } | Out-Null
  if ($LASTEXITCODE -ne 0) { Fail "basert $($chosen.version) cannot install itself on Windows; install 0.6.0 or later." }
  Native { & $new self install --from $stage --root $root }
  if ($LASTEXITCODE -ne 0) { Fail "placing $tag in $root failed (see above); what was installed is as it was." }
} finally {
  foreach ($d in $work, $stage) { if (Test-Path $d) { Remove-Item -Recurse -Force $d -ErrorAction SilentlyContinue } }
}
$said = Quiet { & $launcher --version }
if ($LASTEXITCODE -ne 0 -or "$said" -ne "basert $($chosen.version)") { Fail "the basert in $current does not start (it said: $said)." }
Say "installed $tag to $(Join-Path $versions $chosen.version)"

# --- superfluid, the server `basert serve` runs ---------------------------------------
# The launcher downloads the release that serves its engine, checks its SHA-256
# against the published one and installs it in $root\superfluid. Not fatal
# here: a start installs it too, and `basert superfluid install` does it by hand.
Say 'installing superfluid, the server basert serve runs'
Native { & $launcher superfluid install }
if ($LASTEXITCODE -ne 0) {
  Warn "superfluid could not be installed now; 'basert serve' installs it at its first start,"
  Warn "or run: $launcher superfluid install"
}

# --- PATH ------------------------------------------------------------------------
# The user's PATH, read and written as the registry holds it, so an entry such
# as %USERPROFILE%\bin stays one.
$onPath = $false
$key = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey('Environment', $true)
try {
  $mine = [string] $key.GetValue('Path', '', [Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames)
  $dirs = @($mine -split ';' | Where-Object { $_ })
  $onPath = @($dirs | Where-Object { $_.TrimEnd('\') -eq $current }).Count -gt 0
  if (-not $onPath -and $env:BASERT_NO_MODIFY_PATH -ne '1') {
    $key.SetValue('Path', (($dirs + $current) -join ';'), [Microsoft.Win32.RegistryValueKind]::ExpandString)
    # Setting a variable this way tells running programs (Explorer, new
    # terminals) that the environment changed.
    [Environment]::SetEnvironmentVariable('BASERT_PATH_SET', '1', 'User')
    [Environment]::SetEnvironmentVariable('BASERT_PATH_SET', $null, 'User')
    Say "added $current to your PATH: a terminal opened from now on finds basert"
    $onPath = $true
  }
} finally { $key.Close() }
if ($onPath -and @($env:Path -split ';' | Where-Object { $_.TrimEnd('\') -eq $current }).Count -eq 0) {
  $env:Path = "$env:Path;$current"
}

# --- done ------------------------------------------------------------------------
Say 'done.'
if (-not $onPath) {
  Write-Host ''
  Write-Host "  Add basert to your PATH: $current"
}
if ($missing.Count -gt 0) {
  Write-Host ''
  Write-Host '  First install what the engine needs:'
  foreach ($m in $missing) { Write-Host "    $m" }
}
# The NPU beside the GPU reads prompts faster; the engine runs without it.
if ((Test-Path (Join-Path $current 'baseRT_rocm_npu.dll')) -and -not (Test-Path (Join-Path $system32 'xrt_coreutil.dll'))) {
  $npu = $null
  try { $npu = Get-CimInstance Win32_PnPEntity -Filter "Name LIKE '%NPU%'" | Select-Object -First 1 } catch { }
  if ($npu) {
    Write-Host ''
    Write-Host '  Optional: this machine has an NPU, which the engine uses beside the GPU to read prompts'
    Write-Host "  faster. BaseRT works without it, on the GPU alone. To use it, install AMD's NPU driver"
    Write-Host '  (it installs xrt_coreutil.dll): https://www.amd.com/en/support'
  }
}
Write-Host ''
Write-Host '  Try it (in a new terminal):'
Write-Host '    basert pull basecompute/Qwen3-0.6B'
Write-Host '    basert chat basecompute/Qwen3-0.6B'
Write-Host '    basert serve basecompute/Qwen3-0.6B   # an OpenAI-compatible server'
Write-Host ''
Write-Host '  Updates: basert updates itself, with the superfluid it needs: a command run'
Write-Host '  in a terminal installs a newer release as soon as it is out.'
Write-Host '    basert self auto-update wait 3   # wait 3 days after a release first'
Write-Host '    basert self auto-update off      # turn that off (--no-update skips one run)'
Write-Host '    basert self update               # the newest release, now'
Write-Host ''
Write-Host "  Docs: https://github.com/$repo"
}
