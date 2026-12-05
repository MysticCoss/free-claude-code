#Requires -Version 5.1
<#
    The fork's in-app update, end to end, on a GitHub-hosted Windows runner, a
    throw-away machine per scenario. The runner first gets what a new machine has:
    only Windows itself on PATH (no Git, Node, Python, PowerShell 7) and a clean
    environment. uv is installed the way the README says. Run by
    .github/workflows/release-gate.yml, which sets the E2E_* variables.

    published      : a published version (main) updates itself to the branch with
                     its own guardian, "Update" as the Admin UI asks.
    auto           : the branch, installed with a lower version, updates itself
                     automatically, so with the branch's own guardian.
    desktop-auto   : the same for FCC Desktop.
    server-manual  : the branch's own guardian, "Update" as the Admin UI asks.
    cli            : the branch's own fcc-update from a command prompt.
#>
param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('published', 'auto', 'desktop-auto', 'server-manual', 'cli')][string]$Scenario,
    [switch]$Inner
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$Area = 'C:\fcc'
$Out = "$Area\out"
$Marker = "$Area\throw-away-runner.txt"

if (-not $Inner) {
    # Never on a real machine: this rewrites PATH and stops every FCC process.
    if ($env:GITHUB_ACTIONS -ne 'true' -or $env:RUNNER_ENVIRONMENT -ne 'github-hosted') {
        throw 'This script only runs on a GitHub-hosted runner.'
    }
    New-Item -ItemType Directory -Force -Path $Out | Out-Null
    Set-Content -LiteralPath $Marker -Value $env:GITHUB_RUN_ID -Encoding ASCII
    $os = Get-CimInstance Win32_OperatingSystem
    Write-Host "runner: $($os.Caption) $($os.Version) $env:PROCESSOR_ARCHITECTURE, $env:NUMBER_OF_PROCESSORS CPUs, $([math]::Round($os.TotalVisibleMemorySize / 1MB)) GB"
    Write-Host "session $((Get-Process -Id $PID).SessionId), interactive $([Environment]::UserInteractive), PowerShell $($PSVersionTable.PSVersion)"
    Write-Host "user $env:USERNAME, profile $env:USERPROFILE, free on C: $([math]::Round((Get-PSDrive C).Free / 1GB)) GB"

    # A new machine has no Python. The runner's are outside PATH, but uv finds
    # them through the registry and the py launcher.
    foreach ($key in 'HKLM:\SOFTWARE\Python', 'HKLM:\SOFTWARE\WOW6432Node\Python', 'HKCU:\SOFTWARE\Python') {
        if (Test-Path -LiteralPath $key) { Remove-Item -LiteralPath $key -Recurse -Force }
    }
    foreach ($file in "$env:SystemRoot\py.exe", "$env:SystemRoot\pyw.exe") {
        if (Test-Path -LiteralPath $file) { Remove-Item -LiteralPath $file -Force }
    }
    if (Test-Path -LiteralPath 'C:\hostedtoolcache\windows\Python') { Rename-Item -LiteralPath 'C:\hostedtoolcache\windows\Python' -NewName 'hidden' }

    $profileDir = $env:USERPROFILE
    foreach ($folder in 'AppData\Roaming', 'AppData\Local\Temp', 'AppData\Local\Microsoft\WindowsApps') {
        New-Item -ItemType Directory -Force -Path (Join-Path $profileDir $folder) | Out-Null
    }
    $system = $env:SystemRoot
    $machinePath = "$system\system32;$system;$system\System32\Wbem;$system\System32\WindowsPowerShell\v1.0\;$system\System32\OpenSSH\"
    $userPath = "$profileDir\AppData\Local\Microsoft\WindowsApps"
    [Environment]::SetEnvironmentVariable('Path', $machinePath, 'Machine')
    [Environment]::SetEnvironmentVariable('Path', $userPath, 'User')

    $clean = [ordered]@{}
    foreach ($name in 'ALLUSERSPROFILE', 'CommonProgramFiles', 'CommonProgramFiles(x86)', 'CommonProgramW6432', 'COMPUTERNAME', 'ComSpec',
        'DriverData', 'LOGONSERVER', 'NUMBER_OF_PROCESSORS', 'OS', 'PROCESSOR_ARCHITECTURE', 'PROCESSOR_IDENTIFIER', 'PROCESSOR_LEVEL',
        'PROCESSOR_REVISION', 'ProgramData', 'ProgramFiles', 'ProgramFiles(x86)', 'ProgramFiles(Arm)', 'ProgramW6432', 'PUBLIC', 'SESSIONNAME',
        'SystemDrive', 'SystemRoot', 'USERDOMAIN', 'USERNAME', 'windir') {
        $value = [Environment]::GetEnvironmentVariable($name)
        if ($value) { $clean[$name] = $value }
    }
    # What this run tests; the inner script takes the values out of its environment.
    Get-ChildItem -Path 'Env:E2E_*' | ForEach-Object { if ($_.Value) { $clean[$_.Name] = $_.Value } }
    $clean['PATHEXT'] = '.COM;.EXE;.BAT;.CMD;.VBS;.VBE;.JS;.JSE;.WSF;.WSH;.MSC'
    $clean['USERPROFILE'] = $profileDir
    $clean['HOMEDRIVE'] = $profileDir.Substring(0, 2)
    $clean['HOMEPATH'] = $profileDir.Substring(2)
    $clean['APPDATA'] = "$profileDir\AppData\Roaming"
    $clean['LOCALAPPDATA'] = "$profileDir\AppData\Local"
    $clean['TEMP'] = "$profileDir\AppData\Local\Temp"
    $clean['TMP'] = $clean['TEMP']
    $clean['Path'] = "$machinePath;$userPath"
    $clean['PSModulePath'] = "$profileDir\Documents\WindowsPowerShell\Modules;$env:ProgramFiles\WindowsPowerShell\Modules;$system\system32\WindowsPowerShell\v1.0\Modules"

    $info = New-Object Diagnostics.ProcessStartInfo
    $info.FileName = "$system\System32\WindowsPowerShell\v1.0\powershell.exe"
    $info.Arguments = "-NoProfile -ExecutionPolicy Bypass -File `"$PSCommandPath`" -Scenario $Scenario -Inner"
    $info.UseShellExecute = $false
    $info.WorkingDirectory = $profileDir
    $info.EnvironmentVariables.Clear()
    foreach ($entry in $clean.GetEnumerator()) { $info.EnvironmentVariables[$entry.Key] = $entry.Value }
    $process = [Diagnostics.Process]::Start($info)
    $process.WaitForExit()
    exit $process.ExitCode
}

if (-not (Test-Path -LiteralPath $Marker)) { throw 'This script only runs on a GitHub-hosted runner.' }
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

function Get-Setting {
    param([string]$Name, [bool]$Required = $true)
    $value = [Environment]::GetEnvironmentVariable($Name)
    if ($Required -and -not $value) { throw "$Name is not set." }
    return "$value"
}

$Repo = Get-Setting 'E2E_REPO'
$Branch = Get-Setting 'E2E_BRANCH'
$Target = Get-Setting 'E2E_TARGET'
# What FCC's own installer and updater ask uv for on Windows.
$Python = "cpython-$(Get-Setting 'E2E_PYTHON')-windows-x86_64-none"
$isPublished = $Scenario -eq 'published'
$PublishedRepo = Get-Setting 'E2E_PUBLISHED_REPO' $isPublished
$PublishedRef = Get-Setting 'E2E_PUBLISHED_REF' $isPublished
$PublishedVersion = Get-Setting 'E2E_PUBLISHED_VERSION' $isPublished
$PublishedAs = Get-Setting 'E2E_PUBLISHED_AS' $false
$PublishedPython = "cpython-$(Get-Setting 'E2E_PUBLISHED_PYTHON' $isPublished)-windows-x86_64-none"
Get-ChildItem -Path 'Env:E2E_*' | ForEach-Object { Remove-Item -LiteralPath "Env:$($_.Name)" }
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProviderPort = 18999
$OldVersion = '6.19.60+f1.0'
$Home_ = $env:USERPROFILE
$Fcc = Join-Path $Home_ '.fcc'
$Bin = Join-Path $Home_ '.local\bin'
$Progress = Join-Path $Fcc 'update\progress.json'
$WorkDir = Join-Path $Fcc 'tmp\update'
$Minutes = 30
$Result = [ordered]@{ scenario = $Scenario; ok = $false; error = $null; checks = @() }

function Write-Step {
    param([string]$Message)
    $line = '{0:HH:mm:ss} {1}' -f (Get-Date), $Message
    Write-Host $line
    Add-Content -LiteralPath "$Out\run.log" -Value $line -Encoding UTF8
}

function Add-Check {
    param([string]$Name, [bool]$Ok, [string]$Detail = '')
    $script:Result.checks += [ordered]@{ name = $Name; ok = $Ok; detail = $Detail }
    Write-Step ('{0} {1} {2}' -f $(if ($Ok) { 'PASS' } else { 'FAIL' }), $Name, $Detail)
}

function Update-PathFromRegistry {
    $env:Path = [Environment]::GetEnvironmentVariable('Path', 'Machine') + ';' + [Environment]::GetEnvironmentVariable('Path', 'User')
}

function Invoke-Tool {
    # cmd.exe does the redirection: Windows PowerShell turns a native program's
    # stderr into errors.
    param([string]$Name, [string]$CommandLine)
    Write-Step "run: $CommandLine"
    $info = New-Object Diagnostics.ProcessStartInfo
    $info.FileName = "$env:SystemRoot\System32\cmd.exe"
    $info.Arguments = '/d /s /c "' + $CommandLine + ' > "' + "$Out\$Name.txt" + '" 2>&1"'
    $info.UseShellExecute = $false
    $info.WorkingDirectory = $Home_
    $process = [Diagnostics.Process]::Start($info)
    $process.WaitForExit()
    Write-Step "$Name exit $($process.ExitCode)"
    return $process.ExitCode
}

function Invoke-Required {
    param([string]$Name, [string]$CommandLine)
    $code = Invoke-Tool -Name $Name -CommandLine $CommandLine
    if ($code -ne 0) { throw "$Name failed with exit code $code (see $Name.txt)." }
}

function Invoke-Admin {
    param([string]$Path, [string]$Method = 'Get', [int]$TimeoutSec = 60)
    $request = @{ Uri = "http://127.0.0.1:8082$Path"; Method = $Method; TimeoutSec = $TimeoutSec; UseBasicParsing = $true }
    if ($Method -eq 'Post') { $request.Body = '{}'; $request.ContentType = 'application/json' }
    return Invoke-RestMethod @request
}

function Test-Port {
    param([int]$Port)
    $client = New-Object Net.Sockets.TcpClient
    try { $client.Connect('127.0.0.1', $Port); return $true } catch { return $false } finally { $client.Dispose() }
}

function Wait-Server {
    param([int]$Minutes = 4)
    $deadline = (Get-Date).AddMinutes($Minutes)
    while ((Get-Date) -lt $deadline) {
        try {
            if ((Invoke-Admin -Path '/health' -TimeoutSec 5).status -eq 'healthy') { return $true }
        } catch { }
        Start-Sleep -Seconds 1
    }
    return $false
}

function Wait-Update {
    $deadline = (Get-Date).AddMinutes($Minutes)
    $last = ''
    while ((Get-Date) -lt $deadline) {
        if (Test-Path -LiteralPath $Progress) {
            $state = $null
            try { $state = Get-Content -LiteralPath $Progress -Raw -Encoding UTF8 | ConvertFrom-Json } catch { }
            if ($state -and $state.stage -ne $last) {
                $last = $state.stage
                Write-Step "guardian stage: $last $($state.message) $($state.error)"
            }
            if ($last -eq 'done' -or $last -eq 'error') { return $state }
        }
        Start-Sleep -Seconds 2
    }
    throw "The update did not finish within $Minutes minutes (last stage: '$last')."
}

function Start-Fcc {
    param([string]$Name)
    $exe = Join-Path $Bin "$Name.exe"
    Write-Step "starting $Name"
    Start-Process -FilePath $exe -WorkingDirectory $Home_ -WindowStyle Minimized
    if (-not (Wait-Server)) { throw "$Name did not start listening on port 8082." }
}

function Set-FccConfig {
    param([bool]$Auto)
    New-Item -ItemType Directory -Force -Path $Fcc | Out-Null
    $lines = @(
        'MODEL=llamacpp/test-model',
        "LLAMACPP_BASE_URL=http://127.0.0.1:$ProviderPort/v1",
        'PROVIDER_RATE_LIMIT=1000',
        'PROVIDER_RATE_WINDOW=1',
        'PROVIDER_MAX_CONCURRENCY=16',
        'MESSAGING_PLATFORM=none',
        'VOICE_NOTE_ENABLED=false',
        'FCC_OPEN_BROWSER=false',
        'PROXY_AUTH_ENABLED=false',
        'ENABLE_CLAUDE_DESKTOP_3P=true',
        "FCC_UPDATE_REPO=$Repo",
        "FCC_UPDATE_BRANCH=$Branch",
        "FCC_UPDATE_AUTO=$(if ($Auto) { 'true' } else { 'false' })",
        'FCC_UPDATE_POLL_HOURS=0.01'
    )
    [IO.File]::WriteAllText((Join-Path $Fcc '.env'), (($lines -join "`n") + "`n"), (New-Object Text.UTF8Encoding $false))
}

function Confirm-Version {
    param([string]$Label, [string]$Expected)
    Invoke-Required -Name "version-$Label" -CommandLine "`"$Bin\fcc-server.exe`" --version"
    $text = (Get-Content -LiteralPath "$Out\version-$Label.txt" -Raw).Trim()
    Add-Check -Name "$Label version is $Expected" -Ok ($text -match [regex]::Escape($Expected)) -Detail $text
}

function Confirm-Running {
    param([string]$Label, [string]$Expected)
    $up = Wait-Server -Minutes 6
    Add-Check -Name "$Label server answers on 8082" -Ok $up
    if (-not $up) { return }
    $status = Invoke-Admin -Path '/admin/api/update'
    Add-Check -Name "$Label server runs $Expected" -Ok ($status.current_version -eq $Expected) -Detail "$($status.current_version)"
    $deadline = (Get-Date).AddSeconds(30)
    while (-not (Test-Port 8083) -and (Get-Date) -lt $deadline) { Start-Sleep -Seconds 1 }
    Add-Check -Name "$Label Claude Desktop port 8083 is open" -Ok (Test-Port 8083)
    $models = $null
    # A published version answers 503 for 30 seconds while it still retries the
    # configured provider, which is deliberately unreachable here.
    $deadline = (Get-Date).AddMinutes(3)
    while (-not $models -and (Get-Date) -lt $deadline) {
        try { $models = Invoke-RestMethod -UseBasicParsing -Uri 'http://127.0.0.1:8083/v1/models' -TimeoutSec 60 } catch { Write-Step "8083 models: $($_.Exception.Message)"; Start-Sleep -Seconds 3 }
    }
    $listed = $models -and $models.PSObject.Properties['data']
    Add-Check -Name "$Label port 8083 serves the model list" -Ok ([bool]$listed) -Detail "$(if ($listed) { @($models.data).Count } else { 'no answer' }) models"
    $names = @(Get-Process -Name 'fcc-*' -ErrorAction SilentlyContinue | ForEach-Object { "$($_.ProcessName):$($_.Id)" }) -join ' '
    Write-Step "processes: $names"
}

function Install-Uv {
    Invoke-RestMethod -UseBasicParsing -Uri 'https://astral.sh/uv/install.ps1' -OutFile "$Area\uv-install.ps1"
    Invoke-Required -Name 'install-uv' -CommandLine "powershell.exe -NoProfile -ExecutionPolicy Bypass -File $Area\uv-install.ps1"
    Update-PathFromRegistry
    Invoke-Required -Name 'uv-version' -CommandLine 'uv --version'
    Write-Step "$((Get-Content -LiteralPath "$Out\uv-version.txt" -Raw).Trim()) at $((Get-Command uv).Source)"
}

function Expand-Source {
    # A GitHub archive, extracted: returns the source folder in it. ZipFile, as FCC's
    # installer and guardian extract it: Expand-Archive is slow over ~1,300 files.
    param([string]$Url, [string]$Name)
    Invoke-WebRequest -UseBasicParsing -Uri $Url -OutFile "$Area\$Name.zip"
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [IO.Compression.ZipFile]::ExtractToDirectory("$Area\$Name.zip", "$Area\$Name")
    return (Get-ChildItem -LiteralPath "$Area\$Name" -Directory | Select-Object -First 1).FullName
}

function Install-Pinned {
    # As FCC's installer does: every dependency at the version in the source's uv.lock.
    # Unpinned, uv takes the newest of each, and a dependency released since the
    # source was tested can break it before the update under test even starts.
    param([string]$Source, [string]$PythonSpec, [string]$Name)
    $lock = "$Area\$Name-lock.txt"
    $constraints = "$Area\$Name-constraints.txt"
    Invoke-Required -Name "$Name-export" -CommandLine "uv export --project $Source --frozen --no-default-groups --all-extras --no-emit-project --no-hashes --format requirements.txt --color never --quiet --output-file $lock"
    $pins = @([IO.File]::ReadAllLines($lock) | ForEach-Object { $_ -replace '^([A-Za-z0-9][A-Za-z0-9._-]*==[^+;\s]+)\+[^;\s]+', '$1' })
    [IO.File]::WriteAllLines($constraints, [string[]]$pins, (New-Object Text.UTF8Encoding $false))
    Invoke-Required -Name $Name -CommandLine "uv tool install --python $PythonSpec --constraints $constraints --no-sources free-claude-code@$($Source.Replace('\', '/'))"
}

function Set-ProjectVersion {
    # The first "version =" line of pyproject.toml is [project]'s.
    param([string]$Source, [string]$Version, [string]$Expected = '')
    $file = Join-Path $Source 'pyproject.toml'
    $text = [IO.File]::ReadAllText($file)
    $line = [regex]::Match($text, '(?m)^version = "([^"]*)"')
    if (-not $line.Success) { throw "$file has no version." }
    if ($Expected -and $line.Groups[1].Value -ne $Expected) { throw "The archive is $($line.Groups[1].Value), not $Expected." }
    $text = $text.Substring(0, $line.Index) + "version = `"$Version`"" + $text.Substring($line.Index + $line.Length)
    [IO.File]::WriteAllText($file, $text, (New-Object Text.UTF8Encoding $false))
}

function Install-OldBuild {
    # The branch under test, only with a lower version number.
    $source = Expand-Source -Url "https://github.com/$Repo/archive/refs/heads/$Branch.zip" -Name 'old'
    Set-ProjectVersion -Source $source -Version $OldVersion -Expected $Target
    Install-Pinned -Source $source -PythonSpec $Python -Name 'install-old'
    Confirm-Version -Label 'before' -Expected $OldVersion
}

function Install-Published {
    $archive = "https://github.com/$PublishedRepo/archive/$PublishedRef.zip"
    $source = Expand-Source -Url $archive -Name 'published'
    if (-not $PublishedAs) {
        Write-Step "installing $PublishedRef, $PublishedVersion"
    } else {
        # The branch has no newer version: what is installed gets a lower one.
        Write-Step "installing $PublishedRef as $PublishedAs"
        Set-ProjectVersion -Source $source -Version $PublishedAs
    }
    Install-Pinned -Source $source -PythonSpec $PublishedPython -Name 'install-published'
    Confirm-Version -Label 'published' -Expected $PublishedVersion
}

function Show-Interpreters {
    param([string]$When)
    [void](Invoke-Tool -Name "pythons-$When" -CommandLine 'uv python list --only-installed')
    Get-Content -LiteralPath "$Out\pythons-$When.txt" | ForEach-Object { Write-Step "  python ($When): $_" }
}

function Confirm-Updated {
    param([string]$Label = 'after')
    Confirm-Version -Label $Label -Expected $Target
    Confirm-Running -Label $Label -Expected $Target
    if (Test-Port 8082) {
        $checked = Invoke-Admin -Path '/admin/api/update/check' -Method Post -TimeoutSec 90
        Add-Check -Name 'no further update is offered' -Ok (-not $checked.update_available) -Detail "latest $($checked.latest_version) $($checked.check_error)"
        Confirm-Requests
    }
}

function Confirm-Requests {
    # Real requests through the server that was just updated.
    if (-not (Test-Port $ProviderPort)) {
        $info = New-Object Diagnostics.ProcessStartInfo
        $info.FileName = (Get-Command uv).Source
        $info.Arguments = "run --no-project --python $Python `"$Here\probe.py`" serve $ProviderPort"
        $info.UseShellExecute = $false
        $info.CreateNoWindow = $true
        $info.WorkingDirectory = $Home_
        [void][Diagnostics.Process]::Start($info)
        $deadline = (Get-Date).AddSeconds(90)
        while (-not (Test-Port $ProviderPort) -and (Get-Date) -lt $deadline) { Start-Sleep -Seconds 1 }
    }
    $code = Invoke-Tool -Name 'probe' -CommandLine "uv run --no-project --python $Python `"$Here\probe.py`" check 8082 8083"
    $lines = @(Get-Content -LiteralPath "$Out\probe.txt" -Encoding UTF8)
    $lines | ForEach-Object { Write-Step "  $_" }
    Add-Check -Name 'real requests work' -Ok ($code -eq 0) -Detail "$(@($lines | Where-Object { $_ -like 'PASS*' }).Count) checks"
}

function Wait-Offer {
    # GitHub's raw cache may still serve an older pyproject.toml for a while.
    $checked = $null
    for ($attempt = 0; $attempt -lt 36; $attempt++) {
        try { $checked = Invoke-Admin -Path '/admin/api/update/check' -Method Post -TimeoutSec 90 } catch { Write-Step "check: $($_.Exception.Message)" }
        if ($checked -and $checked.update_available -and $checked.latest_version -eq $Target) { break }
        Write-Step "not offered yet: latest $($checked.latest_version) $($checked.check_error)"
        Start-Sleep -Seconds 10
    }
    $offered = [bool]($checked -and $checked.update_available -and $checked.latest_version -eq $Target)
    Add-Check -Name "check offers $Target" -Ok $offered -Detail "latest $($checked.latest_version) $($checked.check_error)"
    return $offered
}

function Invoke-ManualUpdate {
    if (-not (Wait-Offer)) { return }
    $applied = Invoke-Admin -Path '/admin/api/update/apply' -Method Post -TimeoutSec 90
    Add-Check -Name 'apply schedules the update' -Ok ([bool]$applied.scheduled) -Detail "$($applied.message)"
    $state = Wait-Update
    Add-Check -Name 'update finished' -Ok ($state.stage -eq 'done') -Detail "$($state.error)"
    if ($state.stage -eq 'done') {
        Confirm-Updated
        Add-Check -Name 'fcc-server was started again' -Ok ([bool](Get-Process -Name 'fcc-server' -ErrorAction SilentlyContinue))
    }
}

function Show-File {
    param([string]$Path, [int]$Last = 25)
    if (-not (Test-Path -LiteralPath $Path)) { return }
    Write-Host "::group::$(Split-Path -Leaf $Path) (last $Last lines)"
    Get-Content -LiteralPath $Path -Encoding UTF8 -Tail $Last | ForEach-Object { Write-Host $(if ($_.Length -gt 300) { $_.Substring(0, 300) } else { $_ }) }
    Write-Host '::endgroup::'
}

try {
    Write-Step "scenario $Scenario, $Repo $Branch ($Target), profile $Home_"
    if ($isPublished) { Write-Step "published: $PublishedRepo $PublishedRef as $PublishedVersion, $PublishedPython" }
    foreach ($tool in 'uv', 'git', 'node', 'npm', 'bash', 'sh', 'python', 'py', 'pwsh', 'codex', 'claude') {
        $command = Get-Command $tool -ErrorAction SilentlyContinue | Select-Object -First 1
        Write-Step "  ${tool}: $(if ($command) { $command.Source } else { 'none' })"
        if ($tool -in 'uv', 'git', 'node' -and $command) { Add-Check -Name "no $tool on a fresh machine" -Ok $false -Detail $command.Source }
    }
    if ((Test-Port 8082) -or (Test-Port 8083)) { throw 'Port 8082 or 8083 is already in use.' }
    Install-Uv
    Show-Interpreters -When 'at first'
    $interpreters = @(Get-Content -LiteralPath "$Out\pythons-at first.txt" | Where-Object { $_ -match '^\s*(cpython|pypy|graalpy)-' })
    Add-Check -Name 'no Python on a fresh machine' -Ok ($interpreters.Count -eq 0) -Detail "$interpreters"

    switch ($Scenario) {
        { $_ -in 'auto', 'desktop-auto' } {
            $program = if ($Scenario -eq 'auto') { 'fcc-server' } else { 'fcc-desktop' }
            Set-FccConfig -Auto $true
            Install-OldBuild
            Start-Fcc -Name $program
            Confirm-Running -Label 'before' -Expected $OldVersion
            $state = Wait-Update
            Add-Check -Name 'automatic update finished' -Ok ($state.stage -eq 'done') -Detail "$($state.error)"
            if ($state.stage -eq 'done') {
                Confirm-Updated
                Add-Check -Name "$program was started again" -Ok ([bool](Get-Process -Name $program -ErrorAction SilentlyContinue))
            }
        }
        'server-manual' {
            Set-FccConfig -Auto $false
            Install-OldBuild
            Start-Fcc -Name 'fcc-server'
            Confirm-Running -Label 'before' -Expected $OldVersion
            Invoke-ManualUpdate
            Show-Interpreters -When 'at the end'
        }
        'cli' {
            Set-FccConfig -Auto $false
            Install-OldBuild
            $code = Invoke-Tool -Name 'fcc-update' -CommandLine "`"$Bin\fcc-update.cmd`""
            Add-Check -Name 'fcc-update exits 0' -Ok ($code -eq 0) -Detail "exit $code"
            Confirm-Version -Label 'after' -Expected $Target
            $again = Invoke-Tool -Name 'fcc-update-again' -CommandLine "`"$Bin\fcc-update.cmd`""
            Add-Check -Name 'a second fcc-update has nothing to do' -Ok ($again -eq 0) -Detail (Get-Content -LiteralPath "$Out\fcc-update-again.txt" -Raw)
            Start-Fcc -Name 'fcc-server'
            Confirm-Updated -Label 'started'
        }
        'published' {
            Set-FccConfig -Auto $false
            Install-Published
            Start-Fcc -Name 'fcc-server'
            Confirm-Running -Label 'published' -Expected $PublishedVersion
            Invoke-ManualUpdate
        }
    }
    $failed = @($Result.checks | Where-Object { -not $_.ok })
    $Result.ok = ($failed.Count -eq 0)
    if ($failed.Count) { $Result.error = 'failed checks: ' + (($failed | ForEach-Object { $_.name }) -join '; ') }
} catch {
    $Result.error = "$($_.Exception.Message)"
    Write-Step "ERROR $($_.Exception.Message) $($_.ScriptStackTrace -replace '\s+', ' ')"
}

foreach ($pair in @(@((Join-Path $Fcc 'update'), 'fcc-update-state'), @($WorkDir, 'fcc-update-work'), @((Join-Path $Fcc 'logs'), 'fcc-logs'))) {
    if (Test-Path -LiteralPath $pair[0]) {
        $copy = Join-Path $Out $pair[1]
        New-Item -ItemType Directory -Force -Path $copy | Out-Null
        # Logs only, not the extracted source tree.
        Get-ChildItem -LiteralPath $pair[0] -File -ErrorAction SilentlyContinue | Where-Object { $_.Length -lt 20MB } |
            Copy-Item -Destination $copy -Force -ErrorAction SilentlyContinue
    }
}
[IO.File]::WriteAllText("$Out\result.json", ($Result | ConvertTo-Json -Depth 6), (New-Object Text.UTF8Encoding $false))
if ($Result.ok) { Show-File -Path "$WorkDir\guardian.log" } else {
    foreach ($file in "$Out\install-uv.txt", "$Out\install-old-export.txt", "$Out\install-old.txt",
        "$Out\install-published-export.txt", "$Out\install-published.txt", "$Out\fcc-update.txt",
        "$WorkDir\guardian.log", "$WorkDir\install.err", "$WorkDir\pytest.err", "$WorkDir\export.err", "$WorkDir\check.out", "$WorkDir\check.err") { Show-File -Path $file }
    Get-ChildItem -LiteralPath (Join-Path $Fcc 'logs') -File -ErrorAction SilentlyContinue | ForEach-Object { Show-File -Path $_.FullName -Last 40 }
    if (Test-Path -LiteralPath "$WorkDir\pytest.out") {
        Show-File -Path "$WorkDir\pytest.out" -Last 200
        Write-Host '::group::failed tests'
        Select-String -LiteralPath "$WorkDir\pytest.out" -Pattern '^(FAILED|ERROR) ' | Select-Object -First 80 | ForEach-Object { Write-Host $_.Line }
        Write-Host '::endgroup::'
    }
}
if (Test-Path -LiteralPath "$WorkDir\pytest.out") {
    Select-String -LiteralPath "$WorkDir\pytest.out" -Pattern '\d+ passed|\d+ failed|no tests ran' | Select-Object -Last 1 | ForEach-Object { Write-Host "gate: $($_.Line)" }
}
Get-Process -Name 'fcc-*', 'python', 'pythonw' -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Write-Host "===== $Scenario ====="
Get-Content -LiteralPath "$Out\run.log" -Encoding UTF8 | Where-Object { $_ -match ' (PASS|FAIL|ERROR) |guardian stage' } | ForEach-Object { Write-Host $_ }
Write-Host "RESULT $Scenario $(if ($Result.ok) { 'PASS' } else { 'FAIL' }) $($Result.error)"
exit $(if ($Result.ok) { 0 } else { 1 })
