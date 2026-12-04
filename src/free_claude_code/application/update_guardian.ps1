#Requires -Version 5.1
<#
    Detached FCC update guardian (Windows).

    Spawned by the Admin "Update" flow (free_claude_code.application.updater).
    It waits for the old server process to exit, asserts that no FCC process
    is running (like scripts/install.ps1 Assert-NoFccProcessesRunning),
    downloads the configured GitHub archive, pins its dependencies to the
    archive's uv.lock, checks that the new version installs and imports its
    server (update_startup_check.py; the test suite runs in CI, not here),
    installs with `uv tool install --force`, and relaunches the original
    command. The new version keeps the extras installed now (-Extras) and
    their PyTorch build (-TorchBackend), or the CPU build of PyTorch when it
    does not start with that one. Progress is written to -ProgressFile as JSON
    consumed by the Admin UI (the server never writes that file; only the
    guardian does).
#>
param(
    [Parameter(Mandatory = $true)][int]$WaitPid,
    [Parameter(Mandatory = $true)][string]$ArchiveUrl,
    [Parameter(Mandatory = $true)][string]$TargetVersion,
    [Parameter(Mandatory = $true)][string]$WorkDir,
    [Parameter(Mandatory = $true)][string]$ProgressFile,
    [Parameter(Mandatory = $true)][string]$RelaunchB64,
    [Parameter(Mandatory = $true)][string]$PythonSpec,
    [Parameter(Mandatory = $true)][string]$Cwd,
    # Comma-separated, as in free-claude-code[voice-local].
    [string]$Extras = "",
    # As uv's --torch-backend names it: cpu, cu130.
    [string]$TorchBackend = "",
    [int]$CheckTimeoutSeconds = 900,
    [int]$WaitPidTimeoutSeconds = 120
)

$ErrorActionPreference = "Stop"

# Mirrors scripts/install.ps1 $FccCommands (retired entry points included),
# except fcc-update: the command-line updater runs this guardian itself.
$FccCommands = @(
    "fcc-desktop", "fcc-server", "fcc-claude", "fcc-codex", "fcc-pi",
    "fcc-opencode", "fcc-cline", "fcc-hermes", "fcc-dsh", "fcc-grok",
    "fcc-muse", "fcc-aider", "fcc-agy", "fcc-doctor", "fcc-init",
    "free-claude-code"
)

$script:ProgressState = @{ target_version = $TargetVersion }

function Update-ProgressFile {
    param(
        [string]$Stage,
        [string]$Message = "",
        [string]$Failure = "",
        [switch]$Done
    )
    $script:ProgressState["stage"] = $Stage
    $script:ProgressState["message"] = $Message
    if ($Failure) { $script:ProgressState["error"] = $Failure }
    $now = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()
    $script:ProgressState["updated_ts"] = $now
    if ($Done) { $script:ProgressState["done_ts"] = $now }
    $json = ConvertTo-Json -InputObject $script:ProgressState -Compress
    [System.IO.File]::WriteAllText(
        $ProgressFile,
        $json,
        (New-Object System.Text.UTF8Encoding($false))
    )
    Write-Output ("[guardian] {0}: {1} {2}" -f $Stage, $Message, $Failure)
}

function ConvertTo-NativeArgument {
    # A command line is one string, so a value holding a space (a profile path)
    # must carry its own quotes.
    param([string]$Value)
    if ($Value -and $Value -notmatch '[\s"]') { return $Value }
    # Backslashes are literal unless a quote follows; then each one is doubled.
    $escaped = $Value -replace '(\\*)"', '$1$1\"' -replace '(\\+)$', '$1$1'
    return '"' + $escaped + '"'
}

function Start-Relaunch {
    try {
        $text = [System.Text.Encoding]::UTF8.GetString(
            [System.Convert]::FromBase64String($RelaunchB64)
        )
        $argv = @($text -split "`n")
        $exe = $argv[0]
        if (-not $exe) { return }
        $rest = @()
        if ($argv.Count -gt 1) {
            $rest = @($argv[1..($argv.Count - 1)] | ForEach-Object { ConvertTo-NativeArgument $_ })
        }
        if ($rest.Count -gt 0) {
            Start-Process -FilePath $exe -ArgumentList $rest -WorkingDirectory $Cwd |
                Out-Null
        } else {
            Start-Process -FilePath $exe -WorkingDirectory $Cwd | Out-Null
        }
        Write-Output "[guardian] relaunched: $exe"
    } catch {
        Write-Output "[guardian] relaunch failed: $($_.Exception.Message)"
    }
}

function Stop-ProcessTree {
    # Killing uv.exe alone leaves the Python it started running, still using the
    # update folder: end the whole tree.
    param([System.Diagnostics.Process]$Process)
    # taskkill reports on stderr a process of the tree that ended meanwhile, and
    # Windows PowerShell would make that an error that stops the guardian.
    $ErrorActionPreference = "Continue"
    try {
        & (Join-Path $env:SystemRoot "System32\taskkill.exe") /PID $Process.Id /T /F *> $null
    } catch { }
    # Without taskkill, at least the process itself ends.
    try { $Process.Kill() } catch { }
}

function Invoke-LoggedProcess {
    param(
        [string]$FilePath,
        [string[]]$ProcessArguments,
        [string]$OutFile,
        [string]$ErrFile,
        [int]$TimeoutSeconds = 0,
        [string]$WorkingDirectory = ""
    )
    # Not Start-Process: it finds the process again by its number, and the exit
    # code of one that has ended by then is lost.
    $info = New-Object System.Diagnostics.ProcessStartInfo
    $info.FileName = $FilePath
    $info.Arguments = @($ProcessArguments | ForEach-Object { ConvertTo-NativeArgument $_ }) -join " "
    $info.WorkingDirectory = $(if ($WorkingDirectory) { $WorkingDirectory } else { (Get-Location).Path })
    $info.UseShellExecute = $false
    $info.RedirectStandardOutput = $true
    $info.RedirectStandardError = $true
    $logs = @($OutFile, $ErrFile | ForEach-Object {
        New-Object System.IO.FileStream($_, [IO.FileMode]::Create, [IO.FileAccess]::Write, [IO.FileShare]::ReadWrite, 1)
    })
    try {
        $proc = [System.Diagnostics.Process]::Start($info)
        $copies = [System.Threading.Tasks.Task[]]@(
            $proc.StandardOutput.BaseStream.CopyToAsync($logs[0]),
            $proc.StandardError.BaseStream.CopyToAsync($logs[1])
        )
        $deadline = (Get-Date).AddSeconds($TimeoutSeconds)
        $timedOut = $false
        while (-not $timedOut -and -not $proc.WaitForExit(1000)) {
            $timedOut = $TimeoutSeconds -gt 0 -and (Get-Date) -gt $deadline
        }
        if ($timedOut) {
            Stop-ProcessTree $proc
            $null = $proc.WaitForExit(5000)
        }
        # Something the process left behind may hold its output open for good.
        try { $null = [System.Threading.Tasks.Task]::WaitAll($copies, 5000) } catch { }
        if ($timedOut) { return -99 }
        return $proc.ExitCode
    } finally {
        foreach ($log in $logs) { $log.Dispose() }
    }
}

try {
    Update-ProgressFile -Stage "scheduled" -Message "Waiting for the FCC server to stop..."

    $waitDeadline = (Get-Date).AddSeconds($WaitPidTimeoutSeconds)
    while (Get-Process -Id $WaitPid -ErrorAction SilentlyContinue) {
        if ((Get-Date) -gt $waitDeadline) {
            Update-ProgressFile -Stage "error" -Failure (
                "The previous FCC process (PID $WaitPid) did not exit within " +
                "$WaitPidTimeoutSeconds seconds. Nothing was installed."
            )
            # The old server is still the live process: do not relaunch.
            exit 1
        }
        Start-Sleep -Milliseconds 500
    }

    $others = @()
    foreach ($name in $FccCommands) {
        $others += @(Get-Process -Name $name -ErrorAction SilentlyContinue)
    }
    if ($others.Count -gt 0) {
        $list = ($others | ForEach-Object { "$($_.ProcessName) (PID $($_.Id))" }) -join ", "
        Update-ProgressFile -Stage "error" -Failure (
            "FCC processes are still running ($list). Stop them and retry the update."
        )
        Start-Relaunch
        exit 1
    }

    $uvCommand = Get-Command uv -ErrorAction SilentlyContinue
    if (-not $uvCommand) {
        Update-ProgressFile -Stage "error" -Failure (
            "uv was not found on PATH. Install uv or update with scripts/install.ps1."
        )
        Start-Relaunch
        exit 1
    }
    $uv = $uvCommand.Source

    Update-ProgressFile -Stage "downloading" -Message "Downloading $ArchiveUrl"
    $zipPath = Join-Path $WorkDir "source.zip"
    $extractRoot = Join-Path $WorkDir "source"
    if (Test-Path $zipPath) { Remove-Item $zipPath -Force }
    if (Test-Path $extractRoot) { Remove-Item $extractRoot -Recurse -Force }
    New-Item -ItemType Directory -Path $extractRoot | Out-Null
    try {
        [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
    } catch { }
    Invoke-WebRequest -UseBasicParsing -Uri $ArchiveUrl -OutFile $zipPath
    # Not Expand-Archive: FCC started from PowerShell 7 hands down its module
    # path, and the Expand-Archive found there fails in Windows PowerShell.
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [System.IO.Compression.ZipFile]::ExtractToDirectory($zipPath, $extractRoot)
    $srcDir = Get-ChildItem -LiteralPath $extractRoot -Directory | Select-Object -First 1
    if (-not $srcDir) {
        throw "The update archive did not contain a source directory."
    }

    Update-ProgressFile -Stage "checking" -Message "Checking that the new version installs and starts..."
    # uv installs a tool with only the extras that its command names.
    $package = if ($Extras) { "free-claude-code[$Extras]" } else { "free-claude-code" }
    $spec = "$package@$($srcDir.FullName.Replace('\', '/'))"
    # Dependencies come from where the installers take them (PyPI, and for
    # PyTorch the index of -TorchBackend), not from the [tool.uv.sources] of the
    # archive: its PyTorch index (CUDA 13.0) has no macOS wheels, and it would
    # replace the PyTorch build installed now.
    $sourceOptions = @("--no-sources")
    if ($TorchBackend) { $sourceOptions += @("--torch-backend", $TorchBackend) }
    # Pin every dependency to the version in the new version's uv.lock, which
    # CI tested: left to resolve, uv takes the newest of each. Read as it is,
    # so that a mirror set for uv cannot make it look out of date; the check
    # below refuses a lock that leaves something unpinned. A lock that is
    # missing or unreadable, or needs a newer uv, stops the update here.
    $lock = Join-Path $WorkDir "lock.txt"
    $constraints = Join-Path $WorkDir "constraints.txt"
    $exportErr = Join-Path $WorkDir "export.err"
    $exportExit = Invoke-LoggedProcess -FilePath $uv -ProcessArguments @(
        "export", "--project", $srcDir.FullName, "--frozen", "--no-default-groups",
        "--all-extras", "--no-emit-project", "--no-hashes", "--format", "requirements.txt",
        "--color", "never", "--output-file", $lock
    ) -OutFile (Join-Path $WorkDir "export.out") -ErrFile $exportErr
    if ($exportExit -ne 0) {
        $reason = [System.IO.File]::ReadAllLines($exportErr, [System.Text.Encoding]::UTF8) |
            Where-Object { $_.StartsWith("error: ", [System.StringComparison]::Ordinal) } |
            Select-Object -First 1
        $ending = if ($reason) { ". uv says: " + $reason.Substring(7) } else { "; see $exportErr" }
        Update-ProgressFile -Stage "error" -Failure (
            "The new version's uv.lock could not be used (uv export exit $exportExit). " +
            "Nothing was installed$ending"
        )
        Start-Relaunch
        exit 1
    }
    # The PyTorch build comes from the options above, not from the lock: each
    # pin keeps its version without its local label (torch==2.14.1+cu130 becomes
    # torch==2.14.1, which every build of 2.14.1 meets).
    $pins = @([System.IO.File]::ReadAllLines($lock, [System.Text.Encoding]::UTF8) |
        ForEach-Object { $_ -replace '^([A-Za-z0-9][A-Za-z0-9._-]*==[^+;\s]+)\+[^;\s]+', '$1' })
    [System.IO.File]::WriteAllLines($constraints, [string[]]$pins, (New-Object System.Text.UTF8Encoding($false)))
    # A throwaway environment that uv builds as it builds the installed one:
    # the new version has to import its server there before it replaces this
    # one. Name the interpreter that the install below uses: left to choose,
    # uv takes a native one on Arm64 machines, and some dependencies have no
    # wheels for it.
    $checkCommand = @(
        "tool", "run", "--isolated", "--refresh-package", "free-claude-code",
        "--python", $PythonSpec, "--constraints", $constraints
    )
    $checkProgram = @(
        "--from", $spec, "python", (Join-Path $WorkDir "update_startup_check.py"), $constraints
    )
    $checkExit = Invoke-LoggedProcess -FilePath $uv -ProcessArguments (
        $checkCommand + $sourceOptions + $checkProgram
    ) -OutFile (Join-Path $WorkDir "check.out") -ErrFile (Join-Path $WorkDir "check.err") -TimeoutSeconds $CheckTimeoutSeconds
    # Local voice keeps working with the CPU build of PyTorch, which needs
    # nothing beyond what every build needs: a build that the new uv.lock cannot
    # use gives way to it. uv then finds no versions that the pins allow (the
    # build lacks the pinned PyTorch, or needs its CUDA libraries at other
    # versions), or the check finds what the pins lack. Not after another
    # failure, such as a download: the CPU build would take the GPU away for
    # nothing. Nor after a check that ran out of time: another could take as
    # long again.
    $checkErr = Join-Path $WorkDir "check.err"
    $unusable = $checkExit -ne 0 -and $checkExit -ne -99 -and (Test-Path -LiteralPath $checkErr) -and [bool](
        Select-String -LiteralPath $checkErr -SimpleMatch -Quiet -Pattern @(
            "No solution found when resolving", "Not pinned by the new version's uv.lock"
        )
    )
    $fellBack = $unusable -and $Extras -and $TorchBackend -ne "cpu"
    if ($fellBack) {
        $keptBuild = if ($TorchBackend) { "the $TorchBackend build of PyTorch" } else { "PyTorch from PyPI" }
        $keptExit = $checkExit
        Update-ProgressFile -Stage "checking" -Message (
            "The new version's startup check failed with $keptBuild; checking with the CPU build..."
        )
        $sourceOptions = @("--no-sources", "--torch-backend", "cpu")
        $checkExit = Invoke-LoggedProcess -FilePath $uv -ProcessArguments (
            $checkCommand + $sourceOptions + $checkProgram
        ) -OutFile (Join-Path $WorkDir "check-cpu.out") -ErrFile (Join-Path $WorkDir "check-cpu.err") -TimeoutSeconds $CheckTimeoutSeconds
    }
    if ($checkExit -ne 0) {
        $reason = if ($checkExit -eq -99) {
            "timed out after $CheckTimeoutSeconds seconds"
        } else {
            "failed (exit $checkExit)"
        }
        $failure = if ($fellBack) {
            "The new version's startup check failed (exit $keptExit) with $keptBuild, " +
            "and $reason with the CPU build. Nothing was installed; " +
            "see $WorkDir\check.err and $WorkDir\check-cpu.err"
        } else {
            "The new version's startup check $reason. Nothing was installed; " +
            "see $WorkDir\check.err"
        }
        Update-ProgressFile -Stage "error" -Failure $failure
        Start-Relaunch
        exit 1
    }

    Update-ProgressFile -Stage "installing" -Message "Installing $package from the checked archive..."
    $installExit = Invoke-LoggedProcess -FilePath $uv -ProcessArguments (@(
        "tool", "install", "--force", "--refresh-package", "free-claude-code",
        "--python", $PythonSpec, "--constraints", $constraints
    ) + $sourceOptions + @($spec)) -OutFile (Join-Path $WorkDir "install.out") -ErrFile (Join-Path $WorkDir "install.err")
    if ($installExit -ne 0) {
        Update-ProgressFile -Stage "error" -Failure (
            "uv tool install failed (exit $installExit); the previous version is " +
            "still installed. See $WorkDir\install.err"
        )
        Start-Relaunch
        exit 1
    }

    # Success: drop the big artifacts (extracted tree + archive) but keep the
    # small check/install logs for post-mortem until the next apply wipes them.
    foreach ($leftover in @($extractRoot, $zipPath)) {
        if (Test-Path -LiteralPath $leftover) {
            Remove-Item -LiteralPath $leftover -Recurse -Force -ErrorAction SilentlyContinue
        }
    }

    $installed = "Installed version $TargetVersion"
    if ($fellBack) {
        $installed += " with the CPU build of PyTorch, since its startup check failed " +
            "with $keptBuild (see $WorkDir\check.err)"
        # What the Admin UI shows once FCC runs again: FCC is stopped while
        # its update runs.
        $script:ProgressState["note"] = (
            "Local voice now runs on the CPU: the last update installed the CPU build of " +
            "PyTorch, since the new version did not start with $keptBuild " +
            "(see $WorkDir\check.err). The README's Update section shows how to reinstall " +
            "FCC with another build."
        )
    }
    Update-ProgressFile -Stage "done" -Message "$installed. Relaunching..." -Done
    Start-Relaunch
    exit 0
} catch {
    Update-ProgressFile -Stage "error" -Failure (
        "Update failed: $($_.Exception.Message). The previous version is still installed."
    )
    Start-Relaunch
    exit 1
}
