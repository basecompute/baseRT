# Installation

BaseRT ships as a prebuilt bundle per platform: the engine library, the
`basert` CLI and the `basert-*` runtime tools. The server `basert serve` runs,
[Superfluid](https://github.com/basecompute/superfluid), is installed
separately and automatically (see [Superfluid](#superfluid-the-server)).

## Requirements

One of:

- **Apple Silicon (Metal).** An M1 or later Mac on macOS 15 or later.
- **NVIDIA (CUDA).** NVIDIA GB10 (DGX Spark): Linux on arm64 with the NVIDIA
  driver and the CUDA 13 runtime (cuBLAS).
- **AMD (ROCm).** Linux on x86-64 with one of these integrated GPUs:
  - Ryzen AI Max (Strix Halo, `gfx1151`): Radeon 8060S or 8050S.
  - Ryzen AI 300 or 400 (Strix Point and Gorgon Point, `gfx1150`): Radeon
    890M or 880M. The Radeon 860M and 840M are not supported.

  It needs Ubuntu 24.04 or newer, or another distribution with glibc 2.39 or
  later (such as Debian 13, current Fedora or Arch), and the ROCm 10 runtime
  from AMD's repository, installed in `/opt/rocm/core-10.0`. The kernel must
  be one AMD supports for these GPUs: on Ubuntu 24.04 the HWE kernel
  `6.17.0-19.19~24.04.2` or later or the OEM kernel `6.14.0-1018` or later,
  Ubuntu 26.04's own kernel, and Linux 6.18.4 or later elsewhere
  ([AMD's list](https://rocm.docs.amd.com/en/latest/reference/system-optimization/rdna3-5.html)).
- **AMD on Windows (from 0.6.0).** Windows 11 on x86-64 with a Strix Halo
  (Radeon 8060S or 8050S) or Strix Point (Radeon 890M or 880M) GPU, AMD's
  display driver (AMD Software: Adrenalin Edition); AMD's HIP SDK is not
  needed. See [Windows](#windows-from-060).

### ROCm on AMD

Add AMD's ROCm 10 repository, then install the runtime with the BLAS kernels
for your chip: `amdrocm-blas10.0-gfx1151` on Strix Halo,
`amdrocm-blas10.0-gfx1150` on Strix Point and Gorgon Point. AMD serves the
repository for Ubuntu 24.04 (`ubuntu2404`, as below) and 26.04 (`ubuntu2604`).

```sh
sudo curl -fsSL https://stable.repo.amd.com/rocm/gpg/packages.gpg -o /etc/apt/keyrings/amdrocm.asc
echo 'deb [arch=amd64 signed-by=/etc/apt/keyrings/amdrocm.asc] https://stable.repo.amd.com/rocm/core/packages/ubuntu2404 stable main' | sudo tee /etc/apt/sources.list.d/amdrocm.list
sudo apt update
sudo apt install amdrocm-blas10.0-gfx1151
sudo usermod -aG render "$USER"   # access to the GPU; log in again afterwards
```

The install script checks for the runtime, the BLAS kernels and access to
`/dev/kfd`, and prints the commands for your machine when something is
missing. It does not run `apt` itself.

### The NPU on AMD

From 0.5.3 the engine also uses the XDNA2 NPU of these machines beside the GPU
while it reads a prompt. This is optional: without any of the following the
engine prints one `[npu_ffn] the prefill stays on the GPU alone: ...` line when
it loads a model and runs on the GPU as before.

- **The NPU's kernel driver and firmware**, which make `/dev/accel/accel0`:
  the `amdxdna` driver (in Linux 6.14 and later; Ubuntu 26.04's kernel has it)
  and the `amdnpu` firmware from `linux-firmware`. The device belongs to the
  `render` group, like the GPU.
- **XRT, AMD's runtime for the NPU, with its NPU plugin.** On Ubuntu 26.04:
  `sudo apt install libxrt2 libxrt-npu2`.
- **An unlimited locked-memory limit**, because XRT locks a 64 MiB heap. Check
  with `ulimit -l`. For logins, put `* - memlock unlimited` in a file under
  `/etc/security/limits.d/` and log in again; for a systemd service, set
  `LimitMEMLOCK=infinity`. A session that does not pass through PAM keeps the
  limit of the service that started it.

On a machine with an NPU the install script checks these three and prints what
is missing, with the command or file for each. It changes none of them itself.

On Windows (from 0.6.0) the three above do not apply: the NPU needs AMD's NPU
driver and nothing else, the "NPU Compute Accelerator Device" in Device
Manager, which brings XRT with it.

## One-shot install (recommended)

```sh
curl -LsSf https://basecompute.co/install.sh | sh
```

The script picks the bundle for this machine (macOS arm64, Linux arm64 with
CUDA, or Linux x86-64 with ROCm), unpacks it under `~/.basert/versions/<v>/`,
links it into `~/.basert`, installs Superfluid, and adds `~/.basert` to your
`PATH`. Restart your shell afterward (or `export PATH="$HOME/.basert:$PATH"`),
then:

```sh
basert pull basecompute/Qwen3-0.6B
basert chat basecompute/Qwen3-0.6B
```

Running the script again installs the target release the same way, and does
nothing when you are already on it.

Overrides (set as environment variables before running):

| Variable | Purpose | Default |
| --- | --- | --- |
| `BASERT_INSTALL_DIR` | Install location | `~/.basert` |
| `BASERT_VERSION` | Specific release tag (e.g. `v0.5.1`) | latest |
| `BASERT_FORCE` | Set to `1` to reinstall even if already up to date | unset |
| `BASERT_NO_MODIFY_PATH` | Set to `1` to skip editing shell profiles | unset |

### Windows (from 0.6.0)

BaseRT runs on Windows 11 x86-64 with an AMD Strix Halo (Radeon 8060S, 8050S)
or Strix Point (Radeon 890M, 880M) GPU, through AMD's HIP runtime, which
AMD's display driver installs (AMD Software: Adrenalin Edition,
[amd.com/en/support](https://www.amd.com/en/support); it puts
`amdhip64_7.dll` in System32). That driver is all you install yourself: the
release carries the AMD maths libraries the engine uses (hipBLAS, hipBLASLt,
rocBLAS), so AMD's HIP SDK is not needed. In PowerShell (Windows PowerShell
5.1 or PowerShell 7), as yourself, not as an administrator:

```powershell
irm https://raw.githubusercontent.com/basecompute/baseRT/main/install.ps1 | iex
```

The script downloads the newest release with a Windows bundle, checks its
SHA-256 against the one the release publishes, unpacks it under
`%USERPROFILE%\.basert\versions\<v>\` and has its `basert` place it:
`versions\current` is a directory junction to the version in use (a link any
user may make), and that folder is what goes on your user `PATH`. It installs
Superfluid and says what the engine still needs (the display driver; AMD's
NPU driver is optional). A terminal opened afterwards finds `basert`.
`basert self update`, `self use` and the automatic updates work as below. A
program still running from a version (a chat, a server) keeps it: that
version is removed only once nothing uses it. Running the script again
installs the target release the same way, and does nothing when you are
already on it. The overrides are those above, set with `$env:NAME = 'value'`
before running (`BASERT_INSTALL_DIR` defaults to `%USERPROFILE%\.basert`, and
`BASERT_NO_MODIFY_PATH` leaves the user `PATH` as it is), and
`BASERT_RELEASES`: a release listing in GitHub's form, a URL or a file, read in
place of GitHub's (a mirror's; `basert self update` reads it too).

## Package managers

Each release is also published to these registries. PyPI and npm carry every
platform, Windows included (from 0.6.0); Homebrew is for macOS and Linux:

| Manager | Command | Installs |
| --- | --- | --- |
| Homebrew | `brew install basecompute/tap/basert` | CLI, engine, runtime tools |
| PyPI | `pip install basert` | CLI, engine, Python bindings (Python 3.9+) |
| npm | `npm install -g @basecompute/basert` | CLI, engine, Node.js bindings (Node 18+) |
| crates.io | `cargo install basert-cli` | CLI only (model hub and converter) |

Notes:

- `pip install basert` installs one wheel per platform; pip refuses it on a
  machine the engine cannot run on. `pipx install basert` and
  `uv tool install basert` work too.
- npm installs only the engine package for your platform as an optional
  dependency, so don't install with `--omit=optional`. In a project,
  `npm install @basecompute/basert` adds the Node.js bindings.
- `cargo install basert-cli` builds the CLI alone, without the engine or the
  runtime tools. Put a release bundle's directory on `PATH` and point
  `BASERT_LIB` at it (see [Environment variables](#environment-variables)).
- The Rust bindings (`baseRT`, `baseRT-sys` on crates.io) link the engine
  that Homebrew or the install script installed, or the one `BASERT_LIB_DIR`
  names. See [Bindings](../bindings/index.md).

## Updating

From 0.5.5, basert updates itself. Once a day, a command run in a terminal
looks for a newer release, in a process of its own so that the command does
not wait on it. A release is taken as soon as it is out, and only when a
Superfluid release that is out serves its engine (or once both have been out
the [wait](#the-wait), when one is set). The next command updates to it.

An install the script made updates in the foreground, with a progress bar for
the engine and for Superfluid, then runs the command on the new release:

```text
Updating basert 0.5.4 → 0.5.5 · release notes: https://github.com/basecompute/baseRT/releases/tag/v0.5.5
  basert 0.5.5       [==============================]  41.2 MiB / 41.2 MiB  …
  superfluid v0.2.2  [==============================]  18.0 MiB / 18.0 MiB  …
basert 0.5.5 is in use · `basert self use 0.5.4` goes back · `basert self auto-update off` turns automatic updates off
```

When it cannot update (offline, another `basert self` command under way, a
download or check that fails, Ctrl-C), it prints
`couldn't update basert to 0.5.5: …; staying on 0.5.4`, runs the command on
the version in use, and tries again after the next day's look. A server
already running keeps the engine it started with; starting it again uses the
new one.

Each release is unpacked beside the current one, checked (its SHA-256, and
that its launcher runs and is that version), and made current in one step, so
the CLI, the runtime tools and the engine always change together. The version
it replaces is kept for going back.

### Superfluid follows the engine

An update brings the Superfluid `basert serve` runs to the newest release
that serves the new engine; when none serves it yet, basert stays where it
is. When basert is not updated first (it is the newest, it is a package
manager's to update, or you went back to an older one), a newer Superfluid
that serves its engine comes by itself the same way, in the foreground. That
includes the Superfluid in basert's data directory for a Homebrew, npm, pip,
pipx, uv or cargo install:

```text
Updating superfluid v0.2.1 → v0.2.2 · release notes: https://github.com/basecompute/superfluid/releases/tag/v0.2.2
  superfluid v0.2.2  [==============================]  18.0 MiB / 18.0 MiB  …
superfluid v0.2.2 is in use · `basert superfluid install v0.2.1` goes back · `basert self auto-update off` turns automatic updates off
```

A Superfluid a server runs from is never replaced: it stays until no server
uses it, and the next command after that updates it. A Superfluid in a
`BASERT_SUPERFLUID_DIR` that basert did not install does not come forward by
itself; an update of basert still brings it to the newest release that serves
the new engine, as `basert self update` does, unless its directory holds more
than Superfluid.

### A package manager's install

- **Homebrew, a global npm, pipx, uv or cargo.** When the install is yours
  (no root needed to change it) and (except for cargo) no server runs on its
  engine, basert runs that manager's update in the background once the
  command is done, once per release and pinned to that release (the newest
  one out, by the [wait](#the-wait)), and prints
  one line:
  `Updating basert 0.5.4 → 0.5.5 with Homebrew in the background (log: …)`.
  While a server runs on its engine, it gets the line below instead (except
  cargo, which replaces only the launcher and runs anyway).
  The commands are `brew upgrade basert` (only when the formula is that
  release), `npm install --global @basecompute/basert@<version>`,
  `pipx install --force basert==<version>`,
  `uv tool install basert==<version>` and
  `cargo install basert-cli --version <version>` (a build from source, a few
  minutes). Their output goes to `auto-update.log` in basert's state
  directory (`serve/` beside the model cache, or `BASERT_STATE_DIR`).
- **pip, a project's npm dependency, an install another user owns or this
  one cannot write, or a pinned Homebrew formula** is not basert's to change.
  Once a day a line names the command that updates it, with the release
  notes. For pip that is `pip install --upgrade basert` (as
  `python -m pip install --upgrade basert` with that environment's python);
  basert never runs it, since the environment may be a project's, pinned by a
  lock file, or the system's.

### Turning automatic updates off

Each of these updates, and each line naming a command, links the release
notes and, while automatic updates are on, says how to turn them off. These
switches do:

| Switch | What it turns off | For |
| --- | --- | --- |
| `basert self auto-update off` | updates; the once-a-day line saying a newer release is out stays | every command, from now on (`on` turns them back on; with no argument it says which, why when off, and the wait) |
| `BASERT_NO_UPDATE=1` (or `BASERT_NO_UPDATE_CHECK=1`) | the daily look, updates and the line | a shell, a service, a script |
| `--no-update` on any command | the daily look, updates and the line | that one run |

These mean what `superfluid self auto-update off`, `SUPERFLUID_NO_UPDATE=1`
and Superfluid's `--no-update` mean. `basert self auto-update off` writes
`"autoUpdate": false` to `settings.json` in basert's config directory
(`~/Library/Application Support/baseRT` on macOS, `~/.config/baseRT` on
Linux, `%APPDATA%\baseRT` on Windows; `BASERT_CONFIG_DIR` instead).

Nothing updates without a terminal on stderr (an app such as Superfluid
Desktop, a service), with `CI` set, as root (`sudo basert …`), or for a
command that only tells something (`basert self …`, `--help`, `--version`,
`list`, `inspect`, `verify`, `superfluid`, anything with `--json`).

### The wait

By default a release is taken as soon as it is out. To let a release be out a
while first, so that early reports land before it reaches this machine:

```sh
basert self auto-update wait 3   # automatic updates wait 3 days after a release
basert self auto-update wait 0   # automatic updates install a release as soon as it is out
basert self auto-update          # automatic updates: on · a release installs once it has been out 3 days
```

The wait is `updateWaitDays` in the same `settings.json`, a whole number of
days from 0 to 365, counted from a release's publication. Automatic updates,
a package manager's update in the background (and the release it is pinned
to), basert's own Superfluid and the line saying a newer release is out all go
by it, and a basert release counts as out only once a Superfluid release that
serves its engine has been out as long. `BASERT_UPDATE_WAIT_DAYS=<days>` sets
the wait for a shell or a service instead (a value that is not such a number
is ignored, and the setting is used), and `basert self auto-update` says so:
`automatic updates: on · a release installs once it has been out 7 days (BASERT_UPDATE_WAIT_DAYS is set)`.

A `settings.json` that cannot be read, whose `autoUpdate` is neither `true`
nor `false`, or whose `updateWaitDays` is not a whole number from 0 to 365,
leaves automatic updates off, and `basert self auto-update` says why (a newer
release is still announced, after the wait when the wait can be read, else as
soon as it is out). `basert self auto-update wait
<days>` mends the wait; a file that is not JSON is never written over.

### By hand, and going back

```sh
basert self check            # is a newer release out? (and what an automatic update takes)
basert self update           # install the newest now, with the Superfluid it needs
basert self update --dry-run # say what would change, change nothing
basert self update --version 0.5.4   # go to a specific release, older ones too
```

`basert self update` goes to the newest release at once, whatever the wait;
`basert self check` names it and, when the wait holds it back, what an
automatic update takes instead. For an install the script made, releases sit
side by side under `~/.basert/versions/`:

```sh
basert self list             # versions installed, and which is in use
basert self use 0.5.4        # switch back to an installed version
```

After going back with `basert self use` or `basert self update --version`,
automatic updates leave that version in use until a release newer than the
one you left is out; `basert self update` goes forward now. The same holds
for Superfluid: `basert superfluid install <release>` (for example
`basert superfluid install v0.2.1`) goes back to that release, and
Superfluid's own automatic updates then leave it in place until a release
newer than the one it replaced is out. An update of basert itself still brings
it to the newest release that serves the new engine.

For a Homebrew, npm, pipx, uv or cargo install, `basert self update` runs the
manager's own update after asking (`--yes` skips the question, and is needed
without a terminal): `brew upgrade basert`,
`npm install --global @basecompute/basert@latest`, `pipx upgrade basert`,
`uv tool upgrade basert` or `cargo install basert-cli`. For pip it names
`pip install --upgrade basert` and runs nothing. `--version` is the
manager's to choose there.

## Superfluid, the server

`basert serve` runs [Superfluid](https://github.com/basecompute/superfluid),
an open-source inference server, with the engine beside `basert`. The install
script installs it. Otherwise the first `basert serve` installs the newest
Superfluid release that serves this engine (asking first in a terminal). To
do it ahead of time, to go back to an earlier release, or to check what is
installed:

```sh
basert superfluid install            # the newest release that serves this engine; --force installs again
basert superfluid install v0.2.1     # from 0.5.5: this release instead (one that serves this engine), an older one too
basert superfluid status             # exit 0: an installed Superfluid can serve this engine
```

basert keeps the Superfluid it installed up to date with its own updates (see
[Superfluid follows the engine](#superfluid-follows-the-engine)).

Superfluid lives in `superfluid/` beside `basert` for an install-script,
hand-extracted or source-built copy. A copy a package manager installed keeps
it in BaseRT's data directory instead (`~/Library/Application Support/baseRT/superfluid`
on macOS, `~/.local/share/baseRT/superfluid` on Linux,
`%LOCALAPPDATA%\baseRT\superfluid` on Windows), so upgrades and
uninstalls leave it alone. A Superfluid you installed yourself is never
touched.

Superfluid's own documentation is at
[docs.basecompute.co](https://docs.basecompute.co/latest/).

## Manual install

Each [GitHub release](https://github.com/basecompute/baseRT/releases) ships
one bundle per platform:

| Bundle | Platform |
| --- | --- |
| `basert-engine-macos-arm64-<version>.tar.gz` | macOS arm64 (Metal) |
| `basert-engine-linux-arm64-cuda-<version>.tar.gz` | Linux arm64 (NVIDIA CUDA) |
| `basert-engine-linux-x64-rocm-<version>.tar.gz` | Linux x86-64 (AMD ROCm) |
| `basert-engine-windows-x64-rocm-<version>.tar.gz` | Windows x86-64 (AMD, from 0.6.0) |

A bundle holds the engine library (`libbaseRT.dylib`, `libbaseRT.so` or, on
Windows, `baseRT.dll`), the
`basert` CLI, the `basert-*` runtime tools, the kernel files, the public
headers (`include/baseRT/`), and its `LICENSE`. A `.sha256` file sits beside
each bundle.

### 1. Get the engine

```sh
gh release download --repo basecompute/baseRT --pattern 'basert-engine-macos-arm64-*.tar.gz'
mkdir -p build && tar -xzf basert-engine-macos-arm64-*.tar.gz -C build
```

Use the Linux or the Windows bundle's name on those systems (Windows 11's own
`tar` unpacks it). See
[Engine releases](../reference/engine-releases.md) for what's in a bundle.

### 2. Build the `basert` CLI (optional)

The bundle already has the CLI. To build it from this repository instead
(Rust 1.85+):

```sh
cd base-convert
cargo build --release        # produces target/release/basert
cd ..
```

A CLI built here finds the engine through `BASERT_LIB`:

```sh
export BASERT_LIB="$PWD/build"
```

### 3. Put it on your `PATH`

The CLI runs `basert <cmd>` by finding a `basert-<cmd>` binary beside itself
or on `PATH`, so putting the bundle directory on `PATH` is enough:

```sh
export PATH="$PWD/build:$PATH"
# with a CLI built from source, put it first:
export PATH="$PWD/base-convert/target/release:$PWD/build:$PATH"
```

In PowerShell on Windows: `$env:PATH = "$PWD\build;$env:PATH"`.

Verify:

```sh
basert --version
basert --help
basert superfluid status
```

## Environment variables

| Variable | Purpose | Default |
| --- | --- | --- |
| `BASERT_MODELS_DIR` | Where pulled and converted models are cached | `~/Library/Caches/baseRT/models` (macOS), `~/.cache/baseRT/models` (Linux), `%LOCALAPPDATA%\baseRT\models` (Windows) |
| `BASERT_STATE_DIR` | Where `basert serve` keeps its state (request log, uploaded files), and basert its update check and `auto-update.log` | `serve/` beside the model cache |
| `BASERT_LIB` | Directory holding the engine library `basert serve` uses | beside `basert`, or its `../lib` |
| `BASERT_LIB_PATH` | Full path to the engine library, for the Python and Node bindings | the bundled or installed engine |
| `BASERT_LIB_DIR` | Directory holding the engine library, for the Rust and Swift bindings | the installed engine |
| `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` | Hugging Face auth for gated or private repos | the cached `hf` login |
| `BASERT_HF_CONNECTIONS` | Parallel range requests per download | `24` |
| `BASERT_HF_CHUNK_MB` | Bytes per range request (peak memory is connections × chunk) | `16` |
| `BASERT_HF_READ_TIMEOUT_SECS` | How long a download may stall before it is retried | `60` |
| `BASERT_HF_MAX_RETRIES` | Retries per chunk (`0` fails on the first error) | `5` |
| `BASERT_HF_XET` | Use Xet's CAS path for large files (deduplicated, but cannot resume) | unset |
| `BASERT_NO_UPDATE` | Set to `1` to turn off the daily look for a newer release, automatic updates and the line saying one is out, as `SUPERFLUID_NO_UPDATE` does for Superfluid (see [Updating](#turning-automatic-updates-off)) | unset |
| `BASERT_NO_UPDATE_CHECK` | The same as `BASERT_NO_UPDATE` | unset |
| `BASERT_UPDATE_WAIT_DAYS` | A whole number of days from 0 to 365: how long after a release is published automatic updates, and the line saying it is out, wait for it, over `updateWaitDays` in `settings.json`; any other value is ignored (see [The wait](#the-wait)) | the setting (`0`: as soon as it is out) |
| `BASERT_CONFIG_DIR` | Where basert keeps `settings.json` (the `autoUpdate` and `updateWaitDays` settings) | `~/Library/Application Support/baseRT` (macOS), `~/.config/baseRT` (Linux), `%APPDATA%\baseRT` (Windows) |
| `BASERT_HIP_SDK` | On Windows, an AMD HIP SDK directory whose `bin` the engine loads hipBLAS, hipBLASLt and rocBLAS from, instead of the copies the release carries | the release's copies beside `baseRT.dll`; for a source build, `HIP_PATH`, else the SDK's default directory under `C:\Program Files\AMD\ROCm` |
| `BASERT_SUPERFLUID_AUTO_INSTALL` | `0` forbids `basert serve` to download Superfluid; `1` downloads without asking | ask in a terminal |
| `BASERT_SUPERFLUID_DIR` | A directory of its own to run and install Superfluid in | see [above](#superfluid-the-server) |

## Next steps

- [Quickstart](quickstart.md) — pull a model and chat.
- [Managing models](../guides/models.md) — the model hub and cache layout.
- [Bindings](../bindings/index.md) — call BaseRT from your language.
