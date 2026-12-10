# CI runners

[`workflows/ci.yml`](workflows/ci.yml) reports five checks, all of which branch protection
requires (see [Repository settings](#repository-settings)):

| Check | Runs on | What it does |
| --- | --- | --- |
| `Lint` | GitHub-hosted `ubuntu-24.04` | Selects what to test (see [What a run tests](#what-a-run-tests)); then [prek](https://prek.j178.dev) (the hooks in `.pre-commit-config.yaml`), actionlint, the CI driver's unit tests, and the selected modules' and demos' SDK-free tests (`tests/host/`) |
| `x86 GPU` | Self-hosted, labels `self-hosted, linux, x64, gpu` | `ci.py sdk --platform x86_64`, then `ci.py root`, in the CI image |
| `Jetson Thor` | Self-hosted, labels `self-hosted, linux, arm64, jetson, thor` | `ci.py sdk --platform jetson` in the CI image |
| `Jetson Orin` | Self-hosted, labels `self-hosted, linux, arm64, jetson, orin` | `ci.py sdk --platform jetson` in the CI image |
| `CI result` | GitHub-hosted `ubuntu-24.04` | Always runs, after the others; fails unless every one of them succeeded |

`ci.py sdk` builds each selected module, in dependency order, runs its full test suite, installs
it, and builds and runs a consumer project against the installed package; then it builds each
selected demo against the installed modules, runs its tests and runs its finite `ci` mode, which is
stopped after `modes.ci.run.timeout` seconds (default 900). Any failure fails the job. A pull
request's run stops at the first failure; the nightly run (and `ci.py sdk --keep-going`) goes on
with every module and demo that does not depend on what failed, and ends with a table of what
passed, failed and was skipped.

`ci.py root` configures the repository root with each selected module enabled alone, by its
`MODULE_holoscan_<name>` option and by its first `OP_<operator>`, as a consumer's `FetchContent`
does, and checks that exactly that module and the modules it depends on are added. It only
configures, so it runs on the x86 lane alone.

## What a run tests

The `Lint` job's first step, `ci.py select`, decides what every job of the run tests, and its log
says what it selected and why (also shown as a notice on the run's summary page).

| Run | What it tests |
| --- | --- |
| Pull request | What it changes, compared with its base from their merge base (below) |
| Push to `main` | Everything |
| Nightly, 03:00 UTC (`schedule`) | Everything, with `HOLOSCAN_CI_NIGHTLY=1` |
| Manual (`workflow_dispatch`) | Everything; with the `base` input (a commit SHA, or `origin/<branch>`), what changed since it; with `nightly`, as the nightly run |

For a pull request, each changed file selects:

- in `modules/<m>/`: module `m`, every module that depends on it, directly or not, and every demo
  that uses any of them. The modules these depend on are built and installed too, without running
  their tests;
- in `applications/<a>/`: demo `a`; the modules it uses are built and installed, without their
  tests;
- a Markdown file (`*.md`) outside `.github/` that still exists: nothing;
- anything else, such as `.github/`, the root `CMakeLists.txt`, `cmake/`, the CI image, the
  requirements, `.pre-commit-config.yaml`, `LICENSE`, or a folder that is no longer a module or
  demo: **everything**, since what it affects is not known.

The dependencies come from the modules' and demos' `metadata.json`; see
[modules/README.md](../modules/README.md) and [applications/README.md](../applications/README.md).

When a pull request selects nothing to build, as for documentation only, the three GPU jobs still
run and pass, so that their required checks report, but on a GitHub-hosted runner that skips every
step: no GPU runner is used. Their `runs-on` picks the runner from the `Lint` job's output.

To test everything for a pull request, run the workflow by hand on its branch (**Actions > CI >
Run workflow**, `base` left empty). Its checks report on the branch's head commit under the same
names. To see what a pull request would test, run it with `base` set to `origin/main`, or locally:

```bash
python3 .github/scripts/ci.py select --changed-since origin/main
```

The nightly run, from `main`, is the full test on every lane, and its `HOLOSCAN_CI_NIGHTLY=1`
(`0` in every other run) is for tests too slow, or needing models too large, for every pull
request: such a test checks it and skips itself (CTest's `SKIP_RETURN_CODE`, for example) when it
is `0`. A failed nightly run shows on the Actions page and in GitHub's notifications for failed
scheduled runs, sent to whoever last changed the schedule.

The GPU jobs all build the same image, [`docker/Dockerfile`](docker/Dockerfile), on the runner for
its own architecture with `docker buildx build`, and tag it `holoscan-modules-ci:local` (Docker's
BuildKit cache keeps this fast after the first run). `--platform` tells `ci.py` which lane it is,
for tests and demos that only hold on Jetson.

## No container outlives its job

[`scripts/ci_container.py`](scripts/ci_container.py) runs the tests as the runner's user in a
container labeled `io.github.snknitheesh.holoscan-zozo-modules.ci` (plus `...ci.run` with the run
ID), started with `--rm` and `--init`. Each GPU job:

1. removes every container with that label (`ci_container.py sweep`), since a runner runs one job
   at a time, so any of them is left over;
2. builds the image;
3. runs the tests with `exec ci_container.py run`, so the runner's cancel signals (SIGINT, then
   SIGTERM) reach it, and it removes the container with `docker rm -f` on any exit or signal;
4. sweeps again in an `if: always()` step, and removes this repository's untagged images (earlier
   builds of the image). It trims Docker's BuildKit cache, least recently used first, only when
   the disk has less than 100 GB free (`CI_BUILD_CACHE_MIN_FREE_GB`), because that cache is shared
   with everything else built on the machine.

The job's `timeout-minutes` bounds a hung test. If the job dies before its own cleanup (a runner
crash, a killed docker CLI), the runner's [job hook](#install-the-job-hook) removes the same
containers before and after the next job. Neither ever touches a container without the CI label,
running or stopped (someone's container from the image), nor an image without this repository's
`org.opencontainers.image.source` label or with a tag of its own.

[`workflows/container.yml`](workflows/container.yml) publishes that image; see
[Publishing the image](#publishing-the-image). [`workflows/release.yml`](workflows/release.yml)
runs on the same two runners, in the same image and with the same cleanup, to release a module's
Debian packages; see [RELEASING.md](RELEASING.md).

## Security

The repository is public and the GPU runners are machines on a private network, so:

- The GPU jobs never run automatically for a pull request from a fork. They run for pushes to
  `main`, for the nightly run, for manual runs, and for pull requests whose branch is in this
  repository. A fork's pull
  request gets only `Lint`, and `CI result` fails with an error saying that the GPU jobs did not
  run; to test it on the GPUs, a maintainer reviews the code and pushes it to a branch of this
  repository.
- `ci.yml` has `permissions: contents: read`, never uses `pull_request_target`, and checks out
  with `persist-credentials: false`, so the build cannot push or read secrets. The nightly run
  is `main`'s own code with the same permissions, and runs only in this repository: a fork that
  turns on its scheduled workflows skips every job. The manual run's `base` input reaches the
  scripts only through an environment variable, never pasted into a command.
- `container.yml` and `release.yml` are the only workflows that can write, and neither runs for a
  pull request.
  - `container.yml` runs only for a push to `main` that changes the image, a `v*` tag, or a
    manual run, all of which need write access to the repository. It publishes only from `main`
    or a `v*` tag; a manual run from any other branch builds and pushes nothing. Only its jobs get
    `packages: write`, and only for this repository's package.
  - `release.yml` runs only for a pushed `<module>-v<major>.<minor>.<patch>` tag, which also
    needs write access, and only in this repository; it releases nothing unless the tag is on
    `main`. Only its `Publish` job, on a GitHub-hosted runner, gets `contents: write`, to create
    the release; the jobs on the GPU runners only read.
- Every action is pinned to a commit, and the base images (and the BuildKit image the publishing
  jobs build with) to a digest.

A skipped job counts as passing for branch protection, and a skipped matrix job reports under its
unexpanded name (`Jetson ${{ matrix.title }}`), not as `Jetson Thor` or `Jetson Orin`. That is why
`CI result` exists: it always runs, so a fork's pull request, whose GPU jobs are skipped, fails
visibly instead of merging untested.

None of this is a defence against the code itself: a pull request can edit the workflows, and the
edited workflows are what run for it. What keeps a fork's code off the runners is the approval
setting below, which holds every workflow run of an outside contributor until a maintainer
approves it. Review a fork's pull request, workflow changes included, before approving its run or
pushing its branch here.

## Repository settings

- **Settings > Actions > General > Fork pull request workflows from outside collaborators**:
  "Require approval for all external contributors".
- **Settings > Actions > General > Workflow permissions**: "Read repository contents and packages
  permissions". `container.yml` asks for `packages: write` itself.
- **Settings > Rules > Rulesets**: two active rulesets on the default branch.
  - **`main: required checks`**, which nobody can bypass, the owner included:
    - changes to `main` go through a pull request;
    - these status checks must pass, from GitHub Actions, on a branch that is up to date with
      `main`: `Lint`, `x86 GPU`, `Jetson Thor`, `Jetson Orin` and `CI result`;
    - `main` cannot be force-pushed or deleted.
  - **`main: code owner review`**: a pull request needs an approving review from a code owner
    ([`CODEOWNERS`](CODEOWNERS)), which is the owner, for every file. Repository admins may bypass it
    when merging a pull request. GitHub never lets an author approve their own pull request, so
    without the bypass the owner could not merge theirs. The checks stay required for everyone,
    because they live in the other ruleset; a bypass applies to a whole ruleset.
- [`workflows/assign.yml`](workflows/assign.yml) assigns every new pull request to the owner.

  `CI result` is the check that cannot be skipped, so it is what fails a pull request whose GPU
  jobs did not run. The four lane checks stay required as well: a pull request that edits `ci.yml`
  to drop a lane, or to make `CI result` stop waiting for it, still lacks that lane's check and
  cannot merge. For a fork's pull request, `Jetson Thor` and `Jetson Orin` never report (see
  [Security](#security)); `CI result` says why, and the checks report once a maintainer pushes the
  branch here.

## Registering a runner

Register each machine as a repository runner: **Settings > Actions > Runners > New self-hosted
runner** shows the download and `config.sh` commands with a one-time token. Add the custom label
when `config.sh` asks, or pass `--labels`:

```bash
# x86_64 workstation with an NVIDIA GPU
./config.sh --url https://github.com/snknitheesh/holoscan-zozo-modules --token <token> \
  --name x86-gpu --labels gpu --unattended
# Jetson Thor (JetPack 7.2 or later)
./config.sh --url https://github.com/snknitheesh/holoscan-zozo-modules --token <token> \
  --name jetson-thor --labels jetson,thor --unattended
# Jetson Orin (JetPack 7.2 or later)
./config.sh --url https://github.com/snknitheesh/holoscan-zozo-modules --token <token> \
  --name jetson-orin --labels jetson,orin --unattended
```

The runner adds `self-hosted`, `linux` and `x64` or `arm64` itself. The workflows' actions run on
Node.js 24, which needs runner version 2.327.1 or newer; the runner updates itself unless it was
configured with `--disableupdate`.

Put the runner's user in the `docker` group **before** its service manager starts: a running
manager keeps the groups it started with, so a user added later gets `permission denied` on the
Docker socket until the manager restarts (for a system service, the unit; for a user service, the
user's manager, `user@<uid>.service`, or the machine).

```bash
sudo usermod -aG docker <runner-user>
```

Then install the runner as a service so it starts at boot. `svc.sh` installs a systemd unit
without `Restart=`, so a runner that crashes or exits stays down; add a drop-in that restarts it:

```bash
sudo ./svc.sh install <runner-user>
# svc.sh writes the unit's name to .service.
unit="$(cat .service)"
sudo mkdir -p "/etc/systemd/system/${unit}.d"
printf '[Service]\nRestart=always\nRestartSec=10\n' |
  sudo tee "/etc/systemd/system/${unit}.d/restart.conf" > /dev/null
sudo systemctl daemon-reload
sudo ./svc.sh start
systemctl show "${unit}" --property=Restart   # must print Restart=always
```

`sudo ./svc.sh stop` still stops it: systemd does not restart a unit that was stopped on purpose.

A job waits in the queue until a runner with its labels is online.

### Install the job hook

[`runner/job-hook.sh`](runner/job-hook.sh) removes left-over CI containers. Install it outside the
runner's work folder, which jobs rewrite, and point both of the runner's job hooks at it:

```bash
cd <runner directory>
mkdir -p hooks
install -m 755 <checkout>/.github/runner/job-hook.sh hooks/job-hook.sh
echo "ACTIONS_RUNNER_HOOK_JOB_STARTED=$PWD/hooks/job-hook.sh" >> .env
echo "ACTIONS_RUNNER_HOOK_JOB_COMPLETED=$PWD/hooks/job-hook.sh" >> .env
```

The runner reads `.env` when it starts, so restart it, while it is idle (**Settings > Actions >
Runners** shows it as Idle), for the hooks to take effect. Every job's log then shows "A job
started hook has been configured by the self-hosted runner administrator" and, at the end, the
completed hook. With `svc.sh` that is `sudo ./svc.sh stop && sudo ./svc.sh start`. If the runner
runs as a systemd unit of your own with `KillSignal=SIGINT` and `KillMode=process`, `run.sh` does
not pass the signal on and the stop hangs until the timeout; send SIGINT to the
`bin/Runner.Listener` process instead, and the unit restarts it.

### Share the machine with other work

By default a job takes the whole machine: the build runs one compile per CPU, and its container
has no memory or CPU limit. On a machine that also serves something else, such as a model server
that keeps most of a Jetson's memory, set two variables in the runner's `.env`:

```bash
cd <runner directory>
# Parallel compiles in each CI and release build (default: every CPU).
echo "CI_BUILD_JOBS=8" >> .env
# Extra `docker run` options for every job's container, after the workflow's own.
echo "CI_DOCKER_OPTIONS=--memory 22g --cpuset-cpus 2-13" >> .env
```

Restart the runner while it is idle, as for the job hook. The job's log then shows the options in
the `docker run` command it prints. Limits on the runner's own service, such as systemd's
`MemoryMax=`, do not reach the job: Docker's daemon starts the container, outside the runner's
control group. Leave the server's cores out of `--cpuset-cpus`, and pin the server to them (for
a container, `docker run --cpuset-cpus 0,1`). A build that runs out of memory fails with
`Killed` or `nvcc` exit status 137: lower `CI_BUILD_JOBS` before raising `--memory`.

### x86_64 with an NVIDIA GPU

1. An NVIDIA driver for CUDA 13.2 (R595 or newer), which the CI image's CUDA 13.2 user space
   needs.
2. [Docker Engine](https://docs.docker.com/engine/install/ubuntu/) with the Buildx plugin
   (`docker buildx version` must work): `docker-buildx-plugin` with Docker's packages, or
   `sudo apt-get install docker-buildx` with Ubuntu's `docker.io`. The jobs fail without it.
3. The [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html),
   configured for Docker:

   ```bash
   sudo nvidia-ctk runtime configure --runtime=docker
   sudo systemctl restart docker
   docker run --rm --gpus all ubuntu:24.04 nvidia-smi   # must list the GPU
   ```

4. About 60 GB of free disk for the SDK image and the build trees.

### Jetson Thor

1. JetPack 7.2 (L4T R39.2) or later, which brings the CUDA 13.2 driver, the PVA firmware and the
   NVIDIA Container Toolkit with its `nvidia` runtime. The CI image's CUDA 13.2 user space, and
   the TensorRT and VPI it takes from the Jetson repository's `r39.2` release, need it: JetPack 7.0
   and 7.1 (L4T R38) have a CUDA 13.0 driver.
2. Docker Engine with the Buildx plugin, as on x86_64 (Ubuntu's `docker.io` needs
   `sudo apt-get install docker-buildx`), and the `nvidia` runtime registered:

   ```bash
   sudo nvidia-ctk runtime configure --runtime=docker
   sudo systemctl restart docker
   docker run --rm --runtime nvidia nvcr.io/nvidia/cuda:13.2.1-base-ubuntu24.04 nvidia-smi
   ```

3. The job runs its container with `--runtime nvidia --privileged`. The PVA needs both, and the
   `nvidia` runtime also mounts the Jetson Linux libraries that VPI links against (`libnvrm_*`,
   `libnvmedia`, `libnvbufsurface`, `libnvvic`, `libnvos`), so even building with VPI needs it.
   It runs without `DISPLAY`: with `DISPLAY` set, even to an empty value, VPI fails with
   `EGL_NOT_INITIALIZED`. Do not set `DISPLAY` in the runner service's environment.
4. About 60 GB of free disk on the NVMe drive that holds Docker's data root.

### Jetson Orin

1. JetPack 7.2 (L4T R39.2) or later, which brings CUDA 13.2 to Orin, as on Thor, with the PVA
   firmware and the NVIDIA Container Toolkit with its `nvidia` runtime.
2. Docker Engine with the Buildx plugin. Ubuntu's `docker.io` has none, and without it the job
   fails at "Build the CI image":

   ```bash
   sudo apt-get install docker-buildx   # or docker-buildx-plugin with Docker's packages
   docker buildx version                # must work as the runner's user
   ```

3. The `nvidia` runtime registered, and the runner's user in the `docker` group before its service
   manager starts, as in [Registering a runner](#registering-a-runner):

   ```bash
   sudo nvidia-ctk runtime configure --runtime=docker
   sudo systemctl restart docker
   docker run --rm --runtime nvidia nvcr.io/nvidia/cuda:13.2.1-base-ubuntu24.04 nvidia-smi
   ```

4. The job's container runs as on Thor: `--runtime nvidia --privileged`, without `DISPLAY`.
5. About 60 GB of free disk on the drive that holds Docker's data root.

## The CI image

[`docker/Dockerfile`](docker/Dockerfile) builds the one image every lane uses, for `linux/amd64`
and `linux/arm64`:

- `nvcr.io/nvidia/cuda:13.2.1-devel-ubuntu24.04`, pinned by its multi-arch index digest, without
  its CUDA forward-compatibility driver;
- the Holoscan SDK 5.1.0 packages from NVIDIA's `ubuntu2404` CUDA repository (`x86_64` or
  `sbsa`): `holoscan-core-cuda-13`, `libholoscan-visualization-cuda-13` and `-dev`, and
  `libholoscan-inference-cuda-13` and `-dev`, each checked against its SHA-256;
- TensorRT for CUDA 13.2 (libraries, headers and `trtexec`), pinned: 10.16.1 from the CUDA
  repository on amd64, and 10.16.2 from NVIDIA's Jetson repository on arm64, whose Jetson build
  supports Orin's GPU (SM 87), which the CUDA repository's `sbsa` builds do not;
- VPI 4.1.4 from NVIDIA's Jetson repository, release `r39.2` (JetPack 7.2): `x86_64/noble` on
  amd64, `common` on arm64, whose PVA backend the `nvidia` runtime connects to the board's PVA;
  the repository key is accepted only with its pinned fingerprint;
- from PyPI, CMake 4.4.4, `holoscan-cli` 5.1.0 and the SDK's Python bindings
  (`holoscan-*-cu13` 5.1.0), installed from [`docker/requirements.txt`](docker/requirements.txt),
  which pins every package and dependency to the SHA-256 of its files. Regenerate it with the
  command at its top after changing [`docker/requirements.in`](docker/requirements.in).

It is not the official `nvcr.io/nvidia/clara-holoscan/holoscan:v5.1.0-cuda13` image because that
image's arm64 variant is the discrete-GPU (SBSA) build: CUDA 13.2 user-space libraries with a CUDA
13.2 data-center forward-compatibility driver in `/usr/local/cuda/compat`, which the image puts
first on the library path. That driver is not made for Jetson's integrated GPU, whose CUDA 13.2
driver comes with JetPack 7.2. The image also has no VPI. This image starts from NVIDIA's plain CUDA 13.2 image instead and
removes its forward-compatibility driver (`cuda-compat-13-2`), which nothing here needs and which
the NVIDIA Container Toolkit's cuda-compat hook (1.19) fails to read on JetPack 7.2, refusing to
start the container. Its CUDA 13.2 user space runs on both JetPack 7.2 and a discrete-GPU driver
for CUDA 13.2 (R595 or newer), so one image serves every lane.

## Publishing the image

[`workflows/container.yml`](workflows/container.yml) publishes the image as
`ghcr.io/snknitheesh/holoscan-zozo-modules`. It runs on a push to `main` that changes anything
in `docker/` (the Dockerfile or its Python requirements) or the workflow, on every `v*` tag, and
by hand (`workflow_dispatch`, which publishes only when run from `main` or a `v*` tag); never for
a pull request.

| Job | Runs on | What it does |
| --- | --- | --- |
| `Build linux/amd64` | The x86_64 runner | Builds the image natively and pushes it by digest, untagged |
| `Build linux/arm64` | The Jetson Thor runner | The same for arm64, without emulation |
| `Publish the multi-arch image` | GitHub-hosted `ubuntu-24.04` | Joins both digests into one multi-arch image and tags it |

The tags are `sha-<short commit>` always, `latest` for `main` only, and the version for a `v*` tag
(`v1.2.3` gives `1.2.3`). A tag does not move `latest`, so pushing a tag for an older release
cannot set `latest` back to it. The jobs log in with the workflow's own `GITHUB_TOKEN`;
no secret is needed.

The first push creates the package **private**. Make it public once: open the package from the
repository's or the profile's **Packages**, then **Package settings > Danger Zone > Change
visibility > Public**. The image's `org.opencontainers.image.source` label links the package to
this repository, which gives the repository's workflows write access to it.
