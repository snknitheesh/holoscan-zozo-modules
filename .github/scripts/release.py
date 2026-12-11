# SPDX-FileCopyrightText: Copyright (c) 2026 zozo
# SPDX-License-Identifier: Apache-2.0
"""Build and check one module's Debian package for a release; see .github/RELEASING.md.

  tag      Check a release tag, <module>-v<major>.<minor>.<patch>, against the module's
           metadata.json, and check that every module of this repository it depends on,
           directly or not, is released at the version it has at this commit, for both
           architectures. Print module=, version=, package= and dependencies= lines for
           GITHUB_OUTPUT.
  package  Build and install the modules it depends on, in dependency order, into a
           prefix of the build root; then build the module against them with its Debian
           package configuration (PKG_<package>=ON, for every major GPU architecture),
           run CPack, and check the .deb's name, package, version and architecture. Runs
           in the CI image as the runner's user.
  consume  Install the .deb with apt, in one call with the released .debs of the modules
           it depends on (downloaded from their releases and checked against their
           SHA256SUMS, or taken from --dependency-debs), then build and run the module's
           tests/installed_consumer/ against the installed packages, with nothing else on
           CMAKE_PREFIX_PATH. Runs as root in a fresh CI container, and writes outside the
           repository only.

Every step must succeed; the first failure ends the run with a nonzero status.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from ci import (
    ROOT,
    CiError,
    Project,
    build_jobs,
    discover,
    exit_on_signals,
    generator,
    load_graph,
    run,
    section,
)

# Where each release's files are: <RELEASES>/<module>-v<version>/<file>.
RELEASES = "https://github.com/snknitheesh/holoscan-zozo-modules/releases/download"
# The architectures every release has a package for.
ARCHITECTURES = ("amd64", "arm64")

TAG = re.compile(
    r"(?P<module>[a-z0-9][a-z0-9-]*)-v(?P<version>(?:0|[1-9]\d*)(?:\.(?:0|[1-9]\d*)){2})"
)


def find_module(root: Path, name: str) -> Project:
    for module in discover(root, "modules", "module"):
        if module.name == name:
            return module
    raise CiError(f"no module modules/{name}/")


def package_name(module: Project) -> str:
    """The Debian package: binary_packages.debian, else the module's name."""
    metadata = module.metadata["module"]
    return (metadata.get("binary_packages") or {}).get("debian") or metadata["name"]


def check_module(module: Project, version: str) -> None:
    metadata = module.metadata["module"]
    if metadata.get("name") != f"holoscan-{module.name}":
        raise CiError(
            f"{module.path / 'metadata.json'}: module.name must be holoscan-{module.name}"
        )
    if metadata.get("version") != version:
        raise CiError(
            f"{module.path / 'metadata.json'}: module.version is {metadata.get('version')!r}, "
            f"but the tag is for {version}; bump it (and the CMake project VERSION) first"
        )


@dataclass(frozen=True)
class Dependency:
    """A module of this repository that the released module depends on, at the version
    it has at this commit, and its release."""

    module: Project
    version: str
    package: str

    @property
    def tag(self) -> str:
        return f"{self.module.name}-v{self.version}"

    def deb(self, architecture: str) -> str:
        return f"{self.package}_{self.version}_{architecture}.deb"


def dependencies(root: Path, name: str) -> list[Dependency]:
    """The modules of this repository that module `name` depends on, directly or not,
    in build order (each after those it depends on), as ci.py orders them."""
    graph = load_graph(root)
    if name not in graph.modules:
        raise CiError(f"no module modules/{name}/")
    needed = graph.dependencies({name})
    found = []
    for folder in graph.modules:
        if folder in needed:
            project = graph.modules[folder]
            version = project.metadata["module"].get("version")
            if not isinstance(version, str) or not version:
                raise CiError(f"{project.metadata_file}: module.version is missing")
            found.append(Dependency(project, version, package_name(project)))
    return found


def fetch(url: str) -> bytes:
    """The file at `url`; a CiError if it cannot be had."""
    request = urllib.request.Request(url, headers={"User-Agent": "holoscan-modules-release"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return response.read()
    except urllib.error.HTTPError as error:
        raise CiError(f"{url}: HTTP {error.code}") from error
    except (urllib.error.URLError, OSError) as error:
        raise CiError(f"{url}: {getattr(error, 'reason', error)}") from error


def release_sums(dependency: Dependency) -> dict[str, str]:
    """The SHA-256 of each file of the dependency's release, from its SHA256SUMS."""
    text = fetch(f"{RELEASES}/{dependency.tag}/SHA256SUMS").decode("utf-8", "replace")
    sums = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 2 and re.fullmatch(r"[0-9a-f]{64}", parts[0]):
            sums[parts[1].lstrip("*")] = parts[0]
    return sums


def check_released(module: Project, found: list[Dependency]) -> None:
    """Fail unless each dependency's release exists with a package for every
    architecture: the module's package needs theirs, at these versions or later."""
    missing = []
    for dependency in found:
        try:
            sums = release_sums(dependency)
        except CiError as error:
            missing.append(f"{dependency.package} {dependency.version} ({error})")
            continue
        absent = [dependency.deb(a) for a in ARCHITECTURES if dependency.deb(a) not in sums]
        if absent:
            missing.append(
                f"{dependency.package} {dependency.version} (its release lacks {', '.join(absent)})"
            )
    if missing:
        tags = " ".join(dependency.tag for dependency in found)
        raise CiError(
            f"{module.metadata['module']['name']} depends on modules with no release at the"
            f" version they have at this commit: {'; '.join(missing)}. Release them first, in"
            f" this order: {tags} (see .github/RELEASING.md), then push this tag again."
        )


def parse_tag(root: Path, tag: str) -> tuple[Project, str]:
    match = TAG.fullmatch(tag)
    if not match:
        raise CiError(f"tag {tag!r} is not <module>-v<major>.<minor>.<patch>, e.g. apriltag-v1.0.0")
    module = find_module(root, match["module"])
    check_module(module, match["version"])
    return module, match["version"]


def deb_architecture() -> str:
    return subprocess.run(
        ["dpkg", "--print-architecture"], check=True, capture_output=True, text=True
    ).stdout.strip()


def deb_fields(deb: Path) -> dict[str, str]:
    output = subprocess.run(
        ["dpkg-deb", "--field", str(deb), "Package", "Version", "Architecture"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return dict(line.split(": ", 1) for line in output.splitlines() if ": " in line)


def package(root: Path, name: str, version: str, out: Path, build_root: Path) -> Path:
    module = find_module(root, name)
    check_module(module, version)
    deb_name = package_name(module)
    option = "PKG_" + re.sub(r"[^A-Za-z0-9_]", "_", deb_name)
    build = build_root / "package" / module.name
    staging = build_root / "cpack" / module.name
    # The modules it depends on, built from this commit and installed here; only to
    # build against: the package needs their released packages.
    prefix = build_root / "dependencies"
    for folder in (build, staging, prefix, build_root / "dependency-builds"):
        shutil.rmtree(folder, ignore_errors=True)
    for dependency in dependencies(root, name):
        dependency_build = build_root / "dependency-builds" / dependency.module.name
        section(f"module {dependency.module.name}: build and install, for {module.name}")
        run(
            [
                "cmake",
                "-S",
                str(dependency.module.path),
                "-B",
                str(dependency_build),
                *generator(),
                "-DCMAKE_BUILD_TYPE=Release",
                "-DBUILD_TESTING=OFF",
                f"-DCMAKE_INSTALL_PREFIX={prefix}",
                f"-DCMAKE_PREFIX_PATH={prefix}",
            ]
        )
        run(["cmake", "--build", str(dependency_build), "--parallel", str(build_jobs())])
        run(["cmake", "--install", str(dependency_build)])
    section(f"module {module.name}: build with its Debian package configuration")
    run(
        [
            "cmake",
            "-S",
            str(module.path),
            "-B",
            str(build),
            *generator(),
            "-DCMAKE_BUILD_TYPE=Release",
            "-DBUILD_TESTING=OFF",
            f"-D{option}=ON",
            f"-DCMAKE_PREFIX_PATH={prefix}",
        ]
    )
    run(["cmake", "--build", str(build), "--parallel", str(build_jobs())])
    config = build / "pkg" / f"CPackConfig-{deb_name}.cmake"
    if not config.is_file():
        raise CiError(f"{option}=ON wrote no {config}; see modules/README.md")
    section(f"module {module.name}: package")
    run(["cpack", "--config", str(config), "-G", "DEB", "-B", str(staging)])
    debs = sorted(staging.glob("*.deb"))
    expected = f"{deb_name}_{version}_{deb_architecture()}.deb"
    if [deb.name for deb in debs] != [expected]:
        raise CiError(f"expected CPack to write {expected} alone, got {[d.name for d in debs]}")
    fields = deb_fields(debs[0])
    wanted = {"Package": deb_name, "Version": version, "Architecture": deb_architecture()}
    if fields != wanted:
        raise CiError(f"{expected}: control fields {fields}, expected {wanted}")
    out.mkdir(parents=True, exist_ok=True)
    target = out / expected
    shutil.copy2(debs[0], target)
    print(f"Wrote {target}", flush=True)
    return target


def dependency_debs(
    found: list[Dependency], architecture: str, folder: Path | None, download_to: Path
) -> list[Path]:
    """The released .deb of each dependency for `architecture`: from `folder` when
    given, else downloaded from its release into `download_to` and checked against the
    release's SHA256SUMS."""
    debs = []
    for dependency in found:
        name = dependency.deb(architecture)
        if folder is not None:
            deb = folder / name
            if not deb.is_file():
                raise CiError(f"--dependency-debs: no {deb}")
            debs.append(deb)
            continue
        url = f"{RELEASES}/{dependency.tag}/{name}"
        section(f"download {name} from {dependency.tag}")
        expected = release_sums(dependency).get(name)
        if expected is None:
            raise CiError(
                f"{RELEASES}/{dependency.tag}/SHA256SUMS lists no {name}; release"
                f" {dependency.tag} first (see .github/RELEASING.md)"
            )
        data = fetch(url)
        if hashlib.sha256(data).hexdigest() != expected:
            raise CiError(f"{url}: SHA-256 is not the one SHA256SUMS lists")
        download_to.mkdir(parents=True, exist_ok=True)
        deb = download_to / name
        deb.write_bytes(data)
        print(f"Downloaded {deb} ({len(data)} bytes, SHA-256 checked)", flush=True)
        debs.append(deb)
    return debs


def consume(
    root: Path, name: str, deb: Path, build_root: Path, dependency_folder: Path | None = None
) -> int:
    module = find_module(root, name)
    consumer = module.path / "tests" / "installed_consumer"
    if not (consumer / "CMakeLists.txt").is_file():
        raise CiError(f"{module.path}: needs tests/installed_consumer/CMakeLists.txt")
    found = dependencies(root, name)
    debs = []
    if found:
        debs = dependency_debs(
            found, deb_architecture(), dependency_folder, build_root / "dependency-debs"
        )
    os.environ["DEBIAN_FRONTEND"] = "noninteractive"
    section(f"install {', '.join(d.name for d in [*debs, deb])}")
    run(["apt-get", "update"])
    # Paths, so that apt installs the files rather than packages of those names; in one
    # call, so that the module's Depends on the others are met by them.
    paths = [str(path.resolve()) for path in [*debs, deb]]
    run(["apt-get", "install", "--yes", "--no-install-recommends", *paths])
    for package in [*(dependency.package for dependency in found), package_name(module)]:
        run(["dpkg", "--status", package])
    section(f"module {module.name}: consumer of the installed package")
    build = build_root / "consumer" / module.name
    shutil.rmtree(build, ignore_errors=True)
    run(
        ["cmake", "-S", str(consumer), "-B", str(build), *generator(), "-DCMAKE_BUILD_TYPE=Release"]
    )
    run(["cmake", "--build", str(build), "--parallel", str(build_jobs())])
    run(["ctest", "--test-dir", str(build), "--output-on-failure", "--no-tests=error"])
    return 0


def tag_outputs(root: Path, tag: str) -> list[str]:
    """The tag's GITHUB_OUTPUT lines, after checking the tag and that the modules it
    depends on are released. `dependencies` lists those as <tag>/<package>_<version>,
    in the order to install them."""
    module, version = parse_tag(root, tag)
    found = dependencies(root, module.name)
    check_released(module, found)
    listed = " ".join(f"{d.tag}/{d.package}_{d.version}" for d in found)
    return [
        f"module={module.name}",
        f"version={version}",
        f"package={package_name(module)}",
        f"dependencies={listed}",
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    tag = commands.add_parser("tag", help="check a release tag; print its module and version")
    tag.add_argument("tag")
    build = commands.add_parser("package", help="build and check the module's .deb")
    build.add_argument("module")
    build.add_argument("--version", required=True)
    build.add_argument("--out", type=Path, required=True, help="where the .deb goes")
    build.add_argument("--build-root", type=Path, default=ROOT / "build-release")
    use = commands.add_parser("consume", help="install a .deb and build the module's consumer")
    use.add_argument("module")
    use.add_argument("--deb", type=Path, required=True)
    use.add_argument("--build-root", type=Path, default=Path("/tmp/release-consumer"))
    use.add_argument(
        "--dependency-debs",
        type=Path,
        help="take the .debs of the modules it depends on from this folder, not their releases",
    )
    args = parser.parse_args(argv)
    exit_on_signals()
    try:
        if args.command == "tag":
            print("\n".join(tag_outputs(ROOT, args.tag)))
            return 0
        if args.command == "package":
            package(ROOT, args.module, args.version, args.out.resolve(), args.build_root.resolve())
            return 0
        dependency_folder = args.dependency_debs.resolve() if args.dependency_debs else None
        return consume(ROOT, args.module, args.deb, args.build_root.resolve(), dependency_folder)
    except CiError as error:
        print(f"\nrelease.py: FAILED: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
