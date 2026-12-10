# SPDX-FileCopyrightText: Copyright (c) 2026 zozo
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for release.py: tags, the package build and the consumer, with the builds
and dpkg faked. No SDK needed."""

import contextlib
import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import release
from ci import CiError


def module(
    root: Path, folder: str, version: str = "1.2.3", deps: tuple[str, ...] = (), **fields
) -> None:
    metadata = {"module": {"name": f"holoscan-{folder}", "version": version, **fields}}
    if deps:
        metadata["module"]["dependencies"] = [{"name": dep} for dep in deps]
    path = root / "modules" / folder
    path.mkdir(parents=True)
    (path / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    (path / "CMakeLists.txt").write_text("", encoding="utf-8")
    consumer = path / "tests" / "installed_consumer"
    consumer.mkdir(parents=True)
    (consumer / "CMakeLists.txt").write_text("", encoding="utf-8")


class Fixture(unittest.TestCase):
    def setUp(self):
        self._directory = tempfile.TemporaryDirectory()
        self.root = Path(self._directory.name)

    def tearDown(self):
        self._directory.cleanup()


class TagTest(Fixture):
    def test_tag_names_the_module_and_version(self):
        module(self.root, "apriltag", "1.0.0")
        project, version = release.parse_tag(self.root, "apriltag-v1.0.0")
        self.assertEqual((project.name, version), ("apriltag", "1.0.0"))

    def test_module_names_may_have_hyphens(self):
        module(self.root, "point-cloud", "2.10.0")
        project, version = release.parse_tag(self.root, "point-cloud-v2.10.0")
        self.assertEqual((project.name, version), ("point-cloud", "2.10.0"))

    def test_malformed_tags_fail(self):
        module(self.root, "apriltag", "1.0.0")
        for tag in (
            "apriltag-1.0.0",
            "v1.0.0",
            "apriltag-v1.0",
            "apriltag-v01.0.0",
            "apriltag-v1.0.0-rc.1",
            "Apriltag-v1.0.0",
        ):
            with self.subTest(tag=tag), self.assertRaisesRegex(CiError, "is not <module>-v"):
                release.parse_tag(self.root, tag)

    def test_unknown_module_fails(self):
        module(self.root, "apriltag", "1.0.0")
        with self.assertRaisesRegex(CiError, "no module modules/yolo26/"):
            release.parse_tag(self.root, "yolo26-v1.0.0")

    def test_version_must_match_the_metadata(self):
        module(self.root, "apriltag", "1.0.0")
        with self.assertRaisesRegex(CiError, "the tag is for 1.0.1"):
            release.parse_tag(self.root, "apriltag-v1.0.1")

    def test_main_prints_github_outputs(self):
        module(self.root, "point-cloud", "1.0.0")
        output = io.StringIO()
        with mock.patch.object(release, "ROOT", self.root), contextlib.redirect_stdout(output):
            self.assertEqual(release.main(["tag", "point-cloud-v1.0.0"]), 0)
        self.assertEqual(
            output.getvalue().splitlines(),
            [
                "module=point-cloud",
                "version=1.0.0",
                "package=holoscan-point-cloud",
                "dependencies=",
            ],
        )


def sums(*names: str, data: bytes = b"deb") -> bytes:
    """A SHA256SUMS file listing these files, each with the content `data`."""
    digest = hashlib.sha256(data).hexdigest()
    return "".join(f"{digest}  {name}\n" for name in names).encode()


class Releases:
    """A fake of the releases: tag -> {file: content}; anything else is HTTP 404."""

    def __init__(self, releases: dict[str, dict[str, bytes]]):
        self.releases = releases
        self.urls = []

    def __call__(self, url: str) -> bytes:
        self.urls.append(url)
        tag, name = url.removeprefix(release.RELEASES + "/").split("/")
        try:
            return self.releases[tag][name]
        except KeyError:
            raise CiError(f"{url}: HTTP 404") from None


class DependencyTagTest(Fixture):
    """A module that depends on others is released only after them."""

    def setUp(self):
        super().setUp()
        # top -> mid -> base; other stands alone.
        module(self.root, "base", "1.0.0")
        module(self.root, "mid", "1.1.0", deps=("base",))
        module(self.root, "top", "2.0.0", deps=("mid",))
        module(self.root, "other", "1.0.0")

    def outputs(self, releases: dict) -> list[str]:
        with mock.patch.object(release, "fetch", Releases(releases)):
            return release.tag_outputs(self.root, "top-v2.0.0")

    def test_dependencies_in_build_order(self):
        found = release.dependencies(self.root, "top")
        self.assertEqual(
            [(d.module.name, d.version) for d in found], [("base", "1.0.0"), ("mid", "1.1.0")]
        )
        self.assertEqual(release.dependencies(self.root, "other"), [])

    def test_released_dependencies_pass_and_are_listed(self):
        outputs = self.outputs(
            {
                "base-v1.0.0": {
                    "SHA256SUMS": sums(
                        "holoscan-base_1.0.0_amd64.deb", "holoscan-base_1.0.0_arm64.deb"
                    )
                },
                "mid-v1.1.0": {
                    "SHA256SUMS": sums(
                        "holoscan-mid_1.1.0_amd64.deb", "holoscan-mid_1.1.0_arm64.deb"
                    )
                },
            }
        )
        self.assertEqual(
            outputs[-1],
            "dependencies=base-v1.0.0/holoscan-base_1.0.0 mid-v1.1.0/holoscan-mid_1.1.0",
        )

    def test_unreleased_dependency_fails_and_says_what_to_release(self):
        releases = {
            "base-v1.0.0": {
                "SHA256SUMS": sums("holoscan-base_1.0.0_amd64.deb", "holoscan-base_1.0.0_arm64.deb")
            },
            # mid has a release, but of another version.
            "mid-v1.0.0": {
                "SHA256SUMS": sums("holoscan-mid_1.0.0_amd64.deb", "holoscan-mid_1.0.0_arm64.deb")
            },
        }
        with self.assertRaises(CiError) as caught:
            self.outputs(releases)
        message = str(caught.exception)
        self.assertIn("holoscan-mid 1.1.0", message)
        self.assertIn("HTTP 404", message)
        self.assertNotIn("holoscan-base 1.0.0", message)
        self.assertIn("Release them first, in this order: base-v1.0.0 mid-v1.1.0", message)

    def test_release_without_both_architectures_fails(self):
        releases = {
            "base-v1.0.0": {"SHA256SUMS": sums("holoscan-base_1.0.0_amd64.deb")},
            "mid-v1.1.0": {
                "SHA256SUMS": sums("holoscan-mid_1.1.0_amd64.deb", "holoscan-mid_1.1.0_arm64.deb")
            },
        }
        with self.assertRaisesRegex(CiError, "lacks holoscan-base_1.0.0_arm64.deb"):
            self.outputs(releases)

    def test_main_fails_on_an_unreleased_dependency(self):
        with (
            mock.patch.object(release, "ROOT", self.root),
            mock.patch.object(release, "fetch", Releases({})),
            contextlib.redirect_stdout(io.StringIO()) as output,
            contextlib.redirect_stderr(io.StringIO()) as errors,
        ):
            self.assertEqual(release.main(["tag", "top-v2.0.0"]), 1)
        self.assertEqual(output.getvalue(), "")
        self.assertIn("Release them first", errors.getvalue())


class PackageTest(Fixture):
    def setUp(self):
        super().setUp()
        self.commands = []
        self.fields = None
        for patch in (
            mock.patch.object(release, "run", self._run),
            mock.patch.object(release, "deb_architecture", return_value="arm64"),
            mock.patch.object(release, "deb_fields", lambda deb: self.fields),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def _run(self, command, **_kwargs):
        self.commands.append(command)
        if command[0] == "cmake" and "-B" in command and "-S" in command:
            # The module's pkg/ configuration writes the CPack configuration.
            build = Path(command[command.index("-B") + 1])
            (build / "pkg").mkdir(parents=True, exist_ok=True)
            (build / "pkg" / "CPackConfig-holoscan-point-cloud.cmake").write_text("")
        if command[0] == "cpack":
            staging = Path(command[command.index("-B") + 1])
            staging.mkdir(parents=True, exist_ok=True)
            (staging / "holoscan-point-cloud_1.0.0_arm64.deb").write_text("deb")

    def package(self):
        return release.package(
            self.root, "point-cloud", "1.0.0", self.root / "dist", self.root / "build"
        )

    def test_builds_the_package_configuration_and_checks_the_deb(self):
        module(self.root, "point-cloud", "1.0.0")
        self.fields = {
            "Package": "holoscan-point-cloud",
            "Version": "1.0.0",
            "Architecture": "arm64",
        }
        deb = self.package()
        self.assertEqual(deb, self.root / "dist" / "holoscan-point-cloud_1.0.0_arm64.deb")
        self.assertTrue(deb.is_file())
        configure = self.commands[0]
        self.assertIn(str(self.root / "modules" / "point-cloud"), configure)
        self.assertIn("-DPKG_holoscan_point_cloud=ON", configure)
        self.assertIn("-DBUILD_TESTING=OFF", configure)
        self.assertEqual(self.commands[2][:2], ["cpack", "--config"])

    def test_build_takes_the_runners_job_limit(self):
        module(self.root, "point-cloud", "1.0.0")
        self.fields = {
            "Package": "holoscan-point-cloud",
            "Version": "1.0.0",
            "Architecture": "arm64",
        }
        with mock.patch.dict(os.environ, {"CI_BUILD_JOBS": "3"}):
            self.package()
        build = self.commands[1]
        self.assertEqual(build[build.index("--parallel") + 1], "3")

    def test_wrong_control_fields_fail(self):
        module(self.root, "point-cloud", "1.0.0")
        self.fields = {
            "Package": "holoscan-point-cloud",
            "Version": "0.9.0",
            "Architecture": "arm64",
        }
        with self.assertRaisesRegex(CiError, "control fields"):
            self.package()

    def test_version_must_match_the_metadata(self):
        module(self.root, "point-cloud", "0.9.0")
        with self.assertRaisesRegex(CiError, "module.version is '0.9.0'"):
            self.package()
        self.assertEqual(self.commands, [])

    def test_builds_against_its_dependencies_installed_first(self):
        module(self.root, "base", "1.0.0")
        module(self.root, "messages", "1.0.0", deps=("base",))
        module(self.root, "point-cloud", "1.0.0", deps=("messages",))
        self.fields = {
            "Package": "holoscan-point-cloud",
            "Version": "1.0.0",
            "Architecture": "arm64",
        }
        self.package()
        prefix = self.root / "build" / "dependencies"
        configures = [c for c in self.commands if c[0] == "cmake" and "-S" in c]
        self.assertEqual(
            [Path(c[c.index("-S") + 1]).name for c in configures],
            ["base", "messages", "point-cloud"],
        )
        for configure in configures[:2]:
            self.assertIn(f"-DCMAKE_INSTALL_PREFIX={prefix}", configure)
            self.assertIn("-DBUILD_TESTING=OFF", configure)
            self.assertFalse(any(a.startswith("-DPKG_") for a in configure))
        self.assertIn(f"-DCMAKE_PREFIX_PATH={prefix}", configures[2])
        # Each dependency is installed before what depends on it is configured.
        installs = [i for i, c in enumerate(self.commands) if c[:2] == ["cmake", "--install"]]
        self.assertEqual(len(installs), 2)
        self.assertLess(installs[-1], self.commands.index(configures[2]))


class ConsumeTest(Fixture):
    def consume(self, folder=None, releases=None):
        commands = []
        with (
            mock.patch.object(release, "run", lambda command, **_: commands.append(command)),
            mock.patch.object(release, "deb_architecture", return_value="amd64"),
            mock.patch.object(release, "fetch", Releases(releases or {})),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            release.consume(
                self.root,
                "point-cloud",
                Path("dist/holoscan-point-cloud_2.0.0_amd64.deb"),
                self.root / "build",
                folder,
            )
        return commands

    def dependent(self):
        module(self.root, "messages", "1.0.0")
        module(self.root, "point-cloud", "2.0.0", deps=("messages",))

    def test_installs_the_dependencies_with_the_module_in_one_call(self):
        self.dependent()
        folder = self.root / "debs"
        folder.mkdir()
        (folder / "holoscan-messages_1.0.0_amd64.deb").write_text("deb")
        commands = self.consume(folder)
        install = next(c for c in commands if c[:2] == ["apt-get", "install"])
        self.assertEqual(
            [Path(path).name for path in install[4:]],
            ["holoscan-messages_1.0.0_amd64.deb", "holoscan-point-cloud_2.0.0_amd64.deb"],
        )
        statuses = [c[-1] for c in commands if c[:2] == ["dpkg", "--status"]]
        self.assertEqual(statuses, ["holoscan-messages", "holoscan-point-cloud"])

    def test_missing_dependency_deb_in_the_folder_fails(self):
        self.dependent()
        (self.root / "debs").mkdir()
        with self.assertRaisesRegex(CiError, "no .*holoscan-messages_1.0.0_amd64.deb"):
            self.consume(self.root / "debs")

    def test_downloads_the_dependencies_and_checks_their_sums(self):
        self.dependent()
        deb = "holoscan-messages_1.0.0_amd64.deb"
        commands = self.consume(
            releases={"messages-v1.0.0": {"SHA256SUMS": sums(deb, data=b"real"), deb: b"real"}}
        )
        downloaded = self.root / "build" / "dependency-debs" / deb
        self.assertEqual(downloaded.read_bytes(), b"real")
        install = next(c for c in commands if c[:2] == ["apt-get", "install"])
        self.assertEqual(install[4], str(downloaded))

    def test_download_with_the_wrong_sum_fails(self):
        self.dependent()
        deb = "holoscan-messages_1.0.0_amd64.deb"
        releases = {"messages-v1.0.0": {"SHA256SUMS": sums(deb, data=b"real"), deb: b"forged"}}
        with self.assertRaisesRegex(CiError, "SHA-256 is not the one SHA256SUMS lists"):
            self.consume(releases=releases)

    def test_unreleased_dependency_fails(self):
        self.dependent()
        with self.assertRaisesRegex(CiError, "messages-v1.0.0/SHA256SUMS: HTTP 404"):
            self.consume()

    def test_installs_the_file_and_builds_the_consumer_without_a_prefix(self):
        module(self.root, "apriltag", "1.0.0")
        commands = []
        with mock.patch.object(release, "run", lambda command, **_: commands.append(command)):
            release.consume(
                self.root, "apriltag", Path("dist/holoscan-apriltag_1.0.0_amd64.deb"), self.root
            )
        install = next(c for c in commands if c[:2] == ["apt-get", "install"])
        self.assertTrue(Path(install[-1]).is_absolute())
        configure = next(c for c in commands if c[0] == "cmake" and "-S" in c)
        self.assertEqual(
            Path(configure[configure.index("-S") + 1]),
            self.root / "modules" / "apriltag" / "tests" / "installed_consumer",
        )
        self.assertFalse(any("CMAKE_PREFIX_PATH" in argument for argument in configure))
        self.assertEqual(commands[-1][0], "ctest")


if __name__ == "__main__":
    unittest.main()
