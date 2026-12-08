# SPDX-FileCopyrightText: Copyright (c) 2025-2026 XSigma
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial

"""Regression tests for reproducible CI commands and setup failure handling."""

import contextlib
import importlib.util
import io
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "Scripts"
SPEC = importlib.util.spec_from_file_location("ci_setup", SCRIPTS / "setup.py")
setup = importlib.util.module_from_spec(SPEC)
with patch.object(sys, "path", [str(SCRIPTS), *sys.path]):
    SPEC.loader.exec_module(setup)
Configuration = next(
    value
    for name, value in vars(setup).items()
    if name.endswith("Configuration") and isinstance(value, type)
)
Flags = next(
    value
    for name, value in vars(setup).items()
    if name.endswith("Flags") and isinstance(value, type)
)
cli = setup.cli_helper


class SetupCliTests(unittest.TestCase):
    def setUp(self):
        self.output = contextlib.redirect_stdout(io.StringIO())
        self.output.__enter__()
        self.addCleanup(self.output.__exit__, None, None, None)

    def flags(self, *arguments):
        with patch.object(setup.importlib.util, "find_spec", return_value=object()):
            flags = Flags(setup.parse_args(list(arguments)))
        command = []
        build_type = flags.create_cmake_flags(
            command, flags.requested_build_type or "Release", "Windows"
        )
        return dict(argument[2:].split("=", 1) for argument in command), build_type

    def configuration(self, *arguments):
        with (
            patch.object(setup, "check_dependencies", return_value=[]),
            patch.object(setup, "ErrorLogger"),
        ):
            return Configuration(setup.parse_args(list(arguments)))

    def dispatch(self, arguments):
        return cli.dispatch(arguments, ROOT, Flags, Configuration, setup.parse_args)

    def test_test_label_exclusion_and_memcheck(self):
        with patch.object(
            cli.subprocess, "run", return_value=Mock(returncode=0)
        ) as run:
            self.assertEqual(
                self.dispatch(
                    [
                        "test",
                        "--build-dir",
                        "build",
                        "--exclude-test-label",
                        "Benchmark",
                        "--memcheck",
                    ]
                ),
                0,
            )
        command = run.call_args.args[0]
        self.assertEqual(command[-4:], ["-LE", "Benchmark", "-T", "memcheck"])

    def test_help_does_not_require_optional_packages(self):
        result = subprocess.run(
            [sys.executable, "-B", "-S", str(SCRIPTS / "setup.py"), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Official named options", result.stdout)

    def test_named_options_preserve_arguments_and_exit_status(self):
        arguments = [
            "config",
            "--source-dir",
            "source with spaces",
            "--build-dir",
            "build directory",
            "--prefix-path",
            "C:/SDK Folder;D:/Other",
            "--compiler",
            "default",
        ]
        with patch.object(
            cli.subprocess, "run", return_value=Mock(returncode=0)
        ) as run:
            self.assertEqual(self.dispatch(arguments), 0)
        command = run.call_args.args[0]
        self.assertIn(str(Path("source with spaces").resolve()), command)
        self.assertIn("-DCMAKE_PREFIX_PATH=C:/SDK Folder;D:/Other", command)
        with patch.object(
            cli.subprocess, "run", side_effect=subprocess.CalledProcessError(7, "ctest")
        ):
            self.assertEqual(self.dispatch(["test", "--build-dir", "build"]), 7)

    def test_main_named_mode_does_not_construct_legacy_pipeline(self):
        with (
            patch.object(setup, Configuration.__name__) as constructor,
            patch.object(
                cli.subprocess,
                "run",
                side_effect=subprocess.CalledProcessError(5, "cmake"),
            ),
            patch.object(sys, "argv", ["setup.py", "install", "--build-dir", "build"]),
            self.assertRaises(SystemExit) as error,
        ):
            setup.main()
        self.assertEqual(error.exception.code, 5)
        constructor.assert_not_called()

    def test_raw_build_tool_arguments_are_rejected(self):
        for arguments in (
            ["config", "--", "-DOPTION=ON"],
            ["cmake", "--install", "build"],
        ):
            with (
                self.subTest(arguments=arguments),
                self.assertRaises(SystemExit) as error,
            ):
                self.dispatch(arguments)
            self.assertEqual(error.exception.code, 2)

    def test_parallel_jobs_and_parallel_backend_are_independent(self):
        with patch.object(
            cli.subprocess, "run", return_value=Mock(returncode=0)
        ) as run:
            self.assertEqual(
                self.dispatch(
                    [
                        "config.build",
                        "--compiler",
                        "default",
                        "--parallel",
                        "2",
                        "--enable-parallel",
                        "on",
                    ]
                ),
                0,
            )
        configure, build = [call.args[0] for call in run.call_args_list]
        self.assertIn("-DVECTORIZATION_ENABLE_PARALLEL=ON", configure)
        self.assertEqual(build[-2:], ["--parallel", "2"])
        with patch.object(
            cli.subprocess, "run", return_value=Mock(returncode=0)
        ) as run:
            self.assertEqual(self.dispatch(["config", "--compiler", "default"]), 0)
        self.assertFalse(
            any(
                "VECTORIZATION_ENABLE_PARALLEL=" in value
                for value in run.call_args.args[0]
            )
        )

    def test_requested_phase_failure_stops_pipeline(self):
        for stage in ("test", "cppcheck", "coverage"):
            with self.subTest(stage=stage):
                config = Mock(source_path=ROOT)
                for method in (
                    "config",
                    "build",
                    "test",
                    "cppcheck",
                    "coverage",
                    "spell",
                    "benchmark",
                ):
                    getattr(config, method).return_value = 0
                config.error_logger.has_errors.return_value = False
                getattr(config, stage).return_value = 9
                with (
                    patch.object(setup, Configuration.__name__, return_value=config),
                    patch.object(sys, "argv", ["setup.py", "config.build.test"]),
                    self.assertRaises(SystemExit) as error,
                ):
                    setup.main()
                self.assertNotEqual(error.exception.code, 0)
                if stage == "cppcheck":
                    config.test.assert_not_called()

    def test_ninja_clang_cl_selects_compiler_without_vs_toolset(self):
        with patch.object(setup.platform, "system", return_value="Windows"):
            config = self.configuration("config.ninja.clang-cl")
        values = getattr(config, "_" + Configuration.__name__ + "__value")
        self.assertEqual(values["cmake_generator"], "Ninja")
        self.assertEqual(values["cmake_c_compiler"], "-DCMAKE_C_COMPILER=clang-cl")
        self.assertEqual(values["cmake_cxx_compiler"], "-DCMAKE_CXX_COMPILER=clang-cl")

    def test_configure_separates_paths_and_uses_no_shell(self):
        with patch.object(setup.config_helper.subprocess, "check_call") as run:
            self.assertEqual(
                setup.config_helper.configure_build(
                    "source directory",
                    "build directory",
                    "Ninja",
                    "-DCMAKE_CXX_COMPILER=clang-cl",
                    "-DCMAKE_C_COMPILER=clang-cl",
                    [],
                    "--loglevel=NOTICE",
                    True,
                ),
                0,
            )
        command = run.call_args.args[0]
        self.assertEqual(
            command[1:5], ["-S", "source directory", "-B", "build directory"]
        )
        self.assertFalse(run.call_args.kwargs["shell"])
        self.assertNotIn("-DCMAKE_GENERATOR_TOOLSET=ClangCL", command)

    def test_vs_clang_cl_toolset_is_independent_of_token_order(self):
        for tokens in ("config.vs22.clang-cl", "config.clang-cl.vs22"):
            with (
                self.subTest(tokens=tokens),
                patch.object(setup.platform, "system", return_value="Windows"),
            ):
                config = self.configuration(tokens)
                values = getattr(config, "_" + Configuration.__name__ + "__value")
                with patch.object(setup.config_helper.subprocess, "check_call") as run:
                    setup.config_helper.configure_build(
                        "source",
                        "build",
                        values["cmake_generator"],
                        values["cmake_cxx_compiler"],
                        values["cmake_c_compiler"],
                        [],
                        "--loglevel=NOTICE",
                        False,
                    )
                command = run.call_args.args[0]
                self.assertEqual(command[command.index("-T") + 1], "ClangCL")

    def vs_toolset(
        self, generator, clang_cl, definitions, cuda, v143="14.44", extras=True
    ):
        """Return vs_toolset.select() for a fake CUDA root and Visual Studio instance."""
        toolsets = setup.config_helper.vs_toolset
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            if extras:
                (root / "extras/visual_studio_integration/MSBuildExtensions").mkdir(
                    parents=True
                )
            environment = {
                k: v for k, v in os.environ.items() if k != "CMAKE_GENERATOR_TOOLSET"
            }
            with (
                patch.dict(os.environ, environment, clear=True),
                patch.object(
                    toolsets,
                    "cuda_toolkit",
                    return_value=(root, cuda) if cuda else None,
                ),
                patch.object(toolsets, "v143_tools_version", return_value=v143),
            ):
                toolset = toolsets.select(generator, clang_cl, definitions)
            return toolset.replace(f"cuda={root}", "cuda=ROOT") if toolset else toolset

    def test_visual_studio_cuda_toolset_selection(self):
        cuda = ["-DVECTORIZATION_GPU_BACKEND=cuda"]
        vs26, vs22 = "Visual Studio 18 2026", "Visual Studio 17 2022"
        cases = [
            # VS 2026's STL needs CUDA 13.4+: older toolkits use MSVC 14.44 (v143).
            ((vs26, False, cuda, (13, 2)), {}, "v143,cuda=ROOT"),
            ((vs26, True, cuda, (13, 2)), {}, "ClangCL,version=14.44,cuda=ROOT"),
            ((vs26, False, cuda, (13, 4)), {}, "cuda=ROOT"),
            ((vs26, True, cuda, (13, 4)), {}, "ClangCL,cuda=ROOT"),
            # Without v143 the default stays and CMake explains the mismatch.
            ((vs26, True, cuda, (13, 2)), {"v143": None}, "ClangCL,cuda=ROOT"),
            # The toolkit is pinned only when it ships the MSBuild integration.
            ((vs22, False, cuda, (13, 2)), {"extras": False}, None),
            ((vs22, True, cuda, (12, 6)), {}, "ClangCL,cuda=ROOT"),
            ((vs26, True, [], (13, 2)), {}, "ClangCL"),
            ((vs26, False, cuda, None), {}, None),
            (("Ninja", True, cuda, (13, 2)), {}, None),
        ]
        for arguments, keywords, expected in cases:
            with self.subTest(arguments=arguments, keywords=keywords):
                self.assertEqual(self.vs_toolset(*arguments, **keywords), expected)

    def test_both_setup_modes_pass_the_selected_toolset(self):
        toolsets = setup.config_helper.vs_toolset
        selected = "ClangCL,version=14.44,cuda=C:/CUDA"
        with (
            patch.object(toolsets, "select", return_value=selected) as select,
            patch.object(setup.config_helper.subprocess, "check_call") as run,
        ):
            setup.config_helper.configure_build(
                "source",
                "build",
                "Visual Studio 18 2026",
                "-DCMAKE_CXX_COMPILER=clang-cl",
                "-DCMAKE_C_COMPILER=clang-cl",
                ["-DVECTORIZATION_GPU_BACKEND=cuda"],
                "",
                False,
            )
        select.assert_called_once_with(
            "Visual Studio 18 2026", True, ["-DVECTORIZATION_GPU_BACKEND=cuda"]
        )
        command = run.call_args.args[0]
        self.assertEqual(command[command.index("-T") + 1], selected)
        self.assertFalse(any(a.startswith("-DCMAKE_CXX_COMPILER") for a in command))
        with (
            patch.object(toolsets, "select", return_value=selected) as select,
            patch.object(cli.subprocess, "run", return_value=Mock(returncode=0)) as run,
        ):
            self.dispatch(
                [
                    "config",
                    "--build-dir",
                    "build",
                    "--compiler",
                    "clang-cl",
                    "--generator",
                    "Visual Studio 18 2026",
                    "--gpu-backend",
                    "cuda",
                ]
            )
        self.assertEqual(select.call_args.args[:2], ("Visual Studio 18 2026", True))
        self.assertIn("-DVECTORIZATION_GPU_BACKEND=cuda", select.call_args.args[2])
        command = run.call_args.args[0]
        self.assertEqual(command[command.index("-T") + 1], selected)
        self.assertFalse(any(a.startswith("-DCMAKE_CXX_COMPILER") for a in command))

    def test_build_directory_uses_script_root_and_preserves_existing_files(self):
        original = Path.cwd()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "project with spaces"
            (root / "Scripts").mkdir(parents=True)
            try:
                os.chdir(directory)
                with patch.object(setup, "__file__", str(root / "Scripts/setup.py")):
                    config = self.configuration("config.static")
                self.assertEqual(config.source_path, root.resolve())
                values = getattr(config, "_" + Configuration.__name__ + "__value")
                build = root / values["build_folder"]
                build.mkdir()
                (build / "keep.txt").write_text("keep", encoding="utf-8")
                self.assertEqual(Path(config.move_to_build_folder()), build.resolve())
                self.assertEqual(
                    (build / "keep.txt").read_text(encoding="utf-8"), "keep"
                )
            finally:
                os.chdir(original)

    def test_explicit_release_is_respected_with_instrumentation(self):
        _, build_type = self.flags("config.release.coverage")
        self.assertEqual(build_type, "Release")

    def test_relwithdebinfo_retains_cmake_spelling(self):
        _, build_type = self.flags("config.relwithdebinfo")
        self.assertEqual(build_type, "RelWithDebInfo")

    def test_named_cache_options_reach_cmake(self):
        with patch.object(
            cli.subprocess, "run", return_value=Mock(returncode=0)
        ) as run:
            self.assertEqual(
                self.dispatch(
                    [
                        "config",
                        "--compiler",
                        "default",
                        "--cache",
                        "on",
                        "--cache-backend",
                        "buildcache",
                        "--icecc",
                        "on",
                    ]
                ),
                0,
            )
        command = run.call_args.args[0]
        for definition in (
            "-DVECTORIZATION_CACHE_BACKEND=buildcache",
            "-DVECTORIZATION_ENABLE_CACHE=ON",
            "-DVECTORIZATION_ENABLE_ICECC=ON",
        ):
            self.assertIn(definition, command)

    def test_combined_sanitizers_are_not_lost(self):
        values, _ = self.flags("config", "--sanitizer.address", "--sanitizer.undefined")
        self.assertEqual(values["VECTORIZATION_SANITIZER_TYPE"], "address,undefined")

    def test_cache_verification_requires_real_hits(self):
        with tempfile.TemporaryDirectory() as directory:
            results = [
                Mock(stdout="buildcache clang -c test.cpp"),
                Mock(),
                Mock(),
                Mock(stdout="Direct hits: 0\nLocal hits: 0\nRemote hits: 0\n"),
            ]
            with patch.object(cli.subprocess, "run", side_effect=results):
                self.assertEqual(
                    self.dispatch(
                        [
                            "verifycache",
                            "--build-dir",
                            directory,
                            "--target",
                            "Library",
                        ]
                    ),
                    1,
                )
            results[-1] = Mock(stdout="Direct hits: 2\n")
            with patch.object(cli.subprocess, "run", side_effect=results):
                self.assertEqual(
                    self.dispatch(
                        [
                            "verifycache",
                            "--build-dir",
                            directory,
                            "--target",
                            "Library",
                        ]
                    ),
                    0,
                )

    def test_toolchain_verification_rejects_a_mislabeled_compiler(self):
        with tempfile.TemporaryDirectory() as directory:
            build = Path(directory)
            (build / "CMakeCache.txt").write_text(
                "CMAKE_GENERATOR:INTERNAL=Ninja\n", encoding="utf-8"
            )
            compiler = build / "CMakeFiles/4.1/CMakeCXXCompiler.cmake"
            compiler.parent.mkdir(parents=True)
            compiler.write_text('set(CMAKE_CXX_COMPILER_ID "MSVC")\n', encoding="utf-8")
            self.assertEqual(
                self.dispatch(
                    [
                        "verifytoolchain",
                        "--build-dir",
                        directory,
                        "--compiler",
                        "clang",
                    ]
                ),
                1,
            )
            self.assertEqual(
                self.dispatch(
                    ["verifytoolchain", "--build-dir", directory, "--compiler", "msvc"]
                ),
                0,
            )

    def test_named_bazel_commands_preserve_target_filters_and_failures(self):
        arguments = [
            "test",
            "--target",
            "//Testing/...",
            "--test-output",
            "errors",
            "--cpu-backend",
            "no",
        ]
        with (
            patch.object(cli.shutil, "which", return_value="bazel"),
            patch.object(cli.subprocess, "run", return_value=Mock(returncode=0)) as run,
        ):
            self.assertEqual(cli.dispatch_bazel(arguments, root=ROOT), 0)
        run.assert_called_once_with(
            [
                "bazel",
                "test",
                "--define=vectorization_cpu_backend=no",
                "--test_output=errors",
                "--",
                "//Testing/...",
            ],
            check=True,
            cwd=ROOT,
        )
        with (
            patch.object(cli.shutil, "which", return_value="bazel"),
            patch.object(
                cli.subprocess,
                "run",
                side_effect=subprocess.CalledProcessError(4, "bazel"),
            ),
        ):
            self.assertEqual(cli.dispatch_bazel(arguments, root=ROOT), 4)


if __name__ == "__main__":
    unittest.main()
