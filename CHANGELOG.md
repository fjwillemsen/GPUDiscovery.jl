# Changelog
All notable changes to GPUDiscovery.jl are documented in this file.
This project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]
- An Intel GPU is only detected when the `i915` or `xe` kernel driver is bound to it, and `xpu-smi` only counts when
  it lists a device. Before, a node without a usable Intel GPU, such as the login node of a cluster, could be
  detected as oneAPI, so that loading oneAPI.jl failed.

## [0.2.1] - 2026-12-08
- `GPUDiscovery.platform_key(p)` is documented: the canonical name of a platform (`"cuda"`, `"rocm"`, `"oneapi"`,
  `"metal"` or `"cpu"`), the inverse of `GPUDiscovery.platform`.
- The documented functions that are used qualified are declared `public` on Julia 1.11 and later: `Platform`,
  `platform`, `platform_key`, `chosen_platform`, `set_platform!`, `clear_platform!`, `install`, `installed`,
  `installed_version`, `load`, `is_loaded`, `functional`, `current_device`, `system_available`, `package_name`,
  `vendor`, `arraytype_name` and `ka_backend_name`.

## [0.2.0] - 2026-12-08
Merges the improvements made by @fjwillemsen in a fork of [GPUSelect.jl](https://github.com/SimonDanisch/GPUSelect.jl).
- Detects GPUs from the PCI bus (`/sys/bus/pci/devices`), including compute-only accelerators such as the AMD MI250X.
- `detect(check=true)` makes sure that the platform can run code: its package must be installed, load and be
  functional. Otherwise it warns with the reason and falls back to the CPU (or throws with `fallback_to_cpu=false`).
- Added `GPUDiscovery.install`, `installed`, `installed_version`, `functional` and `current_device`.
- `GPUDiscovery.set_platform!` and `clear_platform!` save a platform for the active environment (in its
  `LocalPreferences.toml`), which `detect` returns without detecting.
- Added the supported element types of a platform or device: `known_types` (from a table, without running anything),
  `test_types` (by running kernels, in the KernelAbstractions extension), `float_types`, `integer_types` and
  `TypeSupport`, including `BFloat16`.
- New dependencies: Preferences.jl and TOML.

## [0.1.0] - 2026-12-07
- First release: detects the GPU platform (CUDA, ROCm, oneAPI or Metal) from the operating system, without loading a
  GPU package, with `detect` and `detect_all`. `ENV["GPUDISCOVERY_PLATFORM"]` overrides the detection.
- `list_devices` returns a `DeviceInfo` per device, from the operating system or from the vendor package.
- `ka_backend`, `arraytype` and `select_device!` work with any platform, through package extensions for CUDA.jl,
  AMDGPU.jl, oneAPI.jl, Metal.jl and KernelAbstractions.jl.
