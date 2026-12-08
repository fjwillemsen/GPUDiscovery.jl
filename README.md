[![Build Status](https://github.com/fjwillemsen/GPUDiscovery.jl/actions/workflows/Test.yml/badge.svg)](https://github.com/fjwillemsen/GPUDiscovery.jl/actions/workflows/Test.yml)
<!-- [![Downloads](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fjuliapkgstats.com%2Fapi%2Fv1%2Fmonthly_downloads%2FGPUDiscovery&query=total_requests&suffix=%2Fmonth&label=Downloads)](https://juliapkgstats.com/pkg/GPUDiscovery) -->

# GPUDiscovery.jl

Tired of manually adjusting which backend and array type your Julia kernels use when switching GPUs?
Use the light-weight `GPUDiscovery.jl` package to easily find out which GPU platform a machine has (NVIDIA/CUDA, AMD/ROCm, Intel/oneAPI or Apple/Metal) and query its devices through one interface. It also tells you which element types (`Float16`, `BFloat16`, `Int128`, ...) work in kernels on that platform, for example to automate mixed-precision tuning. GPUDiscovery depends on no GPU package: CUDA.jl, AMDGPU.jl, oneAPI.jl, Metal.jl and KernelAbstractions.jl are optional, through package extensions. Its only dependency outside the standard library is Preferences.jl.

### Before and after

Without GPUDiscovery, portable KernelAbstractions code usually needs a hand-set switch per machine:

```julia
DEV = :NVIDIA  # edit this for every machine

if DEV == :NVIDIA
    using CUDA
    ArrayKA = CUDA.CuArray
    Backend = CUDA.CUDABackend()
    println("GPU Device: ", CUDA.name(CUDA.device()))
elseif DEV == :AMD
    using AMDGPU
    ArrayKA = AMDGPU.ROCArray
    Backend = AMDGPU.ROCBackend()
elseif DEV == :Metal
    using Metal
    ArrayKA = Metal.MtlArray
    Backend = Metal.MetalBackend()
elseif DEV == :CPU
    ArrayKA = Array
    Backend = CPU()
    @warn "Using CPU backend. This will be very slow."
else
    error("Unknown DEV = $DEV. Use :NVIDIA, :AMD, :Metal, or :CPU.")
end
```

With GPUDiscovery, the same code works on every machine:

```julia
using GPUDiscovery

platform = detect(check=true)   # finds a working GPU, or falls back to the CPU
ArrayKA  = arraytype(platform)  # CuArray, ROCArray, oneArray, MtlArray or Array
Backend  = ka_backend(platform) # CUDABackend(), ROCBackend(), oneAPIBackend(), MetalBackend() or CPU()
println("Device: ", first(list_devices(platform)).name)
platform isa CPUPlatform && @warn "No GPU found, using the CPU backend. This will be very slow."
```

`detect(check=true)`, `arraytype` and `ka_backend` load the matching package (CUDA.jl, AMDGPU.jl,
...) for you, so it only needs to be installed in the active environment. Run
`GPUDiscovery.install()` once to install the package that the detected GPU needs. To force a
platform, for example on a machine with both an NVIDIA and an AMD GPU, see
[Choosing a platform](#choosing-a-platform).

## Detection

`detect()` returns the one GPU platform on the machine. It:

- throws an error if more than one GPU platform is found (`detect_all()` lists them all);
- returns `CPUPlatform()` if no GPU is found (`detect(fallback_to_cpu=false)` throws instead);
- uses the platform you chose, if any, without detecting (see below).

Detection uses the operating system only, so it is fast and never loads a GPU package:

| platform | detected by |
|:--|:--|
| CUDA   | `nvidia-smi`, or an NVIDIA GPU on the Linux PCI bus |
| ROCm   | an AMD GPU on the Linux PCI bus plus `/dev/kfd`, or `rocm-smi` / `amd-smi` |
| oneAPI | an Intel GPU on the Linux PCI bus with the `i915` or `xe` driver, or a device listed by `xpu-smi`. Only reported if there is no NVIDIA or AMD GPU, because integrated Intel GPUs sit next to most discrete GPUs |
| Metal  | macOS on Apple Silicon |

On Linux, the PCI bus (`/sys/bus/pci/devices`) is read directly, so GPUs are found without a GPU
driver or display driver. Both display controllers and processing accelerators count, so
compute-only GPUs such as the AMD Instinct series are found too.

### Checking that the GPU works

Hardware is not enough to run code: the package must be installed, and it must work with the
installed driver. A GPU package can load without a working GPU, for example on a login node or
with a broken driver installation, and then fail on first use. `detect(check=true)` catches
this: it loads the package and asks it (e.g. `CUDA.functional()`). If the platform cannot be
used, it warns with the reason and returns `CPUPlatform()` (or throws with
`fallback_to_cpu=false`):

```
┌ Warning: ROCmPlatform() needs AMDGPU.jl, which is not installed in the active environment.
│ Install it with `GPUDiscovery.install(ROCmPlatform())`. Falling back to the CPU.
```

`GPUDiscovery.functional(p)` and `GPUDiscovery.installed(p)` answer the same questions separately.
`GPUDiscovery.install(p = detect())` adds the platform's package to the active environment with
`Pkg.add`; it is never called automatically.

### Choosing a platform

To skip detection, in order of precedence:

- set `ENV["GPUDISCOVERY_PLATFORM"]` (e.g. `"cuda"`, `"amd"`, `"intel"`, `"metal"` or `"cpu"`);
- save a platform for the active environment with `GPUDiscovery.set_platform!(ROCmPlatform())`
  (stored in its `LocalPreferences.toml`; undo with `GPUDiscovery.clear_platform!()`);
- or pass a platform directly to the functions below, e.g. `GPUDiscovery.platform("amd")`.

`GPUDiscovery.platform_key(p)` gives the canonical name of a platform (`"cuda"`, `"rocm"`,
`"oneapi"`, `"metal"` or `"cpu"`), which `GPUDiscovery.platform` and the environment variable
accept. Use it to name the platform elsewhere, e.g. in a configuration file or another language.

## Device details

`list_devices(p)` returns a `DeviceInfo` per device, with these fields (`nothing` if unknown):
`platform`, `index` (1-based), `name`, `total_memory` (bytes), `max_threads_per_block`,
`compute_units`, `capability`, `uuid`, `pci_bus_id` and `source`.

Without the vendor package loaded, the details come from the operating system (`source = :system`).
Once the vendor package is loaded (`using CUDA`, or `GPUDiscovery.load(p)`), `list_devices` asks it
instead, which fills in more fields (`source = :package`). You can choose with the `query` keyword:

```julia
list_devices(p; query=:system)    # OS tools only, never loads a GPU package
list_devices(p; query=:package)   # load the vendor package and ask it
```

On Apple Silicon, `total_memory` is the physical (unified) memory from the system, and Metal's
recommended maximum working set size from the package.

## Running code on the detected platform

These functions load the vendor package when needed. It must be installed in the active
environment (see `GPUDiscovery.install`).

```julia
p = detect(check=true)
backend = ka_backend(p)      # CUDABackend(), ROCBackend(), oneAPIBackend(), MetalBackend() or CPU()
AT = arraytype(p)            # CuArray, ROCArray, oneArray, MtlArray or Array
select_device!(p, 2)         # 1-based for every platform, including CUDA
GPUDiscovery.current_device(p)   # 2
x = AT(rand(Float32, 1024))
```

Other helpers: `GPUDiscovery.package_name(p)`, `GPUDiscovery.vendor(p)`,
`GPUDiscovery.is_loaded(p)`, `GPUDiscovery.installed_version(p)`.

## Supported element types

Which element types work in kernels differs per platform, package version and device: Apple
GPUs have no `Float64`, `BFloat16` needs an Ampere or newer NVIDIA GPU, and Intel GPUs cannot
use 128-bit integers. GPUDiscovery answers this in two ways.

**From a lookup table**, instantly and without loading anything:

```julia
julia> known_types(MetalPlatform())
Metal supports: Float16, Float32, Int8, Int16, Int32, Int64, UInt8, UInt16, UInt32, UInt64
  Float64 not supported: Apple GPUs have no Float64
  Int128 not supported: Metal has no 128-bit integers
  UInt128 not supported: Metal has no 128-bit integers
  BFloat16 depends on device: needs Metal 3.1 (macOS 14) or newer

julia> known_types(first(list_devices()))   # decides device-dependent types for this device
```

The table applies to the installed version of the package (pass `version` to ask about another).
Types that depend on the device are decided from the details in `list_devices`, still without
loading the GPU package: for example `BFloat16` from the compute capability that `nvidia-smi`
reports, or `Float64` from the Intel GPU's name. When the details do not tell, the type is listed
as depending on the device. Types the table has no entry for are listed as unknown.

**By testing on the device**, which is exact but loads the package and takes a few seconds:

```julia
julia> test_types()                # or test_types(p; device=2), or test_types(device_info)
Metal v1.13.0 device 1 supports: Float16, BFloat16, Float32, Int8, Int16, Int32, Int64, UInt8, UInt16, UInt32, UInt64
  Float64 not supported: backend reports no Float64 support
  Int128 not supported: Metal does not support Int128 values, try using Int64 instead
  UInt128 not supported: Metal does not support UInt128 values, try using UInt64 instead
```

`test_types` runs a small KernelAbstractions kernel per type (KernelAbstractions.jl must be
installed). A few types crash the compiler instead of failing with an error (`Int128` with
oneAPI.jl); those are taken from the table instead of tested, unless you pass
`skip_crashing=false`. `BFloat16` is only tested when BFloat16s.jl is loaded.

**As Julia types**, for example to tune or run a kernel in every precision the platform has:

```julia
for T in float_types()             # e.g. [Float16, Float32, Float64]
    run_kernel(T)
end
float_types(p; certain=true)       # only what the table says always works
integer_types(test_types())        # exactly what passed on this device
```

`float_types` and `integer_types` take a platform, a device or a result of `known_types` /
`test_types`. From the table, they return every type that may work, including device-dependent
and unknown ones, and leave it to you (or `test_types`) to find out what works on your device;
`certain=true` returns only the types known to work.

## Testing on a GPU

`Pkg.test()` runs without any GPU package. To also test the platform of your machine (device
queries, device selection, and whether the type table agrees with `test_types`), install its
package in a separate environment:

```julia
using Pkg
Pkg.activate(temp=true)
Pkg.develop(path=".")   # from the GPUDiscovery.jl folder
Pkg.add(["Metal", "KernelAbstractions", "Test", "Aqua"])   # or CUDA, AMDGPU, oneAPI
include("test/runtests.jl")
```

Do not `add` a GPU package to GPUDiscovery's own project: that turns it from a weak dependency
(package extension) into a hard one, which the Aqua tests then report as a stale dependency.

### Intel GPUs with the system's driver

oneAPI.jl ships its own Intel compute runtime. On systems where that runtime does not work with
the installed kernel driver (for example a Data Center GPU Max node whose bundled runtime aborts
in `zeInit`), point oneAPI.jl at the system's runtime instead. This needs a few extra steps:

1. Use a named environment, not a temporary one, and put a `LocalPreferences.toml` in its folder
   that points to the system libraries (adjust the paths to your system):

   ```toml
   [NEO_jll]
   libze_intel_gpu_path = "/lib64/libze_intel_gpu.so.1"
   libigdrcl_path = "/lib64/intel-opencl/libigdrcl.so"

   [libigc_jll]
   libigc_path = "/lib64/libigc.so"
   libiga_path = "/lib64/libiga64.so"
   libigdfcl_path = "/lib64/libigdfcl.so"
   ```

2. Set up the environment, precompile, check and test, in a clean `LD_LIBRARY_PATH`:

   ```sh
   E=gpudiscovery-env   # folder with the LocalPreferences.toml above
   export ONEAPI_LTS=1
   env -u LD_LIBRARY_PATH julia --project=$E -e 'using Pkg; Pkg.develop(path="GPUDiscovery.jl");
       Pkg.add(["oneAPI", "KernelAbstractions", "Test", "Aqua"]); Pkg.precompile()'
   env -u LD_LIBRARY_PATH julia --project=$E -e 'using oneAPI; oneAPI.versioninfo()'
   env -u LD_LIBRARY_PATH julia --project=$E GPUDiscovery.jl/test/runtests.jl
   ```

Why each step is needed:

- **`LocalPreferences.toml` in the environment:** preferences apply per environment. For the
  same reason, run `runtests.jl` directly instead of `Pkg.test`, which creates a new temporary
  environment without these preferences and so brings back the bundled runtime.
- **`ONEAPI_LTS=1`:** turns on oneAPI.jl's workarounds for Intel's long-term-support runtime,
  which systems with GPU Max cards often have. If the tests also pass without it, leave it out.
- **`Pkg.precompile()` before loading oneAPI.jl:** loading it puts the system library folder on
  `LD_LIBRARY_PATH` for child processes, so precompiling afterwards can pick up the wrong
  libraries (such as SPIRV-Tools).
- **`env -u LD_LIBRARY_PATH`:** keeps modules or conda from mixing in other libraries.

`oneAPI.versioninfo()` should list the system paths (e.g. `/lib64`) and your GPUs; if it shows
`.julia/artifacts` paths, the preferences were not picked up. The tests skip `Int128` and
`UInt128` in `test_types` on oneAPI.jl, because they crash the SPIR-V translator.

## Acknowledgements

The automatic package installation portion builds on [GPUSelect.jl](https://github.com/SimonDanisch/GPUSelect.jl) by Simon Danisch and ReynKo, also MIT-licensed.
