"""
    GPUDiscovery

Detect which GPU platform (CUDA, ROCm, oneAPI, Metal) is available on this machine and query
its devices through one interface, without depending on any GPU package.

```julia
using GPUDiscovery
platform = detect()          # e.g. CUDAPlatform(); errors if several GPU platforms are present
list_devices(platform)            # Vector{DeviceInfo}
```

Detection only uses the operating system (sysfs, `nvidia-smi`, ...). Richer device details, the
KernelAbstractions backend and the array type become available once the vendor package
(CUDA.jl, AMDGPU.jl, oneAPI.jl or Metal.jl) is loaded, either by `using` it yourself or with
[`GPUDiscovery.load`](@ref). This works through package extensions, so those packages are never
hard dependencies. [`known_types`](@ref) tells which element types (`Float16`, `BFloat16`, ...)
a platform or device supports in kernels, and [`test_types`](@ref) finds out by running kernels.
"""
module GPUDiscovery

import Preferences
import TOML

export detect, detect_all, list_devices, DeviceInfo, ka_backend, arraytype, select_device!
export CUDAPlatform, ROCmPlatform, oneAPIPlatform, MetalPlatform, CPUPlatform
export known_types, test_types, float_types, integer_types, TypeSupport

include("platforms.jl")
include("deviceinfo.jl")
include("system.jl")
include("detection.jl")
include("interface.jl")
include("install.jl")
include("types.jl")

end # module
