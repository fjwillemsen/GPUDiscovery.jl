# Which element types a platform supports in kernels: a lookup table (`known_types`), and
# testing on a device (`test_types`, implemented in the KernelAbstractions extension).

# Element types GPUDiscovery reports on, by name so that BFloat16 needs no package.
const TYPE_NAMES = (:Float16, :BFloat16, :Float32, :Float64,
                    :Int8, :Int16, :Int32, :Int64, :Int128,
                    :UInt8, :UInt16, :UInt32, :UInt64, :UInt128)

"""
    TypeSupport

Which element types a platform can store and compute with in a KernelAbstractions kernel.
[`known_types`](@ref) fills it from GPUDiscovery's lookup table, [`test_types`](@ref) by running
kernels on a device. Types are given by name (`:Float64`, `:BFloat16`, ...). Use `T in ts` or
`:T in ts` to check one type, and [`float_types`](@ref) / [`integer_types`](@ref) to get them as
Julia types.

| field              | meaning                                                                   |
|:-------------------|:--------------------------------------------------------------------------|
| `platform`         | the [`Platform`](@ref)                                                    |
| `version`          | package version it applies to (KernelAbstractions for the CPU), or `nothing` if unknown |
| `device`           | 1-based index of the device it applies to, or `nothing` for the platform in general |
| `source`           | `:table` from [`known_types`](@ref), `:test` from [`test_types`](@ref)    |
| `supported`        | types that work                                                           |
| `unsupported`      | `type => reason` for types that do not work                               |
| `device_dependent` | `type => condition` for types that work on some devices only (table only) |
| `unknown`          | table: types without an entry, use `test_types` for those; test: types not tested (BFloat16 without BFloat16s.jl loaded) |
"""
struct TypeSupport
    platform::Platform
    version::Union{VersionNumber,Nothing}
    device::Union{Int,Nothing}
    source::Symbol
    supported::Vector{Symbol}
    unsupported::Vector{Pair{Symbol,String}}
    device_dependent::Vector{Pair{Symbol,String}}
    unknown::Vector{Symbol}
end

Base.in(T::Symbol, ts::TypeSupport) = T in ts.supported
Base.in(T::Type, ts::TypeSupport) = nameof(T) in ts.supported

function Base.show(io::IO, ::MIME"text/plain", ts::TypeSupport)
    name = pkgid(ts.platform).name
    print(io, ts.platform isa CPUPlatform ? "CPU (KernelAbstractions" : name,
          ts.version === nothing ? "" : " v$(ts.version)", ts.platform isa CPUPlatform ? ")" : "")
    ts.device === nothing || print(io, " device ", ts.device)
    print(io, " supports: ", isempty(ts.supported) ? "none" : join(ts.supported, ", "))
    for (label, list) in (("not supported", ts.unsupported), ("depends on device", ts.device_dependent))
        for (T, why) in list
            print(io, "\n  ", T, " ", label, ": ", why)
        end
    end
    if ts.source === :table
        isempty(ts.unknown) || print(io, "\n  unknown (run test_types to find out): ", join(ts.unknown, ", "))
    else
        for T in ts.unknown
            print(io, "\n  ", T, " not tested", T === :BFloat16 ? ": run `using BFloat16s` first" : "")
        end
    end
end

# ---------------------------------------------------------------------------------------------
# Lookup table
# ---------------------------------------------------------------------------------------------

struct TypeRule
    platform::Platform
    types::Vector{Symbol}
    status::Symbol                          # :supported, :unsupported or :device
    from::Union{VersionNumber,Nothing}      # first package version the rule applies to
    until::Union{VersionNumber,Nothing}     # first version it no longer applies to
    note::String
    crashes::Bool                           # trying the type kills the process, so test_types skips it
    check::Union{Function,Nothing}          # :device rules: DeviceInfo -> true, false or nothing (can't tell)
end
TypeRule(p, types, status, note=""; from=nothing, until=nothing, crashes=false, check=nothing) =
    TypeRule(p, collect(Symbol, types), status, from, until, note, crashes, check)

const INTS_8_64 = (:Int8, :Int16, :Int32, :Int64, :UInt8, :UInt16, :UInt32, :UInt64)
const INTS_128 = (:Int128, :UInt128)

# Device checks for the :device rules. They return `nothing` when the device information does
# not tell, so that the type stays device-dependent.
cuda_bf16(d) = d.capability isa VersionNumber ? d.capability >= v"8.0" : nothing
metal_bf16(_) = (v = macos_version(); v === nothing ? nothing : v >= v"14")
intel_max(d) = occursin("Data Center GPU Max", d.name) ? true : nothing
intel_fp64(d) = occursin("Data Center GPU Max", d.name) ? true : occursin(r"\bArc\b", d.name) ? false : nothing

# The first rule that matches a platform, type and version wins. Only add entries that are
# documented by the vendor package or were checked with `test_types`; anything else stays unknown.
const TYPE_RULES = TypeRule[
    TypeRule(CUDAPlatform(), (:Float16, :Float32, :Float64, INTS_8_64...), :supported),
    TypeRule(CUDAPlatform(), INTS_128, :supported; from=v"6.5.1"),   # checked with test_types on CUDA.jl 6.5.1
    TypeRule(CUDAPlatform(), (:BFloat16,), :device, "native arithmetic needs compute capability 8.0 (Ampere) or newer"; check=cuda_bf16),

    TypeRule(ROCmPlatform(), (:Float16, :Float32, :Float64, INTS_8_64...), :supported),
    TypeRule(ROCmPlatform(), (:BFloat16, INTS_128...), :supported; from=v"2.13.1"),   # checked with test_types on AMDGPU.jl 2.13.1 (MI250X)

    TypeRule(MetalPlatform(), (:Float16, :Float32, INTS_8_64...), :supported),
    TypeRule(MetalPlatform(), (:Float64,), :unsupported, "Apple GPUs have no Float64"),
    TypeRule(MetalPlatform(), INTS_128, :unsupported, "Metal has no 128-bit integers"),
    TypeRule(MetalPlatform(), (:BFloat16,), :device, "needs Metal 3.1 (macOS 14) or newer"; check=metal_bf16),

    TypeRule(oneAPIPlatform(), (:Float32, INTS_8_64...), :supported),
    TypeRule(oneAPIPlatform(), (:Float16,), :device, "the device must report FP16 support"; check=intel_max),
    TypeRule(oneAPIPlatform(), (:Float64,), :device, "not on Intel Arc (Alchemist) and most integrated GPUs; available on Data Center GPU Max"; check=intel_fp64),
    TypeRule(oneAPIPlatform(), (:BFloat16,), :unsupported, "kernel arithmetic does not compile (InvalidIRError: unsupported use of bfloat value)"; from=v"2.10.0"),   # checked on oneAPI.jl 2.10.0 (Max 1550)
    TypeRule(oneAPIPlatform(), (:BFloat16,), :device, "the device must support the bfloat16 conversions extension"),
    TypeRule(oneAPIPlatform(), INTS_128, :unsupported, "SPIR-V has no 128-bit integers; the translator crashes on them"; from=v"2.10.0", crashes=true),   # segfault in libllvm_spirv, checked on oneAPI.jl 2.10.0 (Max 1550)

    # KernelAbstractions 0.9 runs CPU kernels as native Julia code; 0.10 compiles them to SPIR-V for POCL.
    TypeRule(CPUPlatform(), (:Float16, :Float32, :Float64, INTS_8_64...), :supported),
    TypeRule(CPUPlatform(), (:BFloat16,), :supported, "with BFloat16s.jl"),
    TypeRule(CPUPlatform(), INTS_128, :supported; until=v"0.10"),
    TypeRule(CPUPlatform(), INTS_128, :unsupported, "the SPIR-V back-end has no 128-bit integers"; from=v"0.10"),
]

function rule_applies(r::TypeRule, p::Platform, version)
    r.platform == p || return false
    version === nothing && return r.until === nothing   # version unknown: assume the latest release
    return (r.from === nothing || version >= r.from) && (r.until === nothing || version < r.until)
end

find_rule(p, T, version) = (i = findfirst(r -> T in r.types && rule_applies(r, p, version), TYPE_RULES);
                            i === nothing ? nothing : TYPE_RULES[i])

"""
    known_types(p::Platform = detect(); version = installed_version(p)) -> TypeSupport
    known_types(d::DeviceInfo; version = installed_version(d.platform)) -> TypeSupport

Look up which element types platform `p` supports in kernels, from a table in GPUDiscovery.
Nothing is loaded, compiled or run, so this is instant and works before the package is installed.

`version` is the version of the platform's package (KernelAbstractions for the CPU) that the
answer applies to. It defaults to the installed one; with `version=nothing` the table assumes
the latest release.

Some types depend on the device, such as `Float64` on Intel GPUs. For a platform, these are
listed in `device_dependent` with the condition. For a device from [`list_devices`](@ref), they
are decided from its details where possible, e.g. `BFloat16` from the compute capability that
`nvidia-smi` reports, so still without loading CUDA.jl. Types the table has no entry for are
listed in `unknown`. Use [`test_types`](@ref) to find out for certain on a device.

```julia
julia> known_types(MetalPlatform())
Metal supports: Float16, Float32, Int8, Int16, Int32, Int64, UInt8, UInt16, UInt32, UInt64
  Float64 not supported: Apple GPUs have no Float64
  Int128 not supported: Metal has no 128-bit integers
  UInt128 not supported: Metal has no 128-bit integers
  BFloat16 depends on device: needs Metal 3.1 (macOS 14) or newer

julia> :BFloat16 in known_types(first(list_devices(CUDAPlatform())))   # on an A100
true
```
"""
known_types(p::Platform=detect(); version=installed_version(p)) = _known_types(p, version, nothing)
known_types(d::DeviceInfo; version=installed_version(d.platform)) = _known_types(d.platform, version, d)

function _known_types(p::Platform, version, d::Union{DeviceInfo,Nothing})
    version = version === nothing ? nothing : VersionNumber(version)
    supported, unsupported, device_dependent, unknown = Symbol[], Pair{Symbol,String}[], Pair{Symbol,String}[], Symbol[]
    for T in TYPE_NAMES
        r = find_rule(p, T, version)
        if r === nothing
            push!(unknown, T)
        elseif r.status === :supported
            push!(supported, T)
        elseif r.status === :unsupported
            push!(unsupported, T => r.note)
        else
            works = d === nothing || r.check === nothing ? nothing : r.check(d)
            works === true ? push!(supported, T) :
            works === false ? push!(unsupported, T => r.note) : push!(device_dependent, T => r.note)
        end
    end
    return TypeSupport(p, version, d === nothing ? nothing : d.index, :table,
                       supported, unsupported, device_dependent, unknown)
end

# Types whose test would crash the process with this package version, with the reason.
function crashing_types(p::Platform, version)
    out = Dict{Symbol,String}()
    for T in TYPE_NAMES
        r = find_rule(p, T, version)
        r !== nothing && r.crashes && (out[T] = r.note)
    end
    return out
end

# ---------------------------------------------------------------------------------------------
# Testing on a device
# ---------------------------------------------------------------------------------------------

const BFLOAT16S_ID = Base.PkgId(Base.UUID("ab4f0b2a-ad5b-11e8-123f-65d77653426b"), "BFloat16s")

# BFloat16 arithmetic comes from BFloat16s.jl. CUDA.jl, AMDGPU.jl and Metal.jl load it, so use
# it whenever it is loaded, without making it a dependency.
function bfloat16_type()
    m = get(Base.loaded_modules, BFLOAT16S_ID, nothing)
    return m === nothing ? nothing : getfield(m, :BFloat16)
end

"""
    candidate_types() -> Vector{DataType}

The element types [`test_types`](@ref) tests by default: `Float16`, `BFloat16` (when
BFloat16s.jl is loaded), `Float32`, `Float64`, and the signed and unsigned integers from 8
to 128 bits.
"""
function candidate_types()
    bf16 = bfloat16_type()
    return DataType[T === :BFloat16 ? bf16 : getfield(Base, T) for T in TYPE_NAMES
                    if T !== :BFloat16 || bf16 !== nothing]
end

# One-line summary of an error. Compiler errors such as InvalidIRError put the cause on a
# later "Reason:" line, after a long method signature, so prefer that line.
function first_line(e)
    lines = strip.(split(strip(sprint(showerror, e)), '\n'))
    i = findfirst(l -> startswith(l, "Reason:"), lines)
    line = i === nothing ? first(lines) : string(nameof(typeof(e)), ": ", strip(chopprefix(lines[i], "Reason:")))
    return length(line) > 200 ? first(line, 200) * "…" : String(line)
end

"""
    test_types(p::Platform = detect(); device=nothing, types=nothing, skip_crashing=true) -> TypeSupport
    test_types(d::DeviceInfo; types=nothing, skip_crashing=true) -> TypeSupport

Find out which element types a device supports by trying them. For every type in `types`
(default: [`candidate_types()`](@ref)), this compiles and runs a small KernelAbstractions kernel
that stores, multiplies, adds and reads back values. A type is supported when that works and
gives the right result.

The answer reflects the installed package version, the driver and the device, which
[`known_types`](@ref) can only approximate. It loads the platform's package and
KernelAbstractions.jl (both must be installed) and takes a few seconds, since each type compiles
its own kernel, so use `known_types` when the table answers your question.

BFloat16 is tested only when BFloat16s.jl is loaded (`using BFloat16s`); otherwise it is listed
as not tested. CUDA.jl, AMDGPU.jl and Metal.jl load it themselves, oneAPI.jl does not.

`device` is the 1-based device index (see [`list_devices`](@ref)); by default the current device
is tested. The current device is restored afterwards.

A few types crash the compiler instead of failing with an error, which kills the Julia process
(e.g. `Int128` with oneAPI). Types the table marks as crashing for this package version are not
tested but reported with the table's reason; pass `skip_crashing=false` to test them anyway. All
other types are always tested, so a fix in a newer package version shows up here before the
table knows about it.

```julia
julia> test_types(MetalPlatform())
Metal v1.12.1 device 1 supports: Float16, BFloat16, Float32, Int8, Int16, Int32, Int64, UInt8, UInt16, UInt32, UInt64
  Float64 not supported: backend reports no Float64 support
  Int128 not supported: Metal does not support Int128 values, try using Int64 instead
  UInt128 not supported: Metal does not support UInt128 values, try using UInt64 instead
```
"""
function test_types(p::Platform=detect(); device::Union{Integer,Nothing}=nothing, types=nothing,
                    skip_crashing::Bool=true)
    load(p)
    functional(p) || error("$(pkgid(p).name).jl is installed but not functional on this system.")
    is_loaded(CPUPlatform()) || load(CPUPlatform())   # KernelAbstractions, for the kernel
    return Base.invokelatest(_test_types, p, device === nothing ? nothing : Int(device), types, skip_crashing)::TypeSupport
end
test_types(d::DeviceInfo; types=nothing, skip_crashing::Bool=true) =
    test_types(d.platform; device=d.index, types, skip_crashing)

# ---------------------------------------------------------------------------------------------
# Element types as Julia types, e.g. for mixed-precision tuning
# ---------------------------------------------------------------------------------------------

# The Julia type for a type name, or nothing for BFloat16 when BFloat16s.jl is not loaded.
type_from_name(T::Symbol) = T === :BFloat16 ? bfloat16_type() : getfield(Base, T)

function types_of_kind(ts::TypeSupport, ::Type{K}, certain::Bool) where {K}
    names = copy(ts.supported)
    # A table result also lists what may work: device-dependent types and types without an
    # entry. A test result is exact (its `unknown` only holds types it could not test).
    if !certain && ts.source === :table
        append!(names, first.(ts.device_dependent), ts.unknown)
    end
    out = DataType[]
    for T in TYPE_NAMES   # keeps the order from low to high precision
        T in names || continue
        t = type_from_name(T)
        t !== nothing && t <: K && push!(out, t)
    end
    return out
end

"""
    float_types(x = detect(); certain=false) -> Vector{DataType}

The floating-point element types that work in kernels, from low to high precision: a subset of
`[Float16, BFloat16, Float32, Float64]`. `x` is a [`TypeSupport`](@ref), or a [`Platform`](@ref)
or [`DeviceInfo`](@ref) to look up with [`known_types`](@ref).

- From the table (`known_types`), this is every type that may be supported: all types except
  the ones the table knows do not work, so including types that depend on the device or that
  the table has no entry for. Pass `certain=true` for only the types the table says work.
  Pass a device instead of a platform to decide device-dependent types where possible.
- From [`test_types`](@ref), these are exactly the types that passed on the device.

`BFloat16` is only returned when BFloat16s.jl is loaded, since that package provides the type.

```julia
julia> float_types(oneAPIPlatform())
3-element Vector{DataType}:
 Float16
 Float32
 Float64

julia> float_types(oneAPIPlatform(); certain=true)
1-element Vector{DataType}:
 Float32

julia> for T in float_types(test_types())   # only what works on this GPU
           run_kernel(T)
       end
```
"""
float_types(ts::TypeSupport; certain::Bool=false) = types_of_kind(ts, AbstractFloat, certain)
float_types(x::Union{Platform,DeviceInfo}=detect(); certain::Bool=false) = float_types(known_types(x); certain)

"""
    integer_types(x = detect(); certain=false) -> Vector{DataType}

The integer element types that work in kernels: signed types from `Int8` to `Int128`, then
unsigned types from `UInt8` to `UInt128`. Use `filter(T -> T <: Signed, integer_types(x))` for
only the signed ones. See [`float_types`](@ref) for `x` and `certain`.
"""
integer_types(ts::TypeSupport; certain::Bool=false) = types_of_kind(ts, Integer, certain)
integer_types(x::Union{Platform,DeviceInfo}=detect(); certain::Bool=false) = integer_types(known_types(x); certain)
