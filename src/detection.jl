const OVERRIDE_ENV = "GPUDISCOVERY_PLATFORM"
const PREFERENCE = "platform"

"""
    detect_all() -> Vector{Platform}

All GPU platforms for which the operating system reports hardware. The CPU is not included.

Intel GPUs are only reported when no NVIDIA or AMD GPU is present, because most machines with a
discrete GPU also have an Intel integrated GPU, which is rarely the one you want to compute on.
"""
function detect_all()
    found = Platform[p for p in (CUDAPlatform(), ROCmPlatform(), MetalPlatform()) if system_available(p)]
    if isempty(found) && system_available(oneAPIPlatform())
        push!(found, oneAPIPlatform())
    end
    return found
end

"""
    chosen_platform() -> Union{Platform,Nothing}

The platform chosen by the user instead of detected: `ENV["$OVERRIDE_ENV"]` if set, otherwise
the one saved with [`set_platform!`](@ref), otherwise `nothing`.
"""
function chosen_platform()
    forced = get(ENV, OVERRIDE_ENV, "")
    isempty(forced) || return platform(forced)
    saved = Preferences.load_preference(@__MODULE__, PREFERENCE, nothing)
    return saved === nothing ? nothing : platform(saved)
end

"""
    set_platform!(p::Platform)

Save `p` as the platform for the active environment (in its `LocalPreferences.toml`), so that
[`detect`](@ref) returns it without detecting. `ENV["$OVERRIDE_ENV"]` still takes precedence.
Undo with [`clear_platform!`](@ref).
"""
function set_platform!(p::Platform)
    _check_active_project()
    Preferences.set_preferences!(@__MODULE__, PREFERENCE => platform_key(p); force=true)
    return nothing
end

"""
    clear_platform!()

Remove the platform saved with [`set_platform!`](@ref), so that [`detect`](@ref) detects again.
"""
function clear_platform!()
    _check_active_project()
    Preferences.delete_preferences!(@__MODULE__, PREFERENCE; force=true)
    return nothing
end

# Preferences are saved next to the active project, so it must exist.
function _check_active_project()
    project = Base.active_project()
    project !== nothing && isfile(project) && return nothing
    error("The active project $(something(project, "")) does not exist, so there is nowhere to save the " *
          "platform. Activate an existing environment first, e.g. with `Pkg.activate`.")
end

"""
    detect(; fallback_to_cpu=true, check=false) -> Platform

The single GPU platform available on this machine.

- Returns the platform in `ENV["$OVERRIDE_ENV"]` (e.g. `"cuda"`, `"amd"`, `"intel"`,
  `"metal"` or `"cpu"`) or the one saved with [`set_platform!`](@ref), if any, without detecting.
- Throws an error if more than one GPU platform is found; pick one with
  `GPUDiscovery.platform("cuda")`, [`set_platform!`](@ref) or the environment variable.
- Returns [`CPUPlatform`](@ref) if no GPU is found, or throws if `fallback_to_cpu=false`.

Detection only asks the operating system, so it is fast and loads no GPU package. With
`check=true`, `detect` also makes sure the platform can run code: its package must be installed,
load, and report that it is functional (e.g. `CUDA.functional()`). If not, it warns with the
reason and returns `CPUPlatform()`, or throws if `fallback_to_cpu=false`. This loads the package.
"""
function detect(; fallback_to_cpu::Bool=true, check::Bool=false)
    p = chosen_platform()
    if p === nothing
        found = detect_all()
        if length(found) > 1
            error("Multiple GPU platforms detected: $(join(found, ", ")). Choose one explicitly, e.g. " *
                  "`GPUDiscovery.platform(\"$(platform_key(first(found)))\")`, save one with " *
                  "`GPUDiscovery.set_platform!`, or set ENV[\"$OVERRIDE_ENV\"].")
        end
        if isempty(found)
            fallback_to_cpu || error("No GPU detected. Use `detect(fallback_to_cpu=true)` to fall back to the CPU.")
            return CPUPlatform()
        end
        p = only(found)
    end
    (check && !(p isa CPUPlatform)) || return p
    problem = usability_problem(p)
    problem === nothing && return p
    fallback_to_cpu || error(problem)
    @warn "$problem Falling back to the CPU."
    return CPUPlatform()
end

# Why platform `p` cannot run code right now, or `nothing` if it can. Loads the package.
function usability_problem(p::Platform)
    name = pkgid(p).name
    installed(p) || return "$p needs $name.jl, which is not installed in the active environment. " *
                           "Install it with `GPUDiscovery.install($p)`."
    try
        load(p)
    catch e
        return "$name.jl failed to load: $(sprint(showerror, e))."
    end
    functional(p) || return "$name.jl is installed but not functional on this system; see its warnings " *
                            "or run `$name.versioninfo()`."
    return nothing
end
