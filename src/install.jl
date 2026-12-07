# Which vendor packages are installed, and installing them. Nothing here loads a GPU package.

const PKG_ID = Base.PkgId(Base.UUID("44cfe95a-1eb2-52ea-b672-e2afdf69b78f"), "Pkg")

"""
    installed(p::Platform) -> Bool

Whether the package of `p` (CUDA.jl, AMDGPU.jl, oneAPI.jl or Metal.jl; KernelAbstractions.jl
for the CPU) can be loaded from the active environment.
"""
installed(p::Platform) = Base.find_package(pkgid(p).name) !== nothing

"""
    GPUDiscovery.install(p::Platform = detect())

Add the package of `p` to the active environment with `Pkg.add`, e.g. CUDA.jl on a machine with
an NVIDIA GPU. Does nothing if it is already installed. Run it once per environment, not in
every script.
"""
function install(p::Platform=detect())
    name = pkgid(p).name
    if installed(p)
        @info "GPUDiscovery: $name.jl is already installed."
        return nothing
    end
    @info "GPUDiscovery: installing $name.jl for $p."
    Pkg = Base.require(PKG_ID)   # loaded only here, so that GPUDiscovery does not depend on Pkg
    Base.invokelatest(Pkg.add, name)
    return nothing
end

"""
    installed_version(p::Platform) -> Union{VersionNumber,Nothing}

Version of the package of `p` (KernelAbstractions.jl for the CPU): the loaded one, otherwise the
one in the manifest of the active environment (or of a stacked environment such as the default
`@v1.x` one), read without loading it. `nothing` if not installed.
"""
function installed_version(p::Platform)
    id = pkgid(p)
    mod = get(Base.loaded_modules, id, nothing)
    mod === nothing || return pkgversion(mod)
    return manifest_version(id)
end

# The version in the first manifest on the load path (the active project, then the stacked
# environments such as the default `@v1.x` one) that has the package, like `using` resolves it.
function manifest_version(id::Base.PkgId)
    for env in something(_try(Base.load_path), String[])
        project = _try(() -> Base.env_project_file(env))
        project isa AbstractString && isfile(project) || continue
        manifest = _try(() -> Base.project_file_manifest_path(project))
        manifest isa AbstractString && isfile(manifest) || continue
        found, v = _manifest_entry(manifest, id)
        found && return v
    end
    return nothing
end

function _manifest_entry(manifest, id::Base.PkgId)
    data = _try(() -> TOML.parsefile(manifest))
    data === nothing && return false, nothing
    for entry in get(get(data, "deps", data), id.name, [])   # manifest format 2 has "deps"
        entry isa AbstractDict && get(entry, "uuid", "") == string(id.uuid) || continue
        v = get(entry, "version", nothing)
        return true, v === nothing ? nothing : tryparse(VersionNumber, v)
    end
    return false, nothing
end
