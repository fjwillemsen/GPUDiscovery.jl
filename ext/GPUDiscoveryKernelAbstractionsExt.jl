module GPUDiscoveryKernelAbstractionsExt

using KernelAbstractions
using KernelAbstractions: @kernel, @index, @Const
using GPUDiscovery: GPUDiscovery, Platform, CPUPlatform, TypeSupport, ka_backend, current_device,
                    select_device!, installed_version, crashing_types, candidate_types, bfloat16_type,
                    first_line

GPUDiscovery._ka_backend(::CPUPlatform) = KernelAbstractions.CPU()

@kernel function _type_probe!(y, @Const(x))
    i = @index(Global)
    @inbounds y[i] = x[i] * x[i] + x[i]
end

# Store, compute and read back a few values of type T on `backend`; throws when that fails.
function probe_type(backend, ::Type{T}) where {T}
    n = 32
    host = T[T(mod1(i, 7)) for i in 1:n]   # small integers, exact in every tested type
    x = KernelAbstractions.allocate(backend, T, n)
    y = KernelAbstractions.allocate(backend, T, n)
    KernelAbstractions.copyto!(backend, x, host)
    _type_probe!(backend, n)(y, x; ndrange=n)
    KernelAbstractions.synchronize(backend)
    Array(y) == host .* host .+ host || error("kernel returned wrong values")
    return nothing
end

supports_float64(backend) =
    !isdefined(KernelAbstractions, :supports_float64) || KernelAbstractions.supports_float64(backend)

function GPUDiscovery._test_types(p::Platform, device, types, skip_crashing::Bool)
    # BFloat16 is only testable with BFloat16s.jl loaded; say so instead of leaving it out.
    untested = types === nothing && bfloat16_type() === nothing ? [:BFloat16] : Symbol[]
    types = something(types, candidate_types())
    version = installed_version(p)
    # Some unsupported types crash the compiler instead of raising an error (e.g. Int128 in
    # the SPIR-V translator), which no try/catch survives, so trust the table for those.
    crashing = skip_crashing ? crashing_types(p, version) : Dict{Symbol,String}()
    backend = ka_backend(p)
    previous = current_device(p)
    device === nothing || select_device!(p, device)
    try
        supported, unsupported = Symbol[], Pair{Symbol,String}[]
        for T in types
            name = nameof(T)
            if haskey(crashing, name)
                push!(unsupported, name => crashing[name] * " (from known_types; not tested)")
            elseif T === Float64 && !supports_float64(backend)
                push!(unsupported, name => "backend reports no Float64 support")
            else
                try
                    probe_type(backend, T)
                    push!(supported, name)
                catch e
                    push!(unsupported, name => first_line(e))
                end
            end
        end
        return TypeSupport(p, version, current_device(p), :test, supported, unsupported,
                           Pair{Symbol,String}[], untested)
    finally
        device === nothing || select_device!(p, previous)
    end
end

end
