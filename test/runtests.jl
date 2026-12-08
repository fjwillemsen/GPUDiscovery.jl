using GPUDiscovery
using GPUDiscovery: platform, package_name, is_loaded, system_devices, format_pci, _normalize_pci, current_device
using Test
using Aqua

# A fake /sys/bus/pci/devices tree: (address, class, vendor)
function fake_pci(entries)
    dir = mktempdir()
    for (addr, class, vendor) in entries
        mkpath(joinpath(dir, addr))
        class === nothing || write(joinpath(dir, addr, "class"), class * "\n")
        vendor === nothing || write(joinpath(dir, addr, "vendor"), vendor * "\n")
    end
    return dir
end

# Every type the table calls supported or unsupported must behave that way on the device.
function check_table(table, tested)
    failed = Dict(tested.unsupported)
    for T in table.supported
        haskey(failed, T) && @error "known_types says $T works on $(table.platform), test_types disagrees" failed[T]
        @test !haskey(failed, T)
    end
    for (T, _) in table.unsupported
        @test !(T in tested)
    end
end

@testset "GPUDiscovery" begin
    @testset "Aqua" begin
        Aqua.test_all(GPUDiscovery)
    end

    @testset "platform lookup" begin
        @test platform("CUDA") === CUDAPlatform()
        @test platform(:amd) === ROCmPlatform()
        @test platform(" Intel ") === oneAPIPlatform()
        @test platform("apple") === MetalPlatform()
        @test platform("cpu") === CPUPlatform()
        @test_throws ArgumentError platform("tpu")
        @test package_name(CUDAPlatform()) == "CUDA"
        @test package_name(CPUPlatform()) === nothing
        for p in GPUDiscovery.ALL_PLATFORMS
            @test platform(GPUDiscovery.platform_key(p)) === p
        end
        @test GPUDiscovery.platform_key.(GPUDiscovery.ALL_PLATFORMS) == ("cuda", "rocm", "oneapi", "metal", "cpu")
        if VERSION >= v"1.11"
            for name in (:platform, :platform_key, :install, :set_platform!, :Platform)
                @test Base.ispublic(GPUDiscovery, name)
            end
            @test !Base.ispublic(GPUDiscovery, :_known_types)
        end
    end

    @testset "PCI formatting" begin
        @test format_pci(0, 0x3b, 0) == "0000:3b:00.0"
        @test _normalize_pci("00000000:3B:00.0") == "0000:3b:00.0"
    end

    @testset "PCI bus scan" begin
        dir = fake_pci([
            ("0000:c1:00.0", "0x120000", "0x1002"),   # AMD Instinct MI250X: processing accelerator
            ("0000:3b:00.0", "0x030200", "0x10de"),   # NVIDIA A100: 3D controller
            ("0000:3b:00.1", "0x040300", "0x10de"),   # NVIDIA HDMI audio: not a GPU
            ("0000:00:02.0", "0x030000", "0x8086"),   # Intel integrated GPU
            ("0000:29:00.0", "0x120000", "0x8086"),   # Intel accelerator (e.g. Gaudi): not a GPU
            ("0000:05:00.0", "0x030000", "0x1a03"),   # BMC display controller of an unknown vendor
            ("0000:06:00.0", nothing, "0x10de"),      # unreadable class
        ])
        gpus = GPUDiscovery.sysfs_gpus(dir)
        @test [g.pci_bus_id for g in gpus] == ["0000:00:02.0", "0000:3b:00.0", "0000:c1:00.0"]
        @test [g.platform for g in gpus] == [oneAPIPlatform(), CUDAPlatform(), ROCmPlatform()]
        @test isempty(GPUDiscovery.sysfs_gpus(joinpath(dir, "missing")))
    end

    @testset "Intel GPU needs a compute driver" begin
        dir = fake_pci([("0000:00:02.0", "0x030000", "0x8086")])
        gpu = only(GPUDiscovery.sysfs_gpus(dir))
        @test GPUDiscovery.pci_driver(gpu) === nothing
        if Sys.islinux()
            @test !GPUDiscovery.system_available(oneAPIPlatform(), dir)   # e.g. a login node
        end
        for (driver, usable) in (("i915", true), ("xe", true), ("vfio-pci", false))
            drivers = mkpath(joinpath(dir, "drivers", driver))
            link = joinpath(gpu.path, "driver")
            islink(link) && rm(link)
            symlink(drivers, link)
            @test GPUDiscovery.pci_driver(gpu) == driver
            Sys.islinux() && @test GPUDiscovery.system_available(oneAPIPlatform(), dir) == usable
        end
    end

    @testset "detection" begin
        found = detect_all()
        @test found isa Vector{GPUDiscovery.Platform}
        @test CPUPlatform() ∉ found
        if length(found) <= 1
            p = detect()
            @test p === (isempty(found) ? CPUPlatform() : only(found))
        else
            @test_throws ErrorException detect()
        end
        isempty(found) && @test_throws ErrorException detect(fallback_to_cpu=false)

        withenv(GPUDiscovery.OVERRIDE_ENV => "cpu") do
            @test detect() === CPUPlatform()
            @test detect(check=true) === CPUPlatform()
        end
    end

    @testset "saved platform" begin
        if !isfile(something(Base.active_project(), ""))   # e.g. a mistyped --project
            @test_throws "does not exist" GPUDiscovery.set_platform!(oneAPIPlatform())
        else withenv(GPUDiscovery.OVERRIDE_ENV => nothing) do
            try
                GPUDiscovery.set_platform!(oneAPIPlatform())
                @test GPUDiscovery.chosen_platform() === oneAPIPlatform()
                @test detect() === oneAPIPlatform()
                withenv(GPUDiscovery.OVERRIDE_ENV => "cpu") do   # the environment variable wins
                    @test detect() === CPUPlatform()
                end
            finally
                GPUDiscovery.clear_platform!()
            end
            @test GPUDiscovery.chosen_platform() === nothing
        end end
    end

    @testset "check and install" begin
        @test GPUDiscovery.installed(CPUPlatform())   # KernelAbstractions is a test dependency
        @test GPUDiscovery.installed_version(CPUPlatform()) isa VersionNumber
        @test GPUDiscovery.functional(CPUPlatform())
        @test current_device(CPUPlatform()) == 1
        # A GPU platform whose package is missing is not usable: warn and use the CPU, or throw.
        for p in GPUDiscovery.GPU_PLATFORMS
            GPUDiscovery.installed(p) && continue
            @test GPUDiscovery.installed_version(p) === nothing
            withenv(GPUDiscovery.OVERRIDE_ENV => GPUDiscovery.platform_key(p)) do
                @test detect() === p
                @test (@test_logs (:warn, r"not installed") detect(check=true)) === CPUPlatform()
                @test_throws "GPUDiscovery.install" detect(check=true, fallback_to_cpu=false)
            end
            @test_throws "GPUDiscovery.install" ka_backend(p)
        end
        GPUDiscovery.install(CPUPlatform())   # already installed: only reports that
    end

    @testset "list_devices (system)" begin
        cpu = only(list_devices(CPUPlatform()))
        @test cpu.index == 1
        @test cpu.compute_units == Sys.CPU_THREADS
        @test cpu.total_memory > 0
        for p in detect_all()
            devs = list_devices(p; query=:system)
            @test !isempty(devs)
            @test all(d -> d.platform === p && d.source === :system, devs)
            @test [d.index for d in devs] == 1:length(devs)
        end
        @test arraytype(CPUPlatform()) === Array
        @test sprint(show, MIME("text/plain"), cpu) isa String
    end

    @testset "known_types" begin
        for p in GPUDiscovery.ALL_PLATFORMS
            ts = known_types(p; version=nothing)
            @test ts.platform === p && ts.device === nothing && ts.source === :table
            listed = vcat(ts.supported, first.(ts.unsupported), first.(ts.device_dependent), ts.unknown)
            @test sort(listed) == sort(collect(GPUDiscovery.TYPE_NAMES))   # each type listed exactly once
            @test :Float32 in ts && Int32 in ts
        end
        @test !(Float64 in known_types(MetalPlatform()))
        @test Float64 in known_types(CUDAPlatform())
        @test :Float64 in first.(known_types(oneAPIPlatform()).device_dependent)
        @test Int128 in known_types(CPUPlatform(); version=v"0.9.41")      # native Julia CPU backend
        @test !(Int128 in known_types(CPUPlatform(); version=v"0.10.9"))   # POCL CPU backend
        @test known_types(CPUPlatform()).version == GPUDiscovery.installed_version(CPUPlatform())
        @test occursin("not supported", sprint(show, MIME("text/plain"), known_types(MetalPlatform())))
        @test occursin("unknown", sprint(show, MIME("text/plain"), known_types(CUDAPlatform(); version=v"5.9")))

        # Device-dependent types are decided from the device details where possible.
        dev(p, name; kw...) = DeviceInfo(; platform=p, index=2, name, kw...)
        @test :BFloat16 in known_types(dev(CUDAPlatform(), "NVIDIA A100"; capability=v"8.0"))
        @test :BFloat16 in first.(known_types(dev(CUDAPlatform(), "Tesla V100"; capability=v"7.0")).unsupported)
        @test :BFloat16 in first.(known_types(dev(CUDAPlatform(), "NVIDIA GPU")).device_dependent)
        @test known_types(dev(CUDAPlatform(), "NVIDIA A100"; capability=v"8.0")).device == 2
        max1550 = known_types(dev(oneAPIPlatform(), "Intel(R) Data Center GPU Max 1550"))
        @test Float64 in max1550 && Float16 in max1550
        arc = known_types(dev(oneAPIPlatform(), "Intel(R) Arc(TM) A770 Graphics"))
        @test :Float64 in first.(arc.unsupported) && :Float16 in first.(arc.device_dependent)

        bf16 = GPUDiscovery.bfloat16_type()   # BFloat16 is only returned when BFloat16s.jl is loaded
        @test float_types(MetalPlatform()) == (bf16 === nothing ? [Float16, Float32] : [Float16, bf16, Float32])
        @test float_types(MetalPlatform(); certain=true) == [Float16, Float32]
        @test float_types(oneAPIPlatform(); certain=true) == [Float32]
        @test float_types(oneAPIPlatform()) == [Float16, Float32, Float64]
        @test float_types(dev(oneAPIPlatform(), "Intel(R) Arc(TM) A770 Graphics")) == [Float16, Float32]
        @test integer_types(known_types(CUDAPlatform(); version=v"5.9.0"); certain=true) ==
              [Int8, Int16, Int32, Int64, UInt8, UInt16, UInt32, UInt64]
        @test Int128 in integer_types(known_types(CUDAPlatform(); version=v"5.9.0"))   # unknown, so possible
        @test integer_types(MetalPlatform()) == [Int8, Int16, Int32, Int64, UInt8, UInt16, UInt32, UInt64]
        @test integer_types(known_types(CUDAPlatform(); version=nothing)) ==
              [Int8, Int16, Int32, Int64, Int128, UInt8, UInt16, UInt32, UInt64, UInt128]
        @test GPUDiscovery.manifest_version(Base.PkgId(Base.UUID(0), "NotAPackage")) === nothing
    end

    @testset "test_types" begin
        @test Float32 in GPUDiscovery.candidate_types() && Int64 in GPUDiscovery.candidate_types()
        ts = test_types(CPUPlatform())
        @test ts isa TypeSupport
        @test ts.platform === CPUPlatform() && ts.device == 1 && ts.source === :test
        @test ts.version == GPUDiscovery.installed_version(CPUPlatform())
        @test Float32 in ts && Int32 in ts && UInt8 in ts
        @test all(T -> T in ts, vcat(float_types(ts), integer_types(ts)))
        @test length(ts.supported) + length(ts.unsupported) == length(GPUDiscovery.candidate_types())
        if GPUDiscovery.bfloat16_type() === nothing
            @test ts.unknown == [:BFloat16]
            @test occursin("using BFloat16s", sprint(show, MIME("text/plain"), ts))
        end
        @test occursin("CPU", sprint(show, MIME("text/plain"), ts))
        @test test_types(CPUPlatform(); types=[Float32]).supported == [:Float32]
        @test test_types(only(list_devices(CPUPlatform())); types=[Int32]).supported == [:Int32]
        @test_throws ArgumentError test_types(CPUPlatform(); device=2, types=[Int32])
        check_table(known_types(CPUPlatform()), ts)
        @test sort(collect(keys(GPUDiscovery.crashing_types(oneAPIPlatform(), v"2.10.0")))) == [:Int128, :UInt128]
        @test isempty(GPUDiscovery.crashing_types(MetalPlatform(), nothing))
        @test GPUDiscovery.first_line(ErrorException("Some header\nReason: unsupported call\nmore")) ==
              "ErrorException: unsupported call"
        @test GPUDiscovery.first_line(ErrorException("plain message")) == "plain message"
    end

    # Package-level queries; only run when the vendor package is installed in the test environment.
    @testset "vendor package" begin
        for p in detect_all()
            GPUDiscovery.installed(p) || continue
            GPUDiscovery.load(p)
            @test is_loaded(p)
            single = length(detect_all()) == 1
            if !GPUDiscovery.functional(p)
                # A package that loads without a working GPU (e.g. a broken driver installation) must
                # be reported, not used. The device tests need a working GPU, so they are skipped.
                @warn "$(package_name(p)).jl is installed but not functional here; testing only the fallback. " *
                      "Check its warnings above to run the device tests."
                single && @test (@test_logs (:warn, r"not functional") match_mode=:any detect(check=true)) === CPUPlatform()
                single && @test_throws "not functional" detect(check=true, fallback_to_cpu=false)
                @test_throws "not functional" list_devices(p; query=:package)
                @test_throws "not functional" test_types(p)
                @test (@test_logs (:warn, r"falling back to system tools") match_mode=:any list_devices(p)) ==
                      list_devices(p; query=:system)
                continue
            end
            devs = list_devices(p; query=:package)
            single && @test detect(check=true) === p
            @test all(d -> d.source === :package, devs)
            @test all(d -> d.max_threads_per_block !== nothing && d.max_threads_per_block > 0, devs)
            @test nameof(typeof(ka_backend(p))) === GPUDiscovery.ka_backend_name(p)
            @test nameof(arraytype(p)) === GPUDiscovery.arraytype_name(p)
            select_device!(p, 1)
            @test current_device(p) == 1
            @test_throws ArgumentError select_device!(p, length(devs) + 1)

            tested = test_types(p)
            @test tested.platform === p && Float32 in tested && Int32 in tested
            @test test_types(first(devs)).supported == tested.supported
            @test current_device(p) == 1   # restored
            check_table(known_types(p), tested)
            check_table(known_types(first(devs)), tested)
            @info "test_types($p) → $(join(tested.supported, ", "))"
        end
    end
end
