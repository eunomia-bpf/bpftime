// SPDX-License-Identifier: MIT
// ARM64 Ubuntu 24.04 VM manager (Virtualization.framework) for bpftime on Apple Silicon. Build: see README.md.
import Foundation
import Virtualization
#if arch(arm64)
let IMAGE_NAME = "noble-server-cloudimg-arm64.img"
let IMAGE_BASE = "https://cloud-images.ubuntu.com/noble/current/"
let DISK_SIZE: UInt64 = 16 << 30
let SSH_USER = "ubuntu", FS_TAG = "host_users", HOST_USERS = "/Users", VM_MAC = "a6:1b:74:69:6d:65"
func fail(_ m: String) -> Never { FileHandle.standardError.write(Data("bpftime-vz: \(m)\n".utf8)); exit(1) }
func log(_ m: String) { FileHandle.standardOutput.write(Data("bpftime-vz: \(m)\n".utf8)) }
func pathIn(_ d: URL, _ n: String) -> URL { d.appendingPathComponent(n) }
func errnoMsg() -> String { String(cString: strerror(errno)) }

@discardableResult
func run(_ path: String, _ args: [String], check: Bool = true, capture: Bool = false) -> (Int32, String) {
    let p = Process(); p.executableURL = URL(fileURLWithPath: path); p.arguments = args
    let pipe = capture ? Pipe() : nil
    if let pipe { p.standardOutput = pipe; p.standardError = FileHandle.nullDevice } else if !check { p.standardOutput = FileHandle.nullDevice; p.standardError = FileHandle.nullDevice }
    do { try p.run() } catch { if check { fail("failed to launch \(path): \(error)") }; return (-1, "") }
    let out = pipe.map { String(data: $0.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8) ?? "" } ?? ""
    p.waitUntilExit(); if check && p.terminationStatus != 0 { fail("\(path) \(args.joined(separator: " ")) exited \(p.terminationStatus)") }
    return (p.terminationStatus, out)
}
func parseCLI(_ args: [String]) -> (cmd: String, vmDir: String, memGb: UInt64, cpus: Int) {
    var vmDir = ProcessInfo.processInfo.environment["BPFTIME_VM_DIR"] ?? (NSHomeDirectory() + "/.bpftime/macos-vm")
    var memGb: UInt64 = 8, cpus = ProcessInfo.processInfo.activeProcessorCount, pos = [String](), i = 0
    while i < args.count {
        if let flag = ["--vm-dir", "--memory-gb", "--cpus"].first(where: { $0 == args[i] }) {
            guard i + 1 < args.count, !args[i + 1].isEmpty else { fail("missing or empty value for \(flag)") }
            let val = args[i + 1]
            if flag == "--vm-dir" { vmDir = val } else if flag == "--memory-gb" { memGb = UInt64(val) ?? memGb } else { cpus = Int(val) ?? cpus }
            i += 2
        } else { pos.append(args[i]); i += 1 }
    }
    return (pos.first ?? "run", vmDir, memGb, cpus)
}
func acquireRunLock(_ dir: URL) -> Int32 {
    let lock = pathIn(dir, "disk.raw.lock"), fd = open(lock.path, O_CREAT | O_RDWR | O_CLOEXEC, 0o644)
    if fd < 0 { fail("cannot open lock \(lock.path): \(errnoMsg())") }; if flock(fd, LOCK_EX | LOCK_NB) != 0 { fail(errno == EWOULDBLOCK ? "another bpftime-vz run already holds \(lock.path)" : "flock \(lock.path) failed: \(errnoMsg())") }
    return fd
}
func ensureImage(_ dir: URL) {
    let fm = FileManager.default, qcow = pathIn(dir, IMAGE_NAME), raw = pathIn(dir, "disk.raw")
    if !fm.fileExists(atPath: qcow.path) {
        let partial = pathIn(dir, IMAGE_NAME + ".partial"), sums = pathIn(dir, "SHA256SUMS")
        log("downloading \(IMAGE_NAME) ..."); run("/usr/bin/curl", ["-fsSL", "-o", partial.path, IMAGE_BASE + IMAGE_NAME])
        run("/usr/bin/curl", ["-fsSL", "-o", sums.path, IMAGE_BASE + "SHA256SUMS"])
        let digest = run("/usr/bin/shasum", ["-a", "256", partial.path], check: false, capture: true).1.split(separator: " ").first.map(String.init) ?? ""
        let expected = ((try? String(contentsOf: sums, encoding: .utf8)) ?? "").split(separator: "\n").first(where: { $0.contains(IMAGE_NAME) })?.split(separator: " ").first.map(String.init)
        guard let expected, expected == digest else { fail("image checksum mismatch") }
        if rename(partial.path, qcow.path) != 0 { fail("failed to publish image: \(errnoMsg())") }; log("checksum verified (\(digest.prefix(16))...)")
    }
    if !fm.fileExists(atPath: raw.path) {
        let tmp = pathIn(dir, "disk.raw.tmp"), conv = URL(fileURLWithPath: CommandLine.arguments[0]).deletingLastPathComponent().appendingPathComponent("qcow2_to_raw.py")
        log("converting QCOW2 -> raw (one time)"); try? fm.removeItem(at: tmp); run("/usr/bin/python3", [conv.path, qcow.path, tmp.path, String(DISK_SIZE)])
        if rename(tmp.path, raw.path) != 0 { fail("failed to publish converted disk: \(errnoMsg())") }
    }
}
func cmdSetup(_ dir: URL) {
    let fm = FileManager.default, key = pathIn(dir, "vm_ssh_key"), pubURL = pathIn(dir, "vm_ssh_key.pub")
    if !fm.fileExists(atPath: key.path) { run("/usr/bin/ssh-keygen", ["-t", "ed25519", "-N", "", "-f", key.path, "-C", "bpftime-vz"]) }
    let pub = ((try? String(contentsOf: pubURL, encoding: .utf8)) ?? "").trimmingCharacters(in: .whitespacesAndNewlines); guard !pub.isEmpty else { fail("empty ssh public key") }
    ensureImage(dir); let seedSrc = pathIn(dir, "seed"), seedIso = pathIn(dir, "seed.iso")
    let userData = "#cloud-config\nhostname: bpftime-vz\nssh_pwauth: false\nusers:\n  - name: \(SSH_USER)\n    sudo: ALL=(ALL) NOPASSWD:ALL\n    groups: [adm, dialout, cdrom, floppy, sudo, audio, dip, video, plugdev, netdev]\n    shell: /bin/bash\n    ssh_authorized_keys:\n      - \(pub)\nbootcmd: [\"mkdir -p \(HOST_USERS)\"]\nwrite_files:\n  - path: /etc/modules-load.d/virtiofs.conf\n    permissions: '0644'\n    content: |\n      virtiofs\n"
    do {
        try fm.createDirectory(at: seedSrc, withIntermediateDirectories: true)
        try "instance-id: bpftime-vz-noble\nlocal-hostname: bpftime-vz\n".write(to: pathIn(seedSrc, "meta-data"), atomically: true, encoding: .utf8); try userData.write(to: pathIn(seedSrc, "user-data"), atomically: true, encoding: .utf8)
    } catch { fail("failed to write cloud-init seed under \(seedSrc.path): \(error)") }
    try? fm.removeItem(at: seedIso)
    run("/usr/bin/hdiutil", ["makehybrid", "-iso", "-joliet", "-default-volume-name", "CIDATA", "-o", seedIso.path, seedSrc.path])
    log("NoCloud seed written: \(seedIso.path); setup complete")
}
func buildConfig(_ dir: URL, memGb: UInt64, cpus: Int) throws -> VZVirtualMachineConfiguration {
    let fm = FileManager.default, cfg = VZVirtualMachineConfiguration()
    let midURL = pathIn(dir, "machine-id.bin"), platform = VZGenericPlatformConfiguration()
    let id: VZGenericMachineIdentifier
    if let stored = (try? Data(contentsOf: midURL)).flatMap({ VZGenericMachineIdentifier(dataRepresentation: $0) }) { id = stored } else {
        id = VZGenericMachineIdentifier()
        do { try id.dataRepresentation.write(to: midURL) } catch { fail("failed to persist machine identifier \(midURL.path): \(error)") }
    }
    platform.machineIdentifier = id
    cfg.platform = platform
    let kernel = pathIn(dir, "vmlinuz"), initrd = pathIn(dir, "initrd.img")
    if fm.fileExists(atPath: kernel.path) && fm.fileExists(atPath: initrd.path) {
        guard #available(macOS 13.0, *) else { fail("direct kernel boot requires macOS 13 or newer; remove vmlinuz/initrd.img for EFI boot") }
        let l = VZLinuxBootLoader(kernelURL: kernel); l.initialRamdiskURL = initrd
        l.commandLine = "console=hvc0 root=LABEL=cloudimg-rootfs ro fsck.mode=force fsck.repair=yes"
        cfg.bootLoader = l; log("direct kernel boot: \(kernel.lastPathComponent) + \(initrd.lastPathComponent)")
    } else {
        let efi = pathIn(dir, "efi-nvram.bin"), l = VZEFIBootLoader(); try? fm.removeItem(at: efi)
        do { l.variableStore = try VZEFIVariableStore(creatingVariableStoreAt: efi); cfg.bootLoader = l } catch { fail("cannot create EFI variable store: \(error)") }
    }
    cfg.cpuCount = cpus
    cfg.memorySize = max(VZVirtualMachineConfiguration.minimumAllowedMemorySize, min(VZVirtualMachineConfiguration.maximumAllowedMemorySize, min(memGb, UInt64.max >> 30) << 30))
    cfg.entropyDevices = [VZVirtioEntropyDeviceConfiguration()]
    cfg.storageDevices = [
        VZVirtioBlockDeviceConfiguration(attachment: try VZDiskImageStorageDeviceAttachment(url: pathIn(dir, "disk.raw"), readOnly: false)),
        VZVirtioBlockDeviceConfiguration(attachment: try VZDiskImageStorageDeviceAttachment(url: pathIn(dir, "seed.iso"), readOnly: true))]
    let net = VZVirtioNetworkDeviceConfiguration()
    net.attachment = VZNATNetworkDeviceAttachment(); net.macAddress = VZMACAddress(string: VM_MAC)!; cfg.networkDevices = [net]
    let fs = VZVirtioFileSystemDeviceConfiguration(tag: FS_TAG)
    fs.share = VZSingleDirectoryShare(directory: VZSharedDirectory(url: URL(fileURLWithPath: HOST_USERS), readOnly: false)); cfg.directorySharingDevices = [fs]
    let serialURL = pathIn(dir, "vm-serial.log"), serial = VZVirtioConsoleDeviceSerialPortConfiguration()
    guard fm.createFile(atPath: serialURL.path, contents: nil), let nullIn = FileHandle(forReadingAtPath: "/dev/null"), let logOut = FileHandle(forWritingAtPath: serialURL.path) else { fail("cannot open serial log \(serialURL.path)") }
    serial.attachment = VZFileHandleSerialPortAttachment(fileHandleForReading: nullIn, fileHandleForWriting: logOut); cfg.serialPorts = [serial]
    log("vCPUs=\(cfg.cpuCount) memory=\(cfg.memorySize >> 20)MiB"); try cfg.validate(); return cfg
}
func discoverGuestIP(deadline: Date) -> String? {
    DispatchQueue.global(qos: .utility).async { for s in 1...254 { _ = run("/sbin/ping", ["-c", "1", "-t", "1", "192.168.64.\(s)"], check: false) } }
    while Date() < deadline {
        for line in run("/usr/sbin/arp", ["-a", "-n"], check: false, capture: true).1.split(separator: "\n") {
            let f = line.split(separator: " ")
            guard f.count >= 4, f[3].lowercased() == VM_MAC, f[1].hasPrefix("("), f[1].hasSuffix(")") else { continue }
            let ip = String(f[1].dropFirst().dropLast())
            if run("/usr/bin/nc", ["-z", "-G", "1", ip, "22"], check: false).0 == 0 { return ip }
        }
        Thread.sleep(forTimeInterval: 2)
    }
    return nil
}
func writeInfo(_ dir: URL, ip: String) {
    let gw = ip.split(separator: ".").dropLast().joined(separator: ".") + ".1"
    let info: [String: Any] = ["vm_ip": ip, "gateway_ip": gw, "ssh_user": SSH_USER, "ssh_key": pathIn(dir, "vm_ssh_key").path]
    let out = pathIn(dir, "vm-info.json")
    do { try JSONSerialization.data(withJSONObject: info, options: [.prettyPrinted, .sortedKeys]).write(to: out) } catch { fail("failed to write \(out.path): \(error)") }
    log("guest reachable at \(ip) (host gateway \(gw)); info -> \(out.path)")
}
func cmdRun(_ dir: URL, memGb: UInt64, cpus: Int) {
    let lockFd = acquireRunLock(dir); cmdSetup(dir)
    let cfg: VZVirtualMachineConfiguration
    do { cfg = try buildConfig(dir, memGb: memGb, cpus: cpus) } catch { fail("virtual machine configuration unsupported: \(error)") }
    let machine = VZVirtualMachine(configuration: cfg); signal(SIGTERM, SIG_IGN); signal(SIGINT, SIG_IGN)
    let stateLock = NSLock(); var started = false
    let obs = machine.observe(\.state) { vm, _ in
        stateLock.lock(); let wasStarted = started; if vm.state == .running { started = true }; stateLock.unlock()
        if vm.state == .stopped && wasStarted { log("guest stopped"); CFRunLoopStop(CFRunLoopGetMain()) }
    }
    Task { @MainActor in do { try await machine.start(); log("virtual machine started") } catch { fail("machine start failed: \(error)") } }
    DispatchQueue.global(qos: .utility).async {
        if let ip = discoverGuestIP(deadline: Date().addingTimeInterval(240)) { writeInfo(dir, ip: ip) } else { log("WARNING: guest IP discovery timed out; rerun `bpftime-vz ip`") }
    }
    let sigs = [(SIGTERM, "SIGTERM"), (SIGINT, "SIGINT")].map { sig, label -> DispatchSourceSignal in
        let src = DispatchSource.makeSignalSource(signal: sig, queue: .global())
        src.setEventHandler { log("\(label) received, requesting guest stop"); Task { @MainActor in try? machine.requestStop() } }
        src.resume(); return src
    }
    withExtendedLifetime((sigs, obs)) { CFRunLoopRun() }; close(lockFd)
}
let cli = parseCLI(Array(CommandLine.arguments.dropFirst())); let usage = "usage: bpftime-vz [setup|run|ip] [--vm-dir DIR] [--memory-gb N] [--cpus N]"
if ["help", "--help", "-h"].contains(cli.cmd) { print(usage); exit(0) }
guard ["setup", "run", "ip"].contains(cli.cmd) else { fail(usage) }
let vmDir = URL(fileURLWithPath: cli.vmDir, isDirectory: true); try? FileManager.default.createDirectory(atPath: vmDir.path, withIntermediateDirectories: true)
if cli.cmd == "setup" { let fd = acquireRunLock(vmDir); cmdSetup(vmDir); close(fd) }
else if cli.cmd == "run" { cmdRun(vmDir, memGb: cli.memGb, cpus: cli.cpus) }
else if cli.cmd == "ip" { guard let ip = discoverGuestIP(deadline: Date().addingTimeInterval(60)) else { fail("guest IP not found for MAC \(VM_MAC)") }; writeInfo(vmDir, ip: ip); print(ip) }
#else
FileHandle.standardError.write(Data("bpftime-vz requires an arm64 (Apple Silicon) host\n".utf8)); exit(1)
#endif
