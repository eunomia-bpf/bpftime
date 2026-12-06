# Smoke-test and mechanism results (WSL2, 2026-12-05, dev only)

Environment (all results here were taken on QEMU v9.2.0, before the team pinned v11.1.4): WSL2 kernel 6.6.87.2, QEMU ae35f03 (v9.2.0), bpftime a0afcb8
(branch qemu-b-override-args), guest Ubuntu 24.04 (kernel 6.8), bpftrace 0.20.2.

## B1 correctness — `b1/accuracy.sh`

```
permille  target%  ebpf_injected/seen%  fio_err%   |diff| (pp)
      10     1.0                1.14       1.14    0.14 OK
     100    10.0                9.74       9.74    0.26 OK
     500    50.0               49.78      49.78    0.22 OK
== sector-range rule [409600,411647]: per-1MiB-chunk read results
  MiB 198: OK
  MiB 199: OK
  MiB 200: EIO
  MiB 201: OK
  MiB 202: OK
== write to the same range must still work (rule is op=read)
  write OK (same content written back)
QEMU alive: yes
```

## B1 demo — `b1/demo.sh` (rule ON part)

```
rulectl: sent: set 0 dev=vdc op=write start=0 end=2097151 permille=1000 err=5
ext4 remounted READ-ONLY after ~1 s
[369.195901] JBD2: I/O error when updating journal superblock for vdc-8.
[369.564012] EXT4-fs error (device vdc): ext4_journal_check_start:84: comm sh: Detected aborted journal
[369.571590] I/O error, dev vdc, sector 0 op 0x1:(WRITE) flags 0x3800 phys_seg 1 prio class 2
[369.590793] EXT4-fs (vdc): I/O error while writing superblock
[369.595641] EXT4-fs (vdc): Remounting filesystem read-only
new file on vdc: touch: cannot touch '/mnt/vdc/c': Input/output error
=== rule OFF -> remount, I/O recovers (VM never restarted)
RECOVERED_OK
VDB_OK          (isolation: rule on vdc)
VDA_OK
QEMU still alive: yes
```

## Which QEMU threads does live attach stop? — `c1/who_stops.sh` (4 vCPUs)

```
=== attach(cold)
  tid 504 qemu-system-x86  stopped total 450.1 ms, longest run 438.2 ms
all thread names: CPU 0/KVM, CPU 1/KVM, CPU 2/KVM, CPU 3/KVM, IO io-vda, IO io-vdb,
                  IO io-vdc, IO mon_iothread, qemu-system-x86, trace-thread, worker
=== detach        no thread was ever seen ptrace-stopped
=== attach(warm)
  tid 504 qemu-system-x86  stopped total 9.7 ms, longest run 7.0 ms
=== detach        no thread was ever seen ptrace-stopped
```

## Guest view of a main-thread-only stop — `c1/mainstop.sh` (N=3, 500 ms)

```
=== IOTHREADS=1  (spec setup)          largest I/O gap: 2, 2, 1 ms
=== IOTHREADS=0  (QEMU default)        largest I/O gap: 2, 2, 546 ms
```

## Kernel uprobe after bpftime attach+detach — `c2/interact.sh`

```
file bytes:   f3 0f 1e fa 41 57 4c 8d 3d 8b 13 3d 00 4c 8d 05
memory bytes: f3 0f 1e fa 41 57 ...   mapping: r-xp (whole text segment)
== 1. fresh QEMU                               @hits: 54016
== attached:   memory bytes: e9 43 a0 40 01 90 ...   mapping: rwxp (one 4 KiB page)
== detached:   memory bytes: f3 0f 1e fa 41 57 ...   mapping: rwxp (one 4 KiB page)
== 3. after bpftime attach+detach              @hits: 0
```

## T7 — `t7/t7.sh` (5 rounds × 5 s, see t7.csv)

```
N0: A target: 674.80 M calls/s (100%)  | B neighbour: 676.82 M calls/s (100%)
N1: A target:   0.33 M calls/s (0.0%)  | B neighbour:   0.34 M calls/s (0.0%)   predicate /comm=="t7A"/
N2: A target:   0.34 M calls/s (0.1%)  | B neighbour: 689.78 M calls/s (101.9%) bpftrace -p A
```
