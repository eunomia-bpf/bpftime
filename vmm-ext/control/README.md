# control：B 控制與部署線

B1 virtio-blk fault injection、改規則的四種方式 R1–R4（實驗 B-1）、live attach 成本（C1／實驗 B-2）、多 VM 鄰居稅（C2／實驗 B-3），以及 smoke test T5–T7。

**目前所有數字都來自 WSL2 巢狀虛擬化，只能證明流程可行，不能進報告**（規格 1.1）。正式數字要在實體機上用下面的指令重跑。正確性類的結果（注入比例、demo、隔離、T7）不受此限，見 `results/wsl-dev/`。

## 0. 準備

1. 依 `vmm-ext/common/build_qemu.sh` 編 QEMU（v11.1.4，版本見 `vmm-ext/VERSIONS.md`）。
2. 在 repo 根目錄 `make release`，把 bpftime CLI 和 agent 裝到 `~/.bpftime`。B1 需要本分支的 commit「attach: let uprobe_override programs rewrite arguments」，見下方〈對 bpftime 的修改〉。
3. 安裝工具：`sudo apt install fio gdb socat bpftrace cloud-image-utils python3-matplotlib`。
4. 建立 B 的 guest：`bash vmm-ext/control/vm/prepare_guest.sh vm1 vm2 vm3 vm4`。第一次開機時 cloud-init 會裝 fio，要等幾分鐘。
5. 降低雜訊：CPU governor 設 `performance`、關 turbo、量測期間不跑其他工作，並用 `PIN=` 把 QEMU 釘在固定的 CPU 上。

所有路徑都在 `env.sh`，可以用環境變數覆寫：`QEMU`（預設 `~/src/qemu/build/qemu-system-x86_64`）、`BPFTIME_SRC`、`BPFTIME_HOME`、`VMDIR`（預設 `~/vmm-images/control`）、`CTRL_BUILD`。

### 為什麼 B 用自己的 VM 腳本

`vmm-ext/common/run_vm.sh` 只有一顆 virtio 磁碟（系統碟是 AHCI），一次也只能開一台 VM。B 需要：

- vdc：raw ext4，B1 的 fault injection 和 demo 用這顆。
- 同一份 binary 開 4 台 VM（C2），每台要有自己的 pid、QMP socket 和 ssh port。

所以 `vm/start_vm.sh` 照規格 1.1 配置 vda（系統碟）、vdb（null-co）、vdc（raw ext4），三顆都是 virtio-blk、各自掛 iothread、`rerror=report,werror=report`。另外提供：

- `IOTHREADS=0`：QEMU 預設設定，作為 C1 的對照。
- `VDC_BLKDEBUG=1`：R1 用。
- `LAUNCHER=bpftime`：R4 和 demo 用。

## 1. 實驗與指令

| 項目 | 指令 | 預估時間 | 產出 |
|---|---|---|---|
| T6 參數改寫 | `bash t6/run_t6.sh override` | 1 分鐘 | `ret=-5` 即 PASS |
| B1 demo | `bash b1/demo.sh` | 3 分鐘 | dmesg 出現 I/O error、ext4 轉成 read-only、規則關閉後恢復、只影響 vdc |
| B1 正確性 | `bash b1/accuracy.sh` | 3 分鐘 | 注入比例誤差 ±2pp 以內（規格 3.3）；sector 範圍、讀寫類型只影響符合的 request |
| B-1：R1–R4 | `ROUNDS=5 PIN=2-5 bash b1-exp/run.sh` | 每輪約 45 分鐘 | `~/results/b1exp/<ts>/`：`changes.csv`、`residual.csv`、`summary.txt` |
| B-1 圖 | `bash b1-exp/plotrun.sh ~/results/b1exp/<ts>` | 1 分鐘 | 停頓、生效時間的分佈圖，延遲時間軸 |
| T5 | `bash c1/t5.sh` | 2 分鐘 | fio 跑的同時 attach、detach |
| B-2：C1 | `ROUNDS=20 K=10 PIN=2-5 bash c1/c1.sh` | 每輪約 5 分鐘 | `events.csv`、`summary.txt`、`fig_c1_*.png` |
| C1 對照 | `IOTHREADS=0 ROUNDS=20 bash c1/c1.sh` | 同上 | QEMU 預設設定下的 attach 停頓 |
| C1 機制 | `VCPUS=4 bash c1/who_stops.sh`；`N=30 bash c1/mainstop.sh` | 各約 3 分鐘 | 哪些 thread 被停、停多久；只停 main thread 時 guest 看到什麼 |
| T7 | `bash t7/t7.sh` | 2 分鐘 | `bpftrace -p` 是否隔離 |
| B-3：C2 | `ROUNDS=5 PIN=1 bash c2/c2.sh` | 每輪約 6 分鐘 | `c2.csv`、`summary.txt`、`fig_c2.png` |

每支腳本會先執行 `b1/build.sh`（輸出到 `.build/`），並把 kernel、QEMU、bpftime 的版本寫進結果目錄的 `env.txt`。要比較的組別都在同一批次中以隨機順序交錯執行（規格 1.3）。fio 的 JSON 和逐筆延遲 log 全部保留在 `~/results/`。

## 2. 改規則的四種方式

| 代號 | 改一次規則做的事 | 檔案 |
|---|---|---|
| R1 | QMP `blockdev-add` 一個帶新規則的 blkdebug node，`blockdev-reopen` 把 vdc 的 raw node 換過去，再 `blockdev-del` 舊的；VM 不重開，是 QEMU 原生最快的做法 | `b1-exp/run.sh`（`r1_change`）、`b1-exp/qmp.py` |
| R2 | `bpftime detach`，常駐 loader 換上另一支條件寫死的程式，再 `bpftime attach` | `b1-exp/r2loader.c` |
| R3 | 寫一筆 map（`b1/rulectl.sh`），程式只 attach 一次 | `b1/` |
| R4 | QEMU 用 `bpftime start` 預載 agent；透過 agent 的 IPC socket 做 detach、換程式、refresh，完全不經過 ptrace，也不用改 agent | `b1-exp/agentctl.py` |

量測方式：

- 停頓：guest 裡的 fio 只打 vdc 上探針以外的區域，所以停頓量測不會被 EIO 污染。
- 生效時間：guest 的 `probe.py` 每 1 ms 讀一次探針 block，讀取結果一變就用 UDP 通知 host。
- 時鐘：host 和 guest 都用 CLOCK_MONOTONIC，以 probe 封包對齊兩邊的時鐘。

## 3. 對 bpftime 的修改

本分支對 bpftime 只改一處：`attach/frida_uprobe_attach_impl/src/frida_internal_attach_entry.cpp` 加了 7 行（x86-64）。

- 原本：override handler 在 eBPF 執行之前就讀好參數，所以 eBPF 對 `ctx->si` 等的修改會被丟掉。
- 修改後：原函式改用 eBPF 執行後的參數呼叫。
- 影響範圍：只有 `BPF_TYPE_UPROBE_OVERRIDE`（1008）這種 attach 類型；一般 uprobe（A 用的）不受影響。

QEMU 沒有任何修改。報告裡要揭露這個 patch。T6 證明了：沒有這個修改時，uprobe 和 uprobe_override 兩種模式都改不了參數。

## 4. 開發期間的發現（可寫進報告）

1. **blkdebug 的限制**（回答規格 3.3 結論 1）：規則在建立 node 時固定，reopen 時新設定會被忽略（`blkdebug_reopen_prepare` 不讀選項）；每條規則只能一個 sector，沒有注入比例。
2. **換新 loader 的 R2 會靜默失敗。** `bpftime detach` 之後，QEMU 裡的 agent 不再算存活；舊 loader 結束時就把共享記憶體刪掉（`runtime/syscall-server/syscall_server_utils.cpp` 的 `remove_syscall_server_global_shm`）。新 loader 建的是另一塊，agent 卻還看著舊的。所以 R2 改用常駐的 `r2loader`；`b1-exp/r2_repro.sh` 可驗證。
3. **live attach 只 ptrace main thread。** detach 不停任何 thread；vCPU 和 iothread 從沒被停過（`c1/who_stops.sh`）。所以在規格要求的 iothread 設定下，guest 看不到停頓。main thread 被停的時間如下：

    | 情況 | QEMU v9.2.0 | QEMU v11.1.4 |
    |---|---|---|
    | 冷 attach | 330–450 ms | 13 ms |
    | 暖 attach | 約 5 ms | 約 5 ms |

    v11.1.4 的冷 attach 只停 13 ms，`bpftime attach` 指令本身卻仍要約 420 ms，原因待實體機查明。
4. **沒有 iothread 時就不一定了。** 只停 main thread 有時會卡住 guest 的 I/O（WSL 上 3 次中 1 次，卡了 546 ms），推測和停住時是否握著 BQL 有關，待實體機用 `N=30` 確認（`c1/mainstop.sh`）。
5. **T7：`bpftrace -p` 能隔離鄰居。** 用 predicate 過濾時鄰居慢約 2000 倍；用 `-p` 時鄰居完全不受影響（kernel 6.6、bpftrace 0.20.2，支援 uprobe_multi）。依規格 3.4 的備案，C2 結論改寫為「用 predicate 過濾才有鄰居稅；正確用 `-p`，kernel uprobe 也能隔離」。
6. **bpftime 會讓 kernel uprobe 靜默失效。** bpftime（Frida）掛過再 detach 之後，被 hook 函式所在的 4 KiB 程式碼頁保持 `rwxp`；kernel uprobe 會略過可寫的映射區，所以之後的 bpftrace 一次都不觸發，也不報錯（`c2/interact.sh`）。C2 因此在每次 N3 後重開 VM1。
7. **QEMU 9.2 的 race。** guest 每秒收到約 1000 次 I/O error 時，`BLOCK_IO_ERROR` 事件節流的 timer 和 iothread 會撞在一起，觸發 `monitor.c:381` 的 assert 而 abort，和 bpftime 無關。所以 probe 在讀取失敗期間改成每 20 ms 讀一次。v11.1.4 是否仍有這個問題待確認。
8. **ext4 demo。** jbd2 中止 journal 後，ext4 要等下一次 journal 操作才轉成 read-only；guest kernel 6.8 轉成 read-only 後，`/proc/mounts` 仍然顯示 `rw`。
9. **WSL 的坑。** realtime 時鐘會跳約 2.9 秒，所以全部改用 CLOCK_MONOTONIC；distro 有自己的 PID namespace，所以 bpftrace 的 `pid` 不等於 distro 裡看到的 pid（T7 改用 comm 過濾，C2 先用 `bpftrace -p` 取得真正的 pid）。

## 5. 目錄

| 目錄 | 內容 |
|---|---|
| `env.sh` | 所有路徑與預設值 |
| `vm/` | B 的 VM：建立映像、開關機、ssh |
| `b1/` | B1 的 eBPF 程式、loader、`rulectl`、`build.sh`、`demo.sh`、`accuracy.sh` |
| `b1-exp/` | 實驗 B-1（R1–R4）：`run.sh`、`r2loader.c`、`agentctl.py`、probe、分析與畫圖 |
| `c1/` | T5、實驗 B-2、`who_stops.sh`、`mainstop.sh` |
| `c2/` | 實驗 B-3、`interact.sh` |
| `t6/`、`t7/` | smoke test |
| `results/wsl-dev/` | WSL 上的正確性與 T7 結果（效能數字不收） |
