// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
//! Pure-safe task models, reconciliation, and ring-entry throttling.

use super::*;

#[derive(Clone, Copy, Default)]
pub(super) struct Task {
    pub(super) event: (i32, i64), // program and software counter
    pub(super) target: i32,
    pub(super) pid: i32,
    pub(super) tid: i32,
    pub(super) meta: Meta,
    pub(super) rate: u64,
    pub(super) freq: bool,
    pub(super) delta: u64,
}

// Per-TID counters are shared by all subscriptions for that thread.
#[derive(Default)]
pub(super) struct Activity {
    tid: i32,
    generation: u64,
    ticks: u64,
    meta: Meta,
    delta: u64,
    idle: u32,
}

fn update_stat(row: &mut Activity, stat: &[u8], now: u64) {
    let (cpu, meta) = task_stat(stat).unwrap_or((row.ticks, row.meta));
    let (init, diff) = (cpu.min(1), cpu.saturating_sub(row.ticks));
    row.delta = if row.generation == 0 { init } else { diff };
    row.idle = if row.delta == 0 { row.idle + 1 } else { 0 };
    (row.generation, row.ticks, row.meta) = (now, cpu, meta);
}

impl State {
    pub(super) fn reconcile(&mut self, specs: &[Task], slots: &[AtomicI32], now: u64) {
        let mut pids = Table::EMPTY;
        if specs.iter().any(|spec| spec.target <= 0) {
            let (me, uid) = (sys::pid(), sys::euid());
            for slot in slots {
                let pid = slot.load(Acquire);
                (pid > 0 && pid != me).then(|| pids.insert(pid, |&item| item));
            }
            ids(0, |pid| {
                (pid != me && same_uid(pid, uid)).then(|| pids.insert(pid, |&item| item).is_some())
            });
        }
        let (mut tasks, act) = (Table::EMPTY, &mut self.activity);
        let key = |task: &Task| (task.event, task.tid);
        for &spec in specs {
            let target = core::slice::from_ref(&spec.target);
            for &pid in if spec.target > 0 { target } else { &pids[..] } {
                ids(pid, |tid| {
                    let index = tasks.len();
                    let task = tasks.push(Task { pid, tid, ..spec })?;
                    let fresh = Activity {
                        tid,
                        ..Activity::default()
                    };
                    let activity = act.insert(fresh, |row| row.tid)?;
                    if activity.generation != now {
                        update_stat(activity, read(pid, tid, c"stat", &mut [0; 512]), now);
                    }
                    (task.meta, task.delta) = (activity.meta, activity.delta);
                    // Stable hot-first ordering without the generic sort's panic path.
                    // Insert after equally hot tasks to preserve discovery order.
                    let pos = tasks[..index].partition_point(|item| item.delta >= activity.delta);
                    tasks.items_mut()[pos..].rotate_right(1);
                    Some(())
                });
            }
        }
        act.retain(|row| row.generation == now);
        let live = |pid| pids.contains(&pid) || specs.iter().any(|spec| spec.target == pid);
        let activity = |tid| act.iter().find(|row| row.tid == tid);
        self.tls.reconcile(live, |tid| activity(tid).is_some());
        let filter = tasks.len() > 64;
        self.entries.retain(|entry| {
            let live = tasks.iter().find(|task| key(task) == key(&entry.task));
            let ok = !(filter && activity(entry.task.tid).is_some_and(|row| row.idle >= 6));
            live.filter(|_| ok)
                .inspect(|task| entry.task.meta = task.meta)
                .is_some()
        });
        self.times[1] = if specs.is_empty() { 0 } else { now };
        return_if!(specs.is_empty(), self.cursor = 0);
        refresh_samples();
        let (page, stack) = (sys::getpagesize().max(1) as usize, stack_bytes());
        let min = (2 * (stack as usize + 4096)).div_ceil(page);
        let raw = bpftime_runtime::env(c"BPFTIME_PERF_RING_PAGES", |val| maps::number(val?, 10));
        let want = nonzero(raw.unwrap_or(0), 65536usize.div_ceil(page) as u64);
        let pages = (want as usize).max(min).min(1024).next_power_of_two();
        let max = sys::nofile_limit()
            .filter(|&limit| limit > 256)
            .map_or(256, |limit| (limit / 2).min(2048));
        tasks.iter().any(|&task| {
            return_if!(
                self.entries.len() >= max || (filter && task.delta == 0),
                true
            );
            return_if!(
                self.entries
                    .iter()
                    .any(|entry| key(&entry.task) == key(&task)),
                false
            );
            let opened = open_entry(task, page, pages, stack);
            matches!(
                opened.and_then(|entry| self.entries.push(entry).ok_or(-1)),
                Err(-1)
            )
        });
    }
}

#[test]
fn failed_stat_read_preserves_cached_signal_metadata() {
    let mut row = Activity::default();
    let mut step = |stat, now| {
        update_stat(&mut row, stat, now);
        (row.ticks, (row.meta.0, row.meta.1), row.delta, row.idle)
    };
    let ok = b"4242 (worker) R 1 2 3 4 5 6 7 8 9 10 100 200 0 0 0 0 4";
    assert_eq!(step(ok, 1), (300, (6, 4), 1, 0));
    assert_eq!(step(b"", 2), (300, (6, 4), 0, 1));
    let next = b"4242 (worker) R 1 2 3 4 5 6 7 8 9 10 150 200 0 0 0 0 5";
    assert_eq!(step(next, 3), (350, (6, 5), 50, 0));
}
