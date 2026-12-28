// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
//! Pure-safe task models, reconciliation, ring-entry throttling, and wall-clock scheduling.

use super::*;

#[derive(Clone, Copy, Default)]
pub(super) struct Task {
    pub(super) event: (i32, i64), // program and software counter
    pub(super) target: i32,
    pub(super) pid: i32,
    pub(super) tid: i32,
    pub(super) meta: (u32, u32), // (task_flags, nr_threads)
    pub(super) rate: u64,
    pub(super) freq: bool,
    pub(super) delta: u64,
    pub(super) due: u64,
}

// Per-TID counters are shared by all subscriptions for that thread.
#[derive(Default)]
pub(super) struct Activity {
    tid: i32,
    generation: u64,
    ticks: u64,
    meta: (u32, u32),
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
        let (mut pids, mut registered) = (Table::EMPTY, 0);
        if specs.iter().any(|s| s.target <= 0) {
            let (me, uid) = (sys::pid(), sys::euid());
            for s in slots {
                let p = s.load(Acquire);
                (p > 0 && p != me).then(|| pids.insert(p, |&x| x));
            }
            registered = pids.len();
            ids(0, |p| {
                (p != me && same_uid(p, uid)).then(|| pids.insert(p, |&x| x).is_some())
            });
        }
        let (mut tasks, act) = (Table::EMPTY, &mut self.activity);
        let key = |t: &Task| (t.event, t.tid);
        for &spec in specs {
            let target = core::slice::from_ref(&spec.target);
            for &pid in if spec.target > 0 { target } else { &pids[..] } {
                ids(pid, |tid| {
                    let i = tasks.len();
                    let t = tasks.push(Task { pid, tid, ..spec })?;
                    let fresh = Activity {
                        tid,
                        ..Activity::default()
                    };
                    let a = act.insert(fresh, |a| a.tid)?;
                    if a.generation != now {
                        update_stat(a, read(pid, tid, c"stat", &mut [0; 512]), now);
                    }
                    let prior = self.wall.iter().find(|w| key(w) == key(t));
                    (t.meta, t.delta, t.due) = (a.meta, a.delta, prior.map_or(0, |row| row.due));
                    // Stable hot-first ordering without the generic sort's panic path.
                    // Insert after equally hot tasks to preserve discovery order.
                    let j = tasks[..i].partition_point(|x| x.delta >= a.delta);
                    tasks.items_mut()[j..].rotate_right(1);
                    Some(())
                });
            }
        }
        act.retain(|a| a.generation == now);
        let live = |pid| pids.contains(&pid) || specs.iter().any(|s| s.target == pid);
        let activity = |tid| act.iter().find(|a| a.tid == tid);
        self.tls
            .0
            .retain(|row| live(row.0) && activity(row.1).is_some());
        self.tls.1.retain(|row| live(row.0));
        let filter = tasks.len() > 64;
        self.entries.retain(|entry| {
            let live = tasks.iter().find(|task| key(task) == key(&entry.task));
            let ok = !(filter && activity(entry.task.tid).is_some_and(|row| row.idle >= 6));
            live.filter(|_| ok)
                .inspect(|task| entry.task.meta = task.meta)
                .is_some()
        });
        self.wall.truncate(0);
        self.times[1] = if specs.is_empty() { 0 } else { now };
        return_if!(specs.is_empty(), self.cursors = [0; 2]);
        refresh_samples();
        let (page, stack) = (sys::getpagesize().max(1) as usize, stack_bytes());
        let min = (2 * (stack as usize + 4096)).div_ceil(page);
        let raw = bpftime_runtime::env(c"BPFTIME_PERF_RING_PAGES", |val| maps::number(val?, 10));
        let want = nonzero(raw.unwrap_or(0), 65536usize.div_ceil(page) as u64);
        let pages = (want as usize).max(min).min(1024).next_power_of_two();
        let max = sys::nofile_limit()
            .filter(|&n| n > 256)
            .map_or(256, |n| (n / 2).min(2048));
        tasks.iter().any(|&t| {
            return_if!(self.entries.len() >= max || (filter && t.delta == 0), true);
            return_if!(self.entries.iter().any(|e| key(&e.task) == key(&t)), false);
            let opened = open_entry(t, page, pages, stack);
            matches!(opened.and_then(|e| self.entries.push(e).ok_or(-1)), Err(-1))
        });
        let eligible = |t: &&Task| t.target > 0 || pids[..registered].contains(&t.pid);
        let group = |main| tasks.iter().filter(move |t| (t.pid == t.tid) == main);
        let wall = group(true).chain(group(false)).filter(eligible).take(2048);
        wall.for_each(|&t| _ = self.wall.push(t));
    }

    pub(super) fn sample_wall(&mut self) {
        let now = clock(1);
        return_if!(self.wall.is_empty() || now == 0);
        let stack = &mut self.scratch[..stack_bytes().min(8192) as usize];
        let main = self.wall.partition_point(|t| t.pid == t.tid);
        let (leaders, workers) = self.wall.items_mut().split_at_mut(main);
        let floor = workers.len() as u64 * (SECOND / 500);
        let due = |t: &&mut Task| t.due <= now;
        let (mut exec_maps, cursor) = (Table::EMPTY, &mut self.cursors[1]);
        *cursor %= workers.len().max(1);
        let (before, after) = workers.split_at_mut(*cursor);
        let background = after.iter_mut().chain(before).inspect(|_| *cursor += 1);
        let leaders = leaders.iter_mut().filter(due);
        for t in leaders.chain(background.filter(due).take(16)).take(256) {
            let min = if t.pid == t.tid { 0 } else { floor };
            let rate = nonzero(t.rate, if t.freq { 20 } else { SECOND / 20 });
            let period = if t.freq { SECOND / rate } else { rate };
            t.due = now.wrapping_add(period.max(min).max(1_000_000));
            if let Some(frame) = wall(*t, now, stack, &mut exec_maps) {
                emit(&mut self.tls, frame, &comm(t.pid, t.tid));
            }
        }
    }
}

#[test]
fn failed_stat_read_preserves_cached_signal_metadata() {
    let mut row = Activity::default();
    let mut step = |stat, now| {
        update_stat(&mut row, stat, now);
        (row.ticks, row.meta, row.delta, row.idle)
    };
    let ok = b"4242 (worker) R 1 2 3 4 5 6 7 8 9 10 100 200 0 0 0 0 4";
    assert_eq!(step(ok, 1), (300, (6, 4), 1, 0));
    assert_eq!(step(b"", 2), (300, (6, 4), 0, 1));
    let next = b"4242 (worker) R 1 2 3 4 5 6 7 8 9 10 150 200 0 0 0 0 5";
    assert_eq!(step(next, 3), (350, (6, 5), 50, 0));
}
