// SPDX-License-Identifier: MIT
//! Local slots are exclusive to a pass. Backends borrow only stable objects,
//! never addresses in the resizable slot table.
#![forbid(unsafe_code)]

use crate::ffi::{AttachKind::*, AttachNode, AttachOps, AttachSlot as Slot};
use crate::sys::ENOENT;

const MISSING: i32 = -ENOENT as i32;

fn check(rc: i32) -> Result<(), i32> {
    (rc >= 0).then_some(()).ok_or(rc)
}

impl AttachOps {
    // A link can only depend on leaves. Never recurse through a malformed link.
    fn resolve(&self, slots: &mut [Slot], id: i32, node: AttachNode, gpu: bool) -> Result<(), i32> {
        let ctx = self.ctx;
        let mut leaf = |fd: i32, kind| {
            let s = slots.get_mut(fd as usize).ok_or(MISSING)?;
            if s.kind == Empty {
                check(match kind {
                    Program => (self.load)(ctx, fd, s),
                    _ => (self.parse)(ctx, fd, s),
                })?;
                s.kind = kind;
            }
            (s.kind == kind).then_some(*s).ok_or(MISSING)
        };
        match node.kind {
            Program | Event => leaf(id, node.kind).map(drop),
            Link => {
                let prog = leaf(node.program, Program)?;
                let mut link = leaf(node.target, Event)?;
                if prog.device && !gpu {
                    return Ok(());
                }
                if link.signal && !prog.device {
                    check((self.prepare)(prog.object))?;
                }
                let out = slots.get_mut(id as usize).ok_or(MISSING)?;
                check((self.arm)(ctx, id, prog.object, &mut link))?;
                link.kind = Link;
                *out = link;
                Ok(())
            }
            _ => Ok(()),
        }
    }

    fn detach(&self, s: &mut Slot) -> Result<(), i32> {
        if s.kind != Link {
            return Err(MISSING);
        }
        check((self.detach)(*s))?;
        (self.release)(*s);
        s.kind = Empty;
        Ok(())
    }

    pub(crate) fn run(&self, slots: &mut [Slot], seen: &mut u64) -> Result<i32, i32> {
        let (action, ctx) = (self.action, self.ctx);
        if action == Detach {
            self.detach(slots.get_mut(self.fd as usize).ok_or(MISSING)?)?;
            return Ok(0);
        }
        let now = if self.missing { 0 } else { self.epoch };
        if action == Refresh && !self.missing && now != *seen {
            return Ok(0);
        }
        if matches!(action, Reset | DetachAll | Close) || (action == Init && now != *seen) {
            for s in slots.iter_mut().filter(|s| s.kind == Link) {
                let result = self.detach(s);
                if action != Close {
                    result?;
                }
            }
            if action == DetachAll {
                return Ok(0);
            }
            // Only final destruction can quiesce a backend after failed detach.
            if action == Close {
                (self.close)(ctx);
            }
            for s in slots.iter_mut().filter(|s| s.kind != Empty) {
                (self.release)(*s);
                s.kind = Empty;
            }
            if action != Init {
                return Ok(0);
            }
            *seen = now;
        }
        let (mut locked, mut failed) = (false, false);
        for pass in 0..=u8::from(self.gpu && action == Init) {
            let mut fd = (self.next)(ctx, 0);
            while let Some(s) = slots.get(fd as usize) {
                let id = fd;
                fd = (self.next)(ctx, id.saturating_add(1));
                if s.kind != Empty {
                    continue;
                }
                let node = (self.node)(ctx, id);
                if action == Programs && node.kind != Program {
                    continue;
                }
                if action == Refresh {
                    let ready = slots
                        .get(node.target as usize)
                        .is_some_and(|s| s.kind == Event);
                    if node.kind != Link || !(self.mapped)(ctx, node.target, ready) {
                        continue;
                    }
                    if !locked && !(self.lock)(ctx, *seen) {
                        return Ok(0);
                    }
                    locked = true;
                }
                if let (Init, Err(rc)) = (action, self.resolve(slots, id, node, pass != 0)) {
                    if let Some(s) = slots.get_mut(id as usize).filter(|s| s.error == 0) {
                        s.error = rc;
                        failed = true;
                    }
                }
            }
        }
        Ok(slots
            .iter_mut()
            .enumerate()
            .take_while(|_| failed)
            .filter_map(|(id, s)| {
                let rc = core::mem::take(&mut s.error);
                (rc < 0 && s.kind == Empty).then(|| (self.warn)(ctx, id as i32, rc))
            })
            .count() as i32)
    }
}
