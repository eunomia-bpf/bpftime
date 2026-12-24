//! Serialized control plane. Public handles are generations, never mapping addresses.
use super::{Error, Result};
pub const CAPACITY: usize = 1024;

#[derive(Clone, Copy)]
pub struct Entry {
    pub site: usize,
    pub target: usize,
    pub got: usize,
    pub generation: usize,
}

const EMPTY: Entry = Entry {
    site: 0,
    target: 0,
    got: 0,
    generation: 0,
};

pub struct Registry {
    slots: [Entry; CAPACITY],
    epoch: usize,
}

#[allow(
    clippy::large_const_arrays,
    reason = "const initialization of the retained registry"
)]
pub const INITIAL: Registry = Registry {
    slots: [EMPTY; CAPACITY],
    epoch: 0,
};

/// Inline hooks compete for a target. Slot hooks compete for a slot,
/// allowing different slots to point at the same target.
pub fn conflicts(e: Entry, target: usize, got: usize) -> bool {
    e.site != 0
        && if got != 0 {
            e.got == got
        } else {
            e.target == target
        }
}

/// Never wrap the generation counter and accidentally revive a stale handle.
pub fn ticket(index: usize, epoch: usize) -> Result<usize> {
    if index >= CAPACITY || epoch == usize::MAX {
        return Err(Error::Capacity);
    }
    Ok(epoch + 1)
}

impl Registry {
    /// Check for duplicates and predict the next reservation without mutation.
    /// The caller must serialize planning and reservation.
    pub fn plan(&self, target: usize, got: usize) -> Result<(usize, usize)> {
        if target == 0 {
            return Err(Error::Invalid);
        }
        let mut free = CAPACITY;
        let mut duplicate = false;
        let mut i = 0;
        while i < CAPACITY {
            let e = self.slots[i];
            if conflicts(e, target, got) {
                duplicate = true;
                break;
            }
            if e.site == 0 && free == CAPACITY {
                free = i
            }
            i += 1;
        }
        if duplicate {
            return Err(Error::Duplicate);
        }
        Ok((free, ticket(free, self.epoch)?))
    }

    /// Commit the first available slot and return its new generation.
    pub fn reserve(&mut self, site: usize, target: usize, got: usize) -> Result<usize> {
        if site == 0 {
            return Err(Error::Invalid);
        }
        let (free, generation) = self.plan(target, got)?;
        let Some(slot) = self.slots.get_mut(free) else {
            return Err(Error::Capacity);
        };
        *slot = Entry {
            site,
            target,
            got,
            generation,
        };
        self.epoch = generation;
        Ok(generation)
    }

    pub fn find(&self, id: usize) -> Result<(usize, Entry)> {
        if id == 0 {
            return Err(Error::Invalid);
        }
        let mut i = 0;
        while i < CAPACITY {
            if self.slots[i].generation == id {
                break;
            }
            i += 1
        }
        let e = *self.slots.get(i).ok_or(Error::Invalid)?;
        Ok((i, e))
    }
    // Used after restoration or to roll back an unpublished reservation.
    pub fn take(&mut self, id: usize) -> Result<usize> {
        let (i, e) = self.find(id)?;
        let Some(slot) = self.slots.get_mut(i) else {
            return Err(Error::Invalid);
        };
        *slot = EMPTY;
        Ok(e.site)
    }
}
