//! Panic-free ring-buffer protocols behind a C ABI.
//!
//! Two userspace ring layouts live here:
//!
//! 1. The BPF `BPF_MAP_TYPE_RINGBUF` ring: 8-byte `{len,fd}` record headers
//!    with libbpf-compatible BUSY/DISCARD bits, power-of-two data area and
//!    acquire/release producer/consumer positions.
//! 2. The software perf-event ring: 8-byte aligned `perf_event_header`
//!    records that may wrap across the end of the data area, with a
//!    monotonically increasing head/tail pair and one byte of slack.
//!
//! All state is referenced through raw pointers into caller-owned shared
//! memory: this crate performs no allocation, no locking and no errno write.
//! Every arithmetic step is explicitly checked; failures return negative
//! errno-style codes instead of panicking.
use core::ffi::c_void;
use core::ptr;

use crate::shm_atomic::{
    copy_bytes, exchange_u32_acqrel, load_u32_acquire, load_u64_acquire,
    store_u32_release, store_u64_release,
};

// Errno values (identical on Linux and Darwin for this small set).
const E2BIG: i32 = 7;
const EINVAL: i32 = 22;
const ENOSPC: i32 = 28;

// BPF ring buffer header protocol (linux/bpf.h, libbpf ringbuf).
const RINGBUF_BUSY_BIT: u32 = 1 << 31;
const RINGBUF_DISCARD_BIT: u32 = 1 << 30;
const RINGBUF_HEADER_BITS: u32 = RINGBUF_BUSY_BIT | RINGBUF_DISCARD_BIT;
const RINGBUF_HDR_SZ: usize = 8;

// Software perf event record protocol (linux/perf_event.h uapi).
const PERF_RECORD_SAMPLE: u32 = 9;
const PERF_RECORD_LOST: u32 = 2;
const PERF_RECORD_ALIGN: usize = 8;
const PERF_SAMPLE_RAW_SZ: usize = 12;
const PERF_SAMPLE_LOST_SZ: usize = 32;
const PERF_MAX_PAYLOAD: usize =
    u16::MAX as usize - PERF_SAMPLE_RAW_SZ - (PERF_RECORD_ALIGN - 1);

#[repr(C)]
struct RingbufHeader {
    len: u32,
    fd: i32,
}

#[repr(C)]
struct PerfEventHeader {
    typ: u32,
    misc: u16,
    size: u16,
}

#[repr(C)]
struct PerfSampleRaw {
    header: PerfEventHeader,
    payload_size: u32,
}

#[repr(C)]
struct PerfSampleLost {
    header: PerfEventHeader,
    id: u64,
    lost: u64,
    sample_id: u64,
}

/// Consumer callback for [`bpftime_rs_ringbuf_fetch`]; a negative return
/// stops draining and is propagated to the caller.
pub type RingbufFetchCb =
    extern "C" fn(ctx: *mut c_void, data: *mut c_void, len: usize) -> i32;

/// Round a published record length up to the next 8-byte record size,
/// mirroring libbpf's `roundup_len()` (top two header bits stripped).
fn roundup_len(len: u32) -> Option<u64> {
    let payload = (len & !RINGBUF_HEADER_BITS) as u64;
    payload
        .checked_add(RINGBUF_HDR_SZ as u64)?
        .checked_add((PERF_RECORD_ALIGN - 1) as u64)
        .map(|v| v & !((PERF_RECORD_ALIGN - 1) as u64))
}

/// Copy `size` bytes at ring `offset` into the power-of-two data area,
/// splitting into two contiguous copies when the write straddles the end.
///
/// # Safety
/// `base` must point at `ring_size` writable bytes, `src` at `size` readable
/// bytes, and `ring_size` must be a non-zero power of two.
unsafe fn write_wrapped(
    base: *mut u8,
    ring_size: usize,
    offset: u64,
    src: *const u8,
    size: usize,
) {
    if size == 0 {
        return;
    }
    let start = (offset as usize) & (ring_size - 1);
    let first_len = ring_size - start;
    if size <= first_len {
        copy_bytes(src, base.wrapping_byte_add(start), size);
    } else {
        copy_bytes(src, base.wrapping_byte_add(start), first_len);
        copy_bytes(src.wrapping_byte_add(first_len), base,
                   size - first_len);
    }
}

/// Append a (possibly two-part) record to a software perf-event ring.
///
/// Returns 0 on success, `-ENOSPC` when the ring cannot hold the record and
/// `-EINVAL` on invalid ring state or overflowing arithmetic.
///
/// # Safety
/// The head/tail pointers must reference atomic u64 words and `base` a
/// `ring_size`-byte power-of-two data area owned by the caller.
unsafe fn append_record_parts(
    head: *mut u64,
    tail: *const u64,
    base: *mut u8,
    ring_size: usize,
    first: *const u8,
    first_size: usize,
    second: *const u8,
    second_size: usize,
    padding: usize,
) -> i32 {
    let record_size = match first_size
        .checked_add(second_size)
        .and_then(|v| v.checked_add(padding))
    {
        Some(v) => v,
        None => return -EINVAL,
    };
    if record_size > ring_size {
        return -ENOSPC;
    }
    let data_head = load_u64_acquire(head);
    let data_tail = load_u64_acquire(tail);
    if data_head < data_tail {
        return -EINVAL;
    }
    let used = (data_head - data_tail) as usize;
    if used >= ring_size {
        return -ENOSPC;
    }
    // Keep one byte empty so head == tail only ever means "empty".
    if ring_size - used <= record_size {
        return -ENOSPC;
    }
    write_wrapped(base, ring_size, data_head, first, first_size);
    if second_size > 0 && !second.is_null() {
        let second_off = match data_head.checked_add(first_size as u64) {
            Some(v) => v,
            None => return -EINVAL,
        };
        write_wrapped(base, ring_size, second_off, second, second_size);
    }
    let new_head = match data_head.checked_add(record_size as u64) {
        Some(v) => v,
        None => return -EINVAL,
    };
    store_u64_release(head, new_head);
    0
}

// ---------------------------------------------------------------------------
// BPF ring buffer (BPF_MAP_TYPE_RINGBUF)
// ---------------------------------------------------------------------------

/// `bpf_ringbuf_query()`: lock-free reads of ring positions.
///
/// `flags` follows the uapi ordering: 0 = available data, 1 = ring size,
/// 2 = consumer position, 3 = producer position; unknown flags return 0.
///
/// # Safety
/// `consumer_pos`/`producer_pos` must point at valid atomic u64 words.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_ringbuf_query(
    consumer_pos: *const u64,
    producer_pos: *const u64,
    max_ent: u32,
    flags: u64,
) -> u64 {
    if consumer_pos.is_null() || producer_pos.is_null() || max_ent == 0 {
        return 0;
    }
    match flags {
        0 => {
            let cons = load_u64_acquire(consumer_pos);
            let prod = load_u64_acquire(producer_pos);
            prod.wrapping_sub(cons)
        }
        1 => max_ent as u64,
        2 => load_u64_acquire(consumer_pos),
        3 => load_u64_acquire(producer_pos),
        _ => 0,
    }
}

/// Whether the oldest published record is ready for a consumer.
///
/// # Safety
/// All pointers must reference the caller's initialised ring storage.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_ringbuf_has_data(
    data: *const u8,
    consumer_pos: *const u64,
    producer_pos: *const u64,
    max_ent: u32,
) -> u8 {
    let cap = max_ent as usize;
    if data.is_null() || consumer_pos.is_null() || producer_pos.is_null()
        || cap == 0 || !cap.is_power_of_two()
    {
        return 0;
    }
    let cons = load_u64_acquire(consumer_pos);
    let prod = load_u64_acquire(producer_pos);
    if cons >= prod {
        return 0;
    }
    let off = (cons as usize) & (cap - 1);
    let len = load_u32_acquire(data.wrapping_byte_add(off) as *const u32);
    u8::from(len & RINGBUF_BUSY_BIT == 0)
}

/// Reserve a record of `size` payload bytes and return its sample pointer.
///
/// The caller holds the cross-process reserve lock; this function only
/// implements the libbpf-compatible header/position protocol. On failure it
/// returns null and stores a negative errno code in `*err_out` when provided.
///
/// # Safety
/// `data` must point at `max_ent` writable bytes and the position pointers at
/// valid atomic u64 words; `max_ent` must be a non-zero power of two.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_ringbuf_reserve(
    data: *mut u8,
    consumer_pos: *const u64,
    producer_pos: *mut u64,
    max_ent: u32,
    size: usize,
    fd: i32,
    err_out: *mut i32,
) -> *mut u8 {
    let fail = |code: i32| -> *mut u8 {
        if !err_out.is_null() {
            err_out.write(code);
        }
        ptr::null_mut()
    };
    if data.is_null() || consumer_pos.is_null() || producer_pos.is_null() {
        return fail(-EINVAL);
    }
    let cap = max_ent as usize;
    if cap == 0 || !cap.is_power_of_two() {
        return fail(-EINVAL);
    }
    if size & (RINGBUF_HEADER_BITS as usize) != 0 {
        return fail(-E2BIG);
    }
    let total = match size
        .checked_add(RINGBUF_HDR_SZ)
        .and_then(|v| v.checked_add(PERF_RECORD_ALIGN - 1))
        .map(|v| v & !(PERF_RECORD_ALIGN - 1))
    {
        Some(v) => v,
        None => return fail(-E2BIG),
    };
    if total > cap {
        return fail(-E2BIG);
    }

    let cons = load_u64_acquire(consumer_pos);
    let prod = load_u64_acquire(producer_pos);
    let mask = cap - 1;
    let off = (prod as usize) & mask;
    let need_padding = off.checked_add(total).map_or(true, |end| end > cap);
    let record_pos = if need_padding {
        // Wrap to the next lap: prod - off + cap.
        match (prod as usize)
            .checked_sub(off)
            .and_then(|v| v.checked_add(cap))
        {
            Some(v) => v as u64,
            None => return fail(-ENOSPC),
        }
    } else {
        prod
    };
    if record_pos < cons {
        return fail(-ENOSPC);
    }
    if (record_pos - cons) as usize + total > cap
        || (record_pos as usize).checked_add(total).is_none()
    {
        return fail(-ENOSPC);
    }

    let header_off = if need_padding {
        let pad_len = match cap
            .checked_sub(off)
            .and_then(|v| v.checked_sub(RINGBUF_HDR_SZ))
        {
            Some(v) => v as u32,
            None => return fail(-ENOSPC),
        };
        let pad = data.wrapping_byte_add(off) as *mut RingbufHeader;
        ptr::addr_of_mut!((*pad).fd).write(fd);
        store_u32_release(
            ptr::addr_of_mut!((*pad).len),
            pad_len | RINGBUF_DISCARD_BIT,
        );
        0usize
    } else {
        off
    };

    let header = data.wrapping_byte_add(header_off) as *mut RingbufHeader;
    ptr::addr_of_mut!((*header).fd).write(fd);
    let size32 = match u32::try_from(size) {
        Ok(v) => v,
        Err(_) => return fail(-E2BIG),
    };
    store_u32_release(
        ptr::addr_of_mut!((*header).len),
        size32 | RINGBUF_BUSY_BIT,
    );
    store_u64_release(producer_pos, record_pos + total as u64);

    match header_off.checked_add(RINGBUF_HDR_SZ) {
        Some(sample_off) if sample_off <= cap => data.wrapping_byte_add(sample_off),
        _ => fail(-ENOSPC),
    }
}

/// Commit or discard a reserved record by clearing its BUSY header bit.
///
/// # Safety
/// `sample` must be a pointer previously returned by
/// [`bpftime_rs_ringbuf_reserve`] for the same live ring.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_ringbuf_submit(
    data: *mut u8,
    max_ent: u32,
    sample: *const u8,
    discard: u8,
) -> i32 {
    let cap = max_ent as usize;
    if data.is_null() || sample.is_null() || cap == 0 || !cap.is_power_of_two()
    {
        return -EINVAL;
    }
    let sample_addr = sample as usize;
    let data_addr = data as usize;
    if sample_addr < data_addr {
        return -EINVAL;
    }
    let diff = sample_addr - data_addr;
    if diff < RINGBUF_HDR_SZ || diff > cap {
        return -EINVAL;
    }
    let hdr_offset = match cap
        .checked_add(diff)
        .and_then(|v| v.checked_sub(RINGBUF_HDR_SZ))
    {
        Some(v) => v & (cap - 1),
        None => return -EINVAL,
    };
    let header = data.wrapping_byte_add(hdr_offset) as *mut RingbufHeader;
    let len_ptr = ptr::addr_of_mut!((*header).len);
    let mut new_len = load_u32_acquire(len_ptr) & !RINGBUF_BUSY_BIT;
    if discard != 0 {
        new_len |= RINGBUF_DISCARD_BIT;
    }
    exchange_u32_acqrel(len_ptr, new_len);
    0
}

/// Drain every committed record, invoking `cb` for each payload.
///
/// Stops at the first still-BUSY header or a negative callback result.
/// Returns the number of records delivered, or the negative callback error.
///
/// # Safety
/// All pointers must reference the caller's initialised ring storage and
/// `cb` must be a valid function pointer.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_ringbuf_fetch(
    data: *const u8,
    producer_pos: *const u64,
    consumer_pos: *mut u64,
    max_ent: u32,
    cb: Option<RingbufFetchCb>,
    ctx: *mut c_void,
) -> i32 {
    let cap = max_ent as usize;
    if data.is_null() || producer_pos.is_null() || consumer_pos.is_null()
        || cap == 0 || !cap.is_power_of_two()
    {
        return -EINVAL;
    }
    let callback = match cb {
        Some(f) => f,
        None => return -EINVAL,
    };
    let mask = cap - 1;
    let mut cons = load_u64_acquire(consumer_pos);
    let mut cnt: i64 = 0;
    loop {
        let mut got_new_data = false;
        let prod = load_u64_acquire(producer_pos);
        while cons < prod {
            let off = (cons as usize) & mask;
            let len = load_u32_acquire(data.wrapping_byte_add(off) as *const u32);
            if len & RINGBUF_BUSY_BIT != 0 {
                return cnt as i32;
            }
            got_new_data = true;
            let step = match roundup_len(len) {
                Some(v) => v,
                None => return cnt as i32,
            };
            cons = match cons.checked_add(step) {
                Some(v) => v,
                None => return cnt as i32,
            };
            if len & RINGBUF_DISCARD_BIT == 0 {
                let sample_off = match off.checked_add(RINGBUF_HDR_SZ) {
                    Some(v) if v <= cap => v,
                    _ => return cnt as i32,
                };
                let payload_len = (len & !RINGBUF_HEADER_BITS) as usize;
                let rc = callback(
                    ctx,
                    data.wrapping_byte_add(sample_off) as *mut c_void,
                    payload_len,
                );
                if rc < 0 {
                    store_u64_release(consumer_pos, cons);
                    return rc;
                }
                cnt = cnt.saturating_add(1);
            }
            store_u64_release(consumer_pos, cons);
        }
        if !got_new_data {
            break;
        }
    }
    cnt as i32
}

// ---------------------------------------------------------------------------
// Software perf event ring
// ---------------------------------------------------------------------------

/// Publish the data-section geometry in the `perf_event_mmap_page` header.
///
/// The caller has allocated and zeroed the mapping; only the two geometry
/// fields are written here.
///
/// # Safety
/// Both pointers must reference writable atomic u64 words and `ring_size`
/// must be a non-zero power of two.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_perf_ring_init(
    data_offset: *mut u64,
    data_size: *mut u64,
    page_size: u64,
    ring_size: u64,
) -> i32 {
    if data_offset.is_null() || data_size.is_null() || ring_size == 0
        || !ring_size.is_power_of_two()
    {
        return -EINVAL;
    }
    store_u64_release(data_offset, page_size);
    store_u64_release(data_size, ring_size);
    0
}

/// Whether the consumer has at least one unread record.
///
/// # Safety
/// Both pointers must reference valid atomic u64 words.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_perf_ring_has_data(
    data_head: *const u64,
    data_tail: *const u64,
) -> u8 {
    if data_head.is_null() || data_tail.is_null() {
        return 0;
    }
    u8::from(load_u64_acquire(data_head) != load_u64_acquire(data_tail))
}

/// Append a `PERF_RECORD_SAMPLE` frame carrying `size` payload bytes.
///
/// Returns 0 on success, `-E2BIG` for an oversized payload, `-ENOSPC` when
/// the ring is full and `-EINVAL` on invalid arguments.
///
/// # Safety
/// `head`/`tail` must reference the ring's atomic position words, `base` its
/// `ring_size`-byte power-of-two data area, and `buf` `size` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_perf_ring_append(
    head: *mut u64,
    tail: *const u64,
    base: *mut u8,
    ring_size: usize,
    buf: *const u8,
    size: usize,
) -> i32 {
    if head.is_null() || tail.is_null() || base.is_null()
        || ring_size == 0 || !ring_size.is_power_of_two()
        || (size > 0 && buf.is_null())
    {
        return -EINVAL;
    }
    if size > PERF_MAX_PAYLOAD {
        return -E2BIG;
    }
    let record_size = match size
        .checked_add(PERF_SAMPLE_RAW_SZ)
        .and_then(|v| v.checked_add(PERF_RECORD_ALIGN - 1))
        .map(|v| v & !(PERF_RECORD_ALIGN - 1))
    {
        Some(v) => v,
        None => return -E2BIG,
    };
    let header_size = match u16::try_from(record_size) {
        Ok(v) => v,
        Err(_) => return -E2BIG,
    };
    // perf_sample_raw.size is the record size minus the 12-byte raw sample
    // prefix (8-byte perf_event_header + 4-byte size field).
    let payload_size = match u32::try_from(record_size - PERF_SAMPLE_RAW_SZ) {
        Ok(v) => v,
        Err(_) => return -E2BIG,
    };
    let raw = PerfSampleRaw {
        header: PerfEventHeader {
            typ: PERF_RECORD_SAMPLE,
            misc: 0,
            size: header_size,
        },
        payload_size,
    };
    let padding = record_size - PERF_SAMPLE_RAW_SZ - size;
    append_record_parts(
        head,
        tail,
        base,
        ring_size,
        &raw as *const PerfSampleRaw as *const u8,
        PERF_SAMPLE_RAW_SZ,
        buf,
        size,
        padding,
    )
}

/// Append a `PERF_RECORD_LOST` frame accounting for `lost` dropped samples.
///
/// Returns 0 on success or a negative errno-style code like
/// [`bpftime_rs_perf_ring_append`].
///
/// # Safety
/// The position words and data area must be initialised as in
/// [`bpftime_rs_perf_ring_append`].
#[no_mangle]
pub unsafe extern "C" fn bpftime_rs_perf_ring_append_lost(
    head: *mut u64,
    tail: *const u64,
    base: *mut u8,
    ring_size: usize,
    lost: u64,
) -> i32 {
    if head.is_null() || tail.is_null() || base.is_null()
        || ring_size == 0 || !ring_size.is_power_of_two()
    {
        return -EINVAL;
    }
    let record = PerfSampleLost {
        header: PerfEventHeader {
            typ: PERF_RECORD_LOST,
            misc: 0,
            size: PERF_SAMPLE_LOST_SZ as u16,
        },
        id: 0,
        lost,
        sample_id: 0,
    };
    append_record_parts(
        head,
        tail,
        base,
        ring_size,
        &record as *const PerfSampleLost as *const u8,
        PERF_SAMPLE_LOST_SZ,
        ptr::null(),
        0,
        0,
    )
}
