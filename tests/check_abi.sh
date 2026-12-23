#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
case ${1:-native} in
    native) cc=cc; path=target/release; triple=x86_64-unknown-linux-gnu ;;
    aarch64) cc=aarch64-linux-gnu-gcc; triple=aarch64-unknown-linux-gnu; path=target/$triple/release ;;
    *) exit 2 ;;
esac
export LC_ALL=C
lib=$path/libinline_hook
symbols='ih_attach ih_detach ih_enable ih_got_attach ih_got_find ih_pointer_replace ih_reclaim_quiescent ih_resolve_return_pc ih_saved_return_pc ih_set_leave'
test "$(nm -D --defined-only -j "$lib.so" | sort)" = "$(printf '%s\n' $symbols)"
for symbol in $symbols; do
    readelf -Ws "$lib.a" | awk -v name="$symbol" '
        $5=="GLOBAL" && $7!="UND" && $8==name {found++}
        END {exit found!=1}'
done
"$cc" -std=c11 -Wall -Werror -Iinclude -fsyntax-only -x c - <<'C'
#define _GNU_SOURCE
#include <stddef.h>
#include <ucontext.h>
#include <sys/syscall.h>
#include "inline_hook.h"
#define CHECK(x) _Static_assert((x), #x)
#ifdef __x86_64__
CHECK(offsetof(ucontext_t, uc_mcontext.gregs[REG_RIP]) == 168 && SYS_rt_sigreturn == 15);
#else
CHECK(offsetof(ucontext_t, uc_mcontext.pc) == 440 && SYS_rt_sigreturn == 139);
#endif
#define AT(t,f,o) CHECK(offsetof(ih_##t,f)==o)
CHECK(IH_QUIESCENT==1 && IH_LIVE==2 && IH_HOTPATCH==4 && IH_FAST_ABI==8 && IH_INT_ONLY==16 && IH_STACK_FRAME==32);
CHECK(sizeof(ih_context)==368 && _Alignof(ih_context)==8);
AT(context,args,0);
AT(context,retval,64);
AT(context,sp,72);
AT(context,ip,80);
AT(context,flags,88);
AT(context,override_value,96);
AT(context,overridden,104);
AT(context,gpr,112);
CHECK(sizeof(ih_options)==40 && _Alignof(ih_options)==8);
AT(options,entry,0);
AT(options,leave,8);
AT(options,replace,16);
AT(options,user,24);
AT(options,flags,32);
typedef void (*callback)(ih_context *, void *);
int ih_attach(void *, const ih_options *, ih_site **);
int ih_detach(ih_site *);
int ih_enable(ih_site *);
int ih_set_leave(ih_site *, callback);
uintptr_t ih_saved_return_pc(void);
uintptr_t ih_resolve_return_pc(uintptr_t, uintptr_t, size_t *);
int ih_reclaim_quiescent(ih_site *);
int ih_got_attach(void **, const ih_options *, ih_site **);
int ih_got_find(const char *, const char *, void ***);
int ih_pointer_replace(void **, void *, void *);
C
# Check the actual public Rust definitions, independently of the C declaration.
{
    echo '#![no_std]'
    echo 'use core::{ffi::c_void,mem::{align_of,offset_of,size_of}};'
    sed -n '/^#\[repr(u32)\]/,/^}/p' core/src/lib.rs
    sed -n '/^.*Portable callback/,/^}/p' core/src/abi.rs
    sed -n '/^pub type Callback/,/^pub struct Site/{ /^pub struct Site/!p; }' ffi/rust/src/lib.rs | sed '$d'
    cat <<'RS'
const _: () = {
    assert!(size_of::<Context>()==368 && align_of::<Context>()==8);
    assert!(offset_of!(Context,args)==0 && offset_of!(Context,retval)==64);
    assert!(offset_of!(Context,sp)==72 && offset_of!(Context,ip)==80 && offset_of!(Context,flags)==88);
    assert!(offset_of!(Context,override_value)==96 && offset_of!(Context,overridden)==104);
    assert!(offset_of!(Context,gpr)==112);
    assert!(size_of::<Options>()==40 && align_of::<Options>()==8);
    assert!(offset_of!(Options,entry)==0 && offset_of!(Options,leave)==8 && offset_of!(Options,replace)==16);
    assert!(offset_of!(Options,user)==24 && offset_of!(Options,flags)==32);
    assert!(Error::Invalid as i32 == -22 && Error::Duplicate as i32 == -17);
    assert!(Error::Unsupported as i32 == -95 && Error::Range as i32 == -34);
    assert!(Error::Capacity as i32 == -28 && Error::Validation as i32 == -74);
};
RS
} | rustc -Dwarnings --edition=2021 --crate-type lib --emit metadata --target "$triple" -o target/abi-$triple.rmeta -
# The C integration suite also exercises busy reclamation (-16).
grep -q -- '-16 busy' include/inline_hook.h
echo "$triple ABI verified"
