// Package verihook exposes the native ABI. Use C function pointers and C-owned
// storage for callbacks and user data. Serialize changes and keep both alive
// until reclamation. An attach error may still return a site that needs repair.
package verihook

/*
#cgo LDFLAGS: -linline_hook
#include "../c/inline_hook.h"
#include <stdlib.h>
*/
import "C"
import "unsafe"

const (
	Quiescent  = C.IH_QUIESCENT
	Live       = C.IH_LIVE
	Hotpatch   = C.IH_HOTPATCH
	FastABI    = C.IH_FAST_ABI
	IntOnly    = C.IH_INT_ONLY
	StackFrame = C.IH_STACK_FRAME
)

type Site struct{ handle *C.ih_site }

type Options struct {
	Entry, Leave, Replace, User unsafe.Pointer
	Flags                       uint64
}

func (o Options) native() C.ih_options {
	return C.ih_options{entry: C.ih_callback(o.Entry), leave: C.ih_callback(o.Leave),
		replace: C.ih_callback(o.Replace), user: o.User, flags: C.uint64_t(o.Flags)}
}

func Attach(target unsafe.Pointer, options Options) (Site, int) {
	var s Site
	o := options.native()
	rc := C.ih_attach(target, &o, &s.handle)
	return s, int(rc)
}

func Find(module, symbol string) (*unsafe.Pointer, int) {
	m, n := C.CString(module), C.CString(symbol)
	defer C.free(unsafe.Pointer(m))
	defer C.free(unsafe.Pointer(n))
	var slot *unsafe.Pointer
	rc := C.ih_got_find(m, n, &slot)
	return slot, int(rc)
}

func AttachSlot(slot *unsafe.Pointer, options Options) (Site, int) {
	var s Site
	o := options.native()
	rc := C.ih_got_attach(slot, &o, &s.handle)
	return s, int(rc)
}

func Replace(slot *unsafe.Pointer, expected, replacement unsafe.Pointer) int {
	return int(C.ih_pointer_replace(slot, expected, replacement))
}

func (s Site) Valid() bool { return s.handle != nil }
func (s Site) Detach() int { return int(C.ih_detach(s.handle)) }
func (s Site) Enable() int { return int(C.ih_enable(s.handle)) }
func (s Site) SetLeave(cb unsafe.Pointer) int {
	return int(C.ih_set_leave(s.handle, C.ih_callback(cb)))
}

// ReclaimQuiescent requires external quiescence and invalidates all copies on success.
func (s Site) ReclaimQuiescent() int { return int(C.ih_reclaim_quiescent(s.handle)) }

// SavedReturnPC reads the current OS thread's leave callback state.
func SavedReturnPC() uintptr { return uintptr(C.ih_saved_return_pc()) }

// ResolveReturnPC returns the caller PC and the cursor for the next outer frame.
// Start the walk with ^uintptr(0) and keep it on the same OS thread.
func ResolveReturnPC(pc, minSP, cursor uintptr) (uintptr, uintptr) {
	c := C.size_t(cursor)
	result := C.ih_resolve_return_pc(C.uintptr_t(pc), C.uintptr_t(minSP), &c)
	return uintptr(result), uintptr(c)
}
