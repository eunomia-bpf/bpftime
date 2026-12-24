package main

/*
void start_mode(int);
int observe(void);
void finish_mode(int);
*/
import "C"

import (
	"os"
	"runtime"
	"sync"
	"syscall"

	"github.com/eunomia-bpf/verihook/bindings/go"
)

//go:noinline
func grow(depth int) byte {
	var page [1024]byte
	page[depth] = byte(depth)
	if depth > 0 {
		page[depth] += grow(depth - 1)
	}
	if C.observe() != 1 {
		panic("libc result")
	}
	runtime.KeepAlive(&page)
	return page[depth]
}

func main() {
	if pc, cursor := verihook.ResolveReturnPC(42, 0, ^uintptr(0)); pc != 42 || cursor != ^uintptr(0) || verihook.SavedReturnPC() != 0 {
		panic("return state outside callback")
	}
	if s, rc := verihook.Attach(nil, verihook.Options{Flags: verihook.Live}); rc != -22 || s.Valid() {
		panic("null attach")
	}
	for _, mode := range []int{0, 8, 16} {
		C.start_mode(C.int(mode))
		var workers sync.WaitGroup
		workers.Add(256)
		for i := 0; i < 256; i++ {
			go func() {
				defer workers.Done()
				grow(64)
			}()
		}
		for i := 0; i < 8; i++ {
			runtime.GC()
			if err := syscall.Kill(os.Getpid(), syscall.SIGURG); err != nil {
				panic(err)
			}
		}
		workers.Wait()
		C.finish_mode(256 * 65)
	}
	println("Go cgo passed")
}
