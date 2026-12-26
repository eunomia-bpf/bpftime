#define _GNU_SOURCE
#include "inline_hook.h"
#include <assert.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <pthread.h>
#include <errno.h>
#include <sys/wait.h>
#include <unistd.h>
#include <string.h>
#include <time.h>
#include <signal.h>
#include <sched.h>
#include <sys/mman.h>
#include <dlfcn.h>
extern uint64_t fixture(uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t);
extern double fp_fixture(double,double);
extern uint64_t recursive_fixture(uint64_t), relative_fixture(uint64_t);
static _Atomic unsigned entries,returns,nested_returns;
static _Atomic int parked,unpark;
// Capture both caller PCs before the dispatcher replaces them with return stubs.
static uintptr_t callers[2];
static unsigned entered, left;
static void save_caller(ih_context *c, void *user) {
    (void)user;
    assert(ih_saved_return_pc() == 0 && entered < 2);
#ifdef __x86_64__
    callers[entered++] = *(uintptr_t *)c->sp;
#else
    callers[entered++] = c->gpr[30];
#endif
}
static void check_caller(ih_context *c, void *user) {
    (void)user;
    assert(left < 2 && c->retval == left);
    uintptr_t expected = callers[1 - left++];
    assert(expected && ih_saved_return_pc() == expected);
    assert(recursive_fixture(0) == 0); // Reentrant entry bypasses callbacks.
    assert(ih_saved_return_pc() == expected);
}
static void saved_return_pc_test(void) {
    ih_site *site;
    ih_options opts = {save_caller, check_caller, 0, 0, IH_QUIESCENT};
    assert(ih_saved_return_pc() == 0);
    assert(ih_attach((void *)recursive_fixture, &opts, &site) == 0);
    assert(recursive_fixture(1) == 1);
    assert(entered == 2 && left == 2 && callers[0] != callers[1]);
    assert(ih_saved_return_pc() == 0);
    assert(ih_detach(site) == 0 && ih_reclaim_quiescent(site) == 0);
}

__attribute__((noinline, optimize("no-omit-frame-pointer")))
static uint64_t resolve_target(uint64_t depth, uint64_t a1, uint64_t a2, uint64_t a3,
                               uint64_t a4, uint64_t a5, uint64_t a6, uint64_t a7, uint64_t s8) {
    uint64_t out = depth + (s8 & 0);
    __asm__ volatile("" : "+r"(out) : "r"(a1), "r"(a2), "r"(a3), "r"(a4), "r"(a5), "r"(a6), "r"(a7), "r"(s8) : "memory");
    if (out > 0) {
        uint64_t child = resolve_target(out - 1, a1, a2, a3, a4, a5, a6, a7, s8);
        __asm__ volatile("" : "+r"(child) : : "memory");
        return child + 1;
    }
    return 0;
}

static uintptr_t res_callers[3], res_sps[3], res_resolved[2], res_stub;
static unsigned res_entered, res_left;

static uintptr_t frame_pointer(const ih_context *c) {
#ifdef __x86_64__
    return (uintptr_t)c->gpr[6];
#else
    return (uintptr_t)c->gpr[29];
#endif
}

static uintptr_t caller_pc(const ih_context *c) {
#ifdef __x86_64__
    return *(uintptr_t *)c->sp;
#else
    return (uintptr_t)c->gpr[30];
#endif
}

static void resolve_entry(ih_context *c, void *user) {
    (void)user;
    assert(res_entered < 3);
    uintptr_t pc = caller_pc(c);
    res_callers[res_entered] = pc;
    res_sps[res_entered] = (uintptr_t)c->sp;
    res_entered++;
    if (res_entered == 3) {
        uintptr_t fp1 = frame_pointer(c);
        uintptr_t fp0 = ((uintptr_t *)fp1)[0];
        uintptr_t raw1 = ((uintptr_t *)fp1)[1];
        uintptr_t raw0 = ((uintptr_t *)fp0)[1];
        assert(raw1 != res_callers[1] && raw0 != res_callers[0]);
        res_stub = raw1;
        size_t cur = SIZE_MAX;
        assert(ih_resolve_return_pc(0, (uintptr_t)c->sp, &cur) == 0 && cur == SIZE_MAX);
        assert(ih_resolve_return_pc(pc, (uintptr_t)c->sp, &cur) == pc && cur == SIZE_MAX);
        assert(ih_resolve_return_pc(raw1, fp1 + 1, 0) == raw1);
        // A valid stub would consume the cursor if the misaligned pointer were accepted.
        _Alignas(size_t) unsigned char buf[sizeof(size_t) + 1];
        memcpy(buf + 1, &cur, sizeof cur);
        assert(ih_resolve_return_pc(raw1, fp1 + 1, (size_t *)((uintptr_t)buf + 1)) == raw1);
        memcpy(&cur, buf + 1, sizeof cur);
        assert(cur == SIZE_MAX);
        res_resolved[1] = ih_resolve_return_pc(raw1, fp1 + 1, &cur);
        assert(res_resolved[1] && res_resolved[1] != raw1 && cur == 1);
        res_resolved[0] = ih_resolve_return_pc(raw0, fp0 + 1, &cur);
        assert(res_resolved[0] && res_resolved[0] != raw0 && cur == 0);
        // Skipping an inner frame above its entry SP resolves directly to the outer frame.
        size_t skip = SIZE_MAX;
        assert(ih_resolve_return_pc(raw0, res_sps[1] + 1, &skip) == res_resolved[0] && skip == 0);
    }
}

static void resolve_leave(ih_context *c, void *user) {
    (void)user;
    assert(res_left < 3);
    unsigned index = 2 - res_left;
    uintptr_t expected = ih_saved_return_pc();
    // Fast AArch64 entries omit x30. Check both resolved PCs against their own leaves.
    assert(expected && (!res_callers[index] || expected == res_callers[index]));
    if (index < 2) assert(expected == res_resolved[index]);
    if (res_left == 0) {
        uintptr_t fp1 = frame_pointer(c);
        uintptr_t fp0 = ((uintptr_t *)fp1)[0];
        uintptr_t raw1 = ((uintptr_t *)fp1)[1];
        uintptr_t raw0 = ((uintptr_t *)fp0)[1];
        assert(raw1 != res_callers[1] && raw0 != res_callers[0]);
        size_t cur = SIZE_MAX;
        assert(ih_resolve_return_pc(expected, (uintptr_t)c->sp, &cur) == expected && cur == SIZE_MAX);
        assert(ih_resolve_return_pc(raw1, fp1 + 1, &cur) == res_resolved[1] && cur == 1);
        assert(ih_resolve_return_pc(raw0, fp0 + 1, &cur) == res_resolved[0] && cur == 0);
        assert(ih_resolve_return_pc(raw0, fp0 + 1, &cur) == raw0 && cur == 0);
    }
    res_left++;
}

static _Atomic int res_sig_stop, res_sig_bad, res_sig_hits, res_sig_phase;
static uintptr_t sig_callers[3];
static unsigned sig_captured;
static pthread_t res_main_tid;

__attribute__((noinline))
static uint64_t call_resolve_target_2(void) {
    uint64_t r = resolve_target(2, 1, 2, 3, 4, 5, 6, 7, 8);
    __asm__ volatile("" : "+r"(r) : : "memory");
    return r;
}

static void res_sig_handler(int sig) {
    (void)sig;
    atomic_fetch_add(&res_sig_hits, 1);
    size_t cur = SIZE_MAX;
    uintptr_t resolved = ih_resolve_return_pc(res_stub, 0, &cur);
    uintptr_t saved = ih_saved_return_pc();
    if (atomic_load(&res_sig_phase) == 1) {
        // Leave-only stress: whenever saved_return_pc() == 0 we are strictly outside
        // any callback (idle or inside route() bookkeeping: prune/reserve/save/release),
        // so ih_resolve_return_pc must never read frames or advance cursor.
        if (saved == 0 && (resolved != res_stub || cur != SIZE_MAX)) {
            atomic_store(&res_sig_bad, 1);
        }
    } else if (resolved != res_stub) {
        if (resolved != sig_callers[0] && resolved != sig_callers[1] && resolved != sig_callers[2]) {
            atomic_store(&res_sig_bad, 2);
        }
    }
}

static void *res_sig_sender(void *arg) {
    (void)arg;
    while (!atomic_load(&res_sig_stop)) {
        pthread_kill(res_main_tid, SIGUSR2);
        sched_yield();
    }
    return 0;
}

static void resolve_sig_leave_only(ih_context *c, void *user) {
    (void)c;
    (void)user;
    if (ih_saved_return_pc() == 0) {
        atomic_store(&res_sig_bad, 3);
    }
}

static void resolve_sig_capture(ih_context *c, void *user) {
    (void)user;
    if (sig_captured < 3) {
        sig_callers[sig_captured++] = caller_pc(c);
    }
}

static void resolve_sig_entry(ih_context *c, void *user) {
    (void)c;
    (void)user;
    size_t cur = SIZE_MAX;
    uintptr_t resolved = ih_resolve_return_pc(res_stub, 0, &cur);
    if (resolved != res_stub && resolved != sig_callers[0] && resolved != sig_callers[1] &&
        resolved != sig_callers[2]) {
        atomic_store(&res_sig_bad, 4);
    }
}

static void resolve_return_pc_test(void) {
    const uint64_t modes[] = {0, IH_FAST_ABI, IH_INT_ONLY};
    size_t cur = SIZE_MAX;
    assert(ih_resolve_return_pc(0x1234, 0, &cur) == 0x1234 && cur == SIZE_MAX);
    assert(ih_resolve_return_pc(0x1234, 0, 0) == 0x1234);
    for (size_t i = 0; i < sizeof modes / sizeof modes[0]; ++i) {
        ih_site *site = 0;
        ih_options opts = {resolve_entry, resolve_leave, 0, 0, IH_QUIESCENT | modes[i]};
        res_entered = res_left = 0;
        res_stub = 0;
        assert(ih_attach((void *)resolve_target, &opts, &site) == 0);
        assert(resolve_target(2, 1, 2, 3, 4, 5, 6, 7, 8) == 2);
        assert(res_entered == 3 && res_left == 3 && res_stub != 0);
        assert(ih_resolve_return_pc(res_stub, 0, &cur) == res_stub && cur == SIZE_MAX);
        assert(ih_detach(site) == 0 && ih_reclaim_quiescent(site) == 0);
    }
    // Phase 1: leave-only signal preemption across route() prune/reserve/save/release windows.
    ih_site *site = 0;
    struct sigaction sa = {0}, old_sa = {0};
    sa.sa_handler = res_sig_handler;
    sigemptyset(&sa.sa_mask);
    assert(sigaction(SIGUSR2, &sa, &old_sa) == 0);
    res_main_tid = pthread_self();

    ih_options leave_only = {0, resolve_sig_leave_only, 0, 0, IH_QUIESCENT};
    assert(ih_attach((void *)resolve_target, &leave_only, &site) == 0);
    atomic_store(&res_sig_phase, 1);
    atomic_store(&res_sig_stop, 0);
    atomic_store(&res_sig_bad, 0);
    atomic_store(&res_sig_hits, 0);
    pthread_t sender;
    assert(pthread_create(&sender, 0, res_sig_sender, 0) == 0);
    for (unsigned i = 0; i < 4000; i++) {
        assert(call_resolve_target_2() == 2);
    }
    atomic_store(&res_sig_stop, 1);
    pthread_join(sender, 0);
    assert(atomic_load(&res_sig_hits) > 0 && atomic_load(&res_sig_bad) == 0);
    assert(ih_detach(site) == 0 && ih_reclaim_quiescent(site) == 0);

    // Phase 2: paired entry+leave signal preemption verifying resolved PCs are always valid.
    ih_options cap_opts = {resolve_sig_capture, 0, 0, 0, IH_QUIESCENT};
    assert(ih_attach((void *)resolve_target, &cap_opts, &site) == 0);
    assert(call_resolve_target_2() == 2 && sig_captured == 3);
    assert(ih_detach(site) == 0 && ih_reclaim_quiescent(site) == 0);

    ih_options sig_opts = {resolve_sig_entry, resolve_sig_leave_only, 0, 0, IH_QUIESCENT};
    assert(ih_attach((void *)resolve_target, &sig_opts, &site) == 0);
    atomic_store(&res_sig_phase, 2);
    atomic_store(&res_sig_stop, 0);
    atomic_store(&res_sig_bad, 0);
    atomic_store(&res_sig_hits, 0);
    assert(pthread_create(&sender, 0, res_sig_sender, 0) == 0);
    for (unsigned i = 0; i < 4000; i++) {
        assert(call_resolve_target_2() == 2);
    }
    atomic_store(&res_sig_stop, 1);
    pthread_join(sender, 0);
    assert(sigaction(SIGUSR2, &old_sa, 0) == 0);
    assert(atomic_load(&res_sig_hits) > 0 && atomic_load(&res_sig_bad) == 0);
    assert(ih_detach(site) == 0 && ih_reclaim_quiescent(site) == 0);
}

static void count_return(ih_context*c,void*u){(void)c;(void)u;atomic_fetch_add(&nested_returns,1);}
__attribute__((noinline,aligned(65536)))
static uint64_t park_fixture(uint64_t x){atomic_store(&parked,1);while(!atomic_load(&unpark))sched_yield();return x+1;}
static void *parker(void*u){(void)u;assert(park_fixture(41)==42);return 0;}
static void signal_handler(int sig);
static _Atomic int override_on,stop;
static uint64_t call(unsigned x){return fixture(x,2,3,4,5,6,7);}
static void reenter(ih_context *c,void *user){
    (void)c;
    unsigned *count=user;
    assert(++*count==1);
    assert(call(9)==36);
}
static void entry(ih_context *c,void *user){
    assert(user==(void*)123);assert(c->args[1]==2&&c->args[5]==6);
    assert(c->ip==(uintptr_t)fixture);
#ifdef __x86_64__
    assert((c->sp&15)==8);
#else
    assert((c->sp&15)==0);
#endif
    atomic_fetch_add(&entries,1);
}
static void leave(ih_context *c,void *user){(void)user;assert(c->retval>=27);atomic_fetch_add(&returns,1);}
static void replace(ih_context *c,void *user){(void)user;if(atomic_load(&override_on)){c->overridden=1;c->override_value=c->args[0]+100;}}
static void *worker(void *arg){unsigned x=(uintptr_t)arg;while(!atomic_load(&stop)){uint64_t v=call(x);assert(v==x+27||v==x+100);}return 0;}
static void signal_handler(int sig){(void)sig;int before=errno;uint64_t v=call(11);assert(v==38||v==111);assert(errno==before);}
static void clobber_fp(ih_context *c,void *u){(void)c;(void)u;
#ifdef __x86_64__
    __asm__ volatile("pxor %%xmm0,%%xmm0; pxor %%xmm1,%%xmm1":::"xmm0","xmm1");
#else
    __asm__ volatile("movi v0.16b,#0; movi v1.16b,#0":::"v0","v1");
#endif
}
#ifdef __x86_64__
static void clobber_registers(ih_context*c,void*u){(void)c;(void)u;__asm__ volatile("xor %%r10,%%r10; xor %%r11,%%r11; clc":::"r10","r11","cc");}
static void clobber_avx(ih_context*c,void*u){(void)c;(void)u;__asm__ volatile("vzeroall":::"xmm0","xmm1","xmm2","xmm3","xmm4","xmm5","xmm6","xmm7","xmm8","xmm9","xmm10","xmm11","xmm12","xmm13","xmm14","xmm15");}
#endif
static uint64_t ns(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return (uint64_t)t.tv_sec*1000000000+t.tv_nsec;}
extern uint64_t live_fixture(uint64_t);
static _Atomic unsigned long live_calls, live_hits;
static _Atomic int live_stop;
static void live_entry(ih_context*c,void*u){(void)c;(void)u;atomic_fetch_add(&live_hits,1);}
static void *live_worker(void*u){uint64_t x=(uintptr_t)u;while(!atomic_load(&live_stop)){assert(live_fixture(x)==x+1);atomic_fetch_add(&live_calls,1);}return 0;}
static void live_test(uint64_t mode){
    pthread_t t[16];ih_site*s=0;ih_options o={live_entry,0,0,0,IH_LIVE|mode};
    for(uintptr_t i=0;i<16;i++)assert(pthread_create(t+i,0,live_worker,(void*)i)==0);
    while(atomic_load(&live_calls)<10000)sched_yield();
    uint64_t start=ns();
    int rc=ih_attach((void*)live_fixture,&o,&s);
    uint64_t attach=ns()-start;
    if(rc)fprintf(stderr,"live attach %p returned %d (%s)\n",(void*)live_fixture,rc,strerror(-rc));
    assert(rc==0);
    while(atomic_load(&live_hits)<10000)sched_yield();
    for(unsigned i=0;i<20000;i++){assert(ih_detach(s)==0);assert(ih_enable(s)==0);}
    assert(ih_detach(s)==0);atomic_store(&live_stop,1);
    for(unsigned i=0;i<16;i++)pthread_join(t[i],0);
    assert(ih_reclaim_quiescent(s)==0);
    printf("live first attach: 16 threads, %lu calls, %lu hits, 20000 detach/enable cycles, attach %llu ns: PASS\n",atomic_load(&live_calls),atomic_load(&live_hits),(unsigned long long)attach);
}
static int pointer_override(int x){return x+100;}
static void pointer_test(void){
    int (*original)(int)=dlsym(RTLD_DEFAULT,"abs");assert(original);
    size_t page=sysconf(_SC_PAGESIZE);
    void**slot=mmap(0,page,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);assert(slot!=MAP_FAILED);
    *slot=(void*)original;assert(mprotect(slot,page,PROT_READ)==0);
    assert(ih_pointer_replace(slot,(void*)pointer_override,(void*)original)==-17);
    assert(*slot==(void*)original);
    uint64_t begin=ns();assert(ih_pointer_replace(slot,(void*)original,(void*)pointer_override)==0);uint64_t install=ns()-begin;
    assert(((int(*)(int))*slot)(7)==107);
    int (*volatile pointer_call)(int)=*slot;volatile unsigned sum=0;begin=ns();
    for(unsigned i=0;i<1000000;i++)sum+=pointer_call(7);
    printf("pointer replacement: install %llu ns; hit %.2f ns/call; checksum=%u\n",(unsigned long long)install,(double)(ns()-begin)/1000000,sum);
    assert(ih_pointer_replace(slot,(void*)pointer_override,(void*)original)==0);
    assert(((int(*)(int))*slot)(-42)==42);
    assert(ih_pointer_replace((void**)((char*)slot+1),0,0)==-22);
    assert(ih_pointer_replace((void**)live_fixture,0,0)==-95);
    assert(munmap(slot,page)==0);
#ifdef __x86_64__
    // The real RELRO GOT entry for an exported libc symbol, including its PLT caller.
    void **got;__asm__("lea abs@GOTPCREL(%%rip),%0":"=r"(got));
    void *saved=*got;assert(ih_pointer_replace(got,saved,(void*)pointer_override)==0);
    int (*volatile invoke_abs)(int)=original;
    extern int got_abs(int) __asm__("abs");
    assert(got_abs(7)==107);assert(((int(*)(int))*got)(7)==107);assert(invoke_abs(-42)==42);
    assert(ih_pointer_replace(got,(void*)pointer_override,saved)==0);assert(got_abs(-42)==42);
#endif
    puts("atomic pointer substitution, readonly slot, mismatch, restoration: PASS");
}
int main(void){
    saved_return_pc_test();
    resolve_return_pc_test();
    pointer_test();
    for(unsigned round=0;round<8;round++){atomic_store(&live_stop,0);atomic_store(&live_calls,0);atomic_store(&live_hits,0);live_test((round%3)*8);}
    unsigned char original[32];memcpy(original,(void*)fixture,32);
    assert(call(1)==28);ih_site *s=0;
    unsigned count=0;
    ih_options reentry={reenter,0,0,&count,IH_QUIESCENT};
    pid_t child=fork();assert(child>=0);
    if(child==0){
        close(0);
        errno=EAGAIN;
        int rc=ih_attach((void*)fixture,&reentry,&s);
        _exit(rc==-9 && !s && errno==EAGAIN ? 0 : 1);
    }
    int child_status;
    assert(waitpid(child,&child_status,0)==child&&WIFEXITED(child_status)&&WEXITSTATUS(child_status)==0);
    assert(ih_attach((void*)fixture,&reentry,&s)==0);
    assert(call(2)==29 && count==1);
    assert(ih_detach(s)==0 && ih_reclaim_quiescent(s)==0);
    s=0;
    ih_options o={entry,leave,replace,(void*)123,0};
    assert(ih_attach((void*)fixture,&o,&s)==-95&&s==0);
    assert(memcmp(original,(void*)fixture,32)==0);
    extern void rejected_fixture(void);
    ih_options rejected={0,0,0,0,IH_QUIESCENT};
    unsigned char rejected_bytes[32];memcpy(rejected_bytes,(void*)rejected_fixture,32);
    rejected.flags=IH_LIVE;
    assert(ih_attach((void*)rejected_fixture,&rejected,&s)==-95&&s==0);
    rejected.flags=IH_QUIESCENT;
    assert(ih_attach((void*)rejected_fixture,&rejected,&s)==-95&&s==0);
    assert(memcmp(rejected_bytes,(void*)rejected_fixture,32)==0);
    assert(ih_attach((void*)1,&rejected,&s)==-95&&s==0);
#ifdef __x86_64__
    // A single thread may publish a non-atomic window with signals masked.
    o.flags=IH_LIVE;assert(ih_attach((void*)fixture,&o,&s)==0&&s);
    assert(ih_detach(s)==0 && ih_reclaim_quiescent(s)==0);
    assert(memcmp(original,(void*)fixture,32)==0);
#endif
    o.flags=IH_QUIESCENT;int rc=ih_attach((void*)fixture,&o,&s);
    if(rc){fprintf(stderr,"attach: %d\n",rc);return 1;}
    assert(s);errno=EAGAIN;assert(call(1)==28);assert(errno==EAGAIN);
    assert(entries==1&&returns==1);
    atomic_store(&override_on,1);assert(call(7)==107);assert(entries==2&&returns==1);
    assert(ih_detach(s)==0);assert(call(7)==34);
    assert(ih_enable(s)==0);assert(call(7)==107);
    pid_t pid=fork();assert(pid>=0);
    if(pid==0){assert(call(5)==105);assert(ih_detach(s)==0);assert(call(5)==32);_exit(0);}
    int status;assert(waitpid(pid,&status,0)==pid);assert(WIFEXITED(status)&&WEXITSTATUS(status)==0);
    pthread_t threads[8];for(uintptr_t i=0;i<8;i++)assert(pthread_create(&threads[i],0,worker,(void*)i)==0);
    struct sigaction sa={0};sa.sa_handler=signal_handler;sigemptyset(&sa.sa_mask);assert(sigaction(SIGUSR1,&sa,0)==0);
    for(unsigned i=0;i<20000;i++){assert(ih_detach(s)==0);assert(ih_enable(s)==0);if(i%100==0)pthread_kill(threads[i%8],SIGUSR1);}
    pid=fork();assert(pid>=0);
    if(pid==0){assert(call(5)==105);assert(ih_detach(s)==0);assert(call(5)==32);_exit(0);}
    assert(waitpid(pid,&status,0)==pid);assert(WIFEXITED(status)&&WEXITSTATUS(status)==0);
    atomic_store(&stop,1);for(unsigned i=0;i<8;i++)pthread_join(threads[i],0);
    assert(ih_detach(s)==0);assert(ih_reclaim_quiescent(s)==0);
    assert(memcmp(original,(void*)fixture,32)==0);assert(call(1)==28);
    ih_options fp={clobber_fp,clobber_fp,0,0,IH_QUIESCENT};
    assert(ih_attach((void*)fp_fixture,&fp,&s)==0);assert(fp_fixture(1.25,2.5)==3.75);
    assert(ih_detach(s)==0);assert(ih_reclaim_quiescent(s)==0);
    #ifdef __x86_64__
    extern uint64_t register_fixture(void),check_register_fixture(void),redzone_fixture(void),check_redzone_fixture(void),avx_fixture(void),check_avx_fixture(void);
    ih_options regs={clobber_registers,0,0,0,IH_QUIESCENT};
    assert(ih_attach((void*)register_fixture,&regs,&s)==0);assert(check_register_fixture()==42);
    assert(ih_detach(s)==0);assert(ih_reclaim_quiescent(s)==0);
    assert(ih_attach((void*)redzone_fixture,&regs,&s)==0);assert(check_redzone_fixture()==42);
    assert(ih_detach(s)==0);assert(ih_reclaim_quiescent(s)==0);
    if(__builtin_cpu_supports("avx")){
        regs.entry=clobber_avx;assert(ih_attach((void*)avx_fixture,&regs,&s)==0);assert(check_avx_fixture()==42);
        assert(ih_detach(s)==0);assert(ih_reclaim_quiescent(s)==0);
    }
#endif
    ih_options nested={0,count_return,0,0,IH_QUIESCENT};
    assert(ih_attach((void*)recursive_fixture,&nested,&s)==0);
    assert(recursive_fixture(80)==80);assert(nested_returns==22);
    assert(ih_detach(s)==0);assert(ih_reclaim_quiescent(s)==0);
    rc=ih_attach((void*)relative_fixture,&nested,&s);if(rc){fprintf(stderr,"relative attach: %d address=%p\n",rc,(void*)relative_fixture);return 1;}
    assert(relative_fixture(23)==42);
    assert(ih_detach(s)==0);assert(ih_reclaim_quiescent(s)==0);
    assert(ih_attach((void*)park_fixture,&nested,&s)==0);
    pthread_t waiting;assert(pthread_create(&waiting,0,parker,0)==0);
    while(!atomic_load(&parked))sched_yield();
    assert(ih_detach(s)==0);assert(ih_reclaim_quiescent(s)==-16);
    atomic_store(&unpark,1);pthread_join(waiting,0);
    assert(ih_reclaim_quiescent(s)==0);
#ifdef __aarch64__
    extern uint64_t pac_fixture(uint64_t);
    for (uint64_t sf=0;sf<=IH_STACK_FRAME;sf+=IH_STACK_FRAME) {
        for (unsigned mode=0;mode<=16;mode+=8) {
            ih_options pac_leave=nested;
            pac_leave.flags=IH_QUIESCENT|mode|sf;
            unsigned before=atomic_load(&nested_returns);
            assert(ih_attach((void*)pac_fixture,&pac_leave,&s)==0);
            assert(pac_fixture(41)==42 && atomic_load(&nested_returns)==before+1);
            assert(ih_detach(s)==0 && ih_reclaim_quiescent(s)==0);
            ih_options pac_override={0,0,replace,0,IH_QUIESCENT|mode|sf};
            assert(ih_attach((void*)pac_fixture,&pac_override,&s)==0);
            assert(pac_fixture(41)==141);
            assert(ih_detach(s)==0 && ih_reclaim_quiescent(s)==0);
        }
    }
#endif
    int (*libc_abs)(int)=dlsym(RTLD_DEFAULT,"abs");assert(libc_abs);
    assert(ih_attach((void*)libc_abs,&nested,&s)==0);assert(libc_abs(-42)==42);
    assert(ih_detach(s)==0);assert(ih_reclaim_quiescent(s)==0);
    void *(*libc_copy)(void*,const void*,size_t)=dlsym(RTLD_DEFAULT,"memcpy");assert(libc_copy);
    char copied[32]={0};const char source[]="hooked memory copy";
    assert(ih_attach((void*)libc_copy,&nested,&s)==0);
    assert(libc_copy(copied,source,sizeof(source))==copied);assert(memcmp(copied,source,sizeof(source))==0);
    assert(ih_detach(s)==0);assert(ih_reclaim_quiescent(s)==0);
    void *(*libc_set)(void*,int,size_t)=dlsym(RTLD_DEFAULT,"memset");assert(libc_set);
    rc=ih_attach((void*)libc_set,&nested,&s);
    if(rc){fprintf(stderr,"memset attach %d, bytes",rc);for(int i=0;i<16;i++)fprintf(stderr," %02x",((unsigned char*)libc_set)[i]);fputc(10,stderr);}
    assert(rc==0);
    assert(libc_set(copied,42,sizeof(copied))==copied);for(unsigned i=0;i<sizeof(copied);i++)assert(copied[i]==42);
    assert(ih_detach(s)==0);assert(ih_reclaim_quiescent(s)==0);
    // Compare fixed-count loops on the same target and compiler-generated call path.
    const unsigned n=1000000;volatile uint64_t result=0;
    uint64_t start=ns();for(unsigned i=0;i<n;i++)result+=call(i);uint64_t baseline=ns()-start;
    ih_options bench={0,0,0,0,IH_QUIESCENT};assert(ih_attach((void*)fixture,&bench,&s)==0);
    start=ns();for(unsigned i=0;i<n;i++)result+=call(i);uint64_t empty=ns()-start;
    assert(ih_detach(s)==0);assert(ih_reclaim_quiescent(s)==0);
    bench.entry=clobber_fp;assert(ih_attach((void*)fixture,&bench,&s)==0);
    start=ns();for(unsigned i=0;i<n;i++)result+=call(i);uint64_t hooked=ns()-start;
    printf("baseline %.2f ns/call; dispatch %.2f ns/call; entry %.2f ns/call; n=%u checksum=%llu\n",(double)baseline/n,(double)empty/n,(double)hooked/n,n,(unsigned long long)result);
    assert(ih_detach(s)==0);assert(ih_reclaim_quiescent(s)==0);
    puts("entry, return, override, detach, 8-thread churn, fork, FP forwarding, 22-frame bound, signal reentry, parked return, relocation, byte restoration: PASS");
}
