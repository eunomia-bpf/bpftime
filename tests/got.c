#define _GNU_SOURCE
#include "inline_hook.h"
#include <assert.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <stdio.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <unistd.h>
#include <time.h>
#include <dlfcn.h>
/* Calls go through an eagerly bound, full-RELRO JUMP_SLOT in this PIE. */
static _Atomic unsigned hits, returns, stop;
static void entry(ih_context *c, void *u) { (void)u; assert((int)c->args[0]<0); atomic_fetch_add(&hits,1); }
static void leave(ih_context *c, void *u) { (void)u; assert(c->retval>0); atomic_fetch_add(&returns,1); }
static void replace(ih_context *c, void *u) { (void)u; c->overridden=1;c->override_value=123; }
static int replacement(int x) { (void)x; return 123; }
extern int call(int);
static void *worker(void *p) { (void)p;while(!atomic_load(&stop)) assert(call(-7)==7); return 0; }
static unsigned long long now(void) {struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return (unsigned long long)t.tv_sec*1000000000+t.tv_nsec;}
static void exercise(uint64_t mode) {
 atomic_store(&stop,0);atomic_store(&hits,0);atomic_store(&returns,0);
 void **slot=0;assert(ih_got_find("","abs",&slot)==0 && slot);
 void *original=atomic_load((_Atomic(void*)*)slot);
 assert(ih_pointer_replace(slot,original,(void*)replacement)==0);assert(call(-7)==123);
 assert(ih_pointer_replace(slot,(void*)replacement,original)==0);assert(call(-7)==7);
 assert(ih_got_find("","missing_symbol_ih",&slot)==-95);
 assert(ih_got_find("","abs",&slot)==0);
 ih_options o={entry,leave,0,0,IH_LIVE|mode};ih_site *s=0;
 pthread_t t[8];for(unsigned i=0;i<8;i++)assert(pthread_create(t+i,0,worker,0)==0);
 assert(ih_got_attach(slot,&o,&s)==0);
 ih_site *stale=s,*duplicate=0;
 assert(ih_got_attach(slot,&o,&duplicate)==-17 && !duplicate);
 while(!atomic_load(&hits))sched_yield();
 for(unsigned i=0;i<20000;i++){assert(ih_detach(s)==0);assert(ih_enable(s)==0);}
 atomic_store(&stop,1);for(unsigned i=0;i<8;i++)assert(pthread_join(t[i],0)==0);
 unsigned h=atomic_load(&hits),r=atomic_load(&returns);assert(h&&h==r);
 assert(ih_detach(s)==0);assert(call(-7)==7);assert(ih_reclaim_quiescent(s)==0);
 assert(ih_reclaim_quiescent(stale)==-22 && *slot==original);
 o.entry=0;o.leave=0;o.replace=replace;assert(ih_got_attach(slot,&o,&s)==0);assert(call(-7)==123);
 assert(s!=stale && ih_detach(stale)==-22 && ih_reclaim_quiescent(stale)==-22);
 assert(call(-7)==123);
 assert(ih_detach(s)==0);assert(ih_reclaim_quiescent(s)==0);
 o.replace=0;o.entry=entry;assert(ih_got_attach(slot,&o,&s)==0);
 unsigned long long start=now();for(unsigned i=0;i<1000000;i++)assert(call(-7)==7);
 printf("GOT full RELRO PIE: 8 callers, 20000 cycles, entry=%u leave=%u; entry_ns=%.2f\n",h,r,(double)(now()-start)/1000000);
 assert(ih_detach(s)==0);assert(ih_reclaim_quiescent(s)==0);
 void *module=dlopen("./target/libgot_fixture.so",RTLD_NOW|RTLD_LOCAL);assert(module);
 int (*cross)(int)=dlsym(module,"fixture_call");assert(cross && cross(-7)==7);
 assert(ih_got_find("./target/libgot_fixture.so","abs",&slot)==0);
 o.entry=entry;o.leave=leave;assert(ih_got_attach(slot,&o,&s)==0);assert(cross(-7)==7);
 assert(ih_detach(s)==0);assert(ih_reclaim_quiescent(s)==0);assert(dlclose(module)==0);
 puts("GOT shared-library module filter: PASS");
}
int main(void) {
 exercise(0);
 exercise(IH_FAST_ABI);
 exercise(IH_INT_ONLY);
 return 0;
}
