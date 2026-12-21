#include "inline_hook.h"
#include <assert.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
extern int hot(int);
static _Atomic unsigned stop,hits;
static void enter(ih_context*c,void*u){(void)u;assert(c->args[0]==7);atomic_fetch_add(&hits,1);}
static void *worker(void*p){(void)p;while(!atomic_load(&stop))assert(hot(7)==8);return 0;}
static void exercise(uint64_t mode){
 atomic_store(&stop,0);atomic_store(&hits,0);
 ih_site*s=0;ih_options o={enter,0,0,0,IH_LIVE|mode};assert(ih_attach((void*)hot,&o,&s)==-95);
 pthread_t t[8];for(unsigned i=0;i<8;i++)assert(!pthread_create(t+i,0,worker,0));
 o.flags|=IH_HOTPATCH;assert(!ih_attach((void*)hot,&o,&s));
 while(!atomic_load(&hits))sched_yield();
 for(unsigned i=0;i<20000;i++){assert(!ih_detach(s));assert(!ih_enable(s));}
 atomic_store(&stop,1);for(unsigned i=0;i<8;i++)assert(!pthread_join(t[i],0));
 assert(hits);assert(!ih_detach(s));assert(!ih_reclaim_quiescent(s));assert(hot(7)==8);
 printf("hotpatch: 8 callers, 20000 cycles, hits=%u; live coverage 0/1 -> 1/1\n",hits);
}
int main(void){
 exercise(0);
 exercise(IH_FAST_ABI);
 exercise(IH_INT_ONLY);
}
