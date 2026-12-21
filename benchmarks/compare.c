#define _GNU_SOURCE
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/mman.h>
#include <unistd.h>
#ifdef USE_GUM
#include "frida-gum.h"
#else
#include "inline_hook.h"
#endif
#define N 64
#define ITER 1000000
static volatile uint64_t observations;
static uint64_t now(void){struct timespec t;assert(clock_gettime(CLOCK_MONOTONIC,&t)==0);return (uint64_t)t.tv_sec*1000000000+t.tv_nsec;}
static long rss(void){FILE*f=fopen("/proc/self/statm","r");long a,b;assert(f&&fscanf(f,"%ld %ld",&a,&b)==2);fclose(f);return b*sysconf(_SC_PAGESIZE);}
#ifdef USE_GUM
static void enter(GumInvocationContext*c,void*u){(void)u;observations+=(uintptr_t)gum_invocation_context_get_nth_argument(c,0);}
static void leave(GumInvocationContext*c,void*u){(void)u;observations+=(uintptr_t)gum_invocation_context_get_return_value(c);}
static uint64_t replacement(uint64_t x){return x+42;}
#else
static uint64_t direct_override(uint64_t x){return x+42;}
static void enter(ih_context*c,void*u){(void)u;observations+=c->args[0];}
static void leave(ih_context*c,void*u){(void)u;observations+=c->retval;}
static void replacement(ih_context*c,void*u){(void)u;c->overridden=1;c->override_value=c->args[0]+42;}
#endif
static double latency(uint64_t(*f)(uint64_t),int override){
    for(unsigned i=0;i<10000;i++)assert(f(i)==i+(override?42:1));
    uint64_t times[5];volatile uint64_t sum=0;
    for(unsigned k=0;k<5;k++){uint64_t t=now();for(unsigned i=0;i<ITER;i++)sum+=f(i);times[k]=now()-t;}
    for(unsigned i=0;i<5;i++)for(unsigned j=i+1;j<5;j++)if(times[j]<times[i]){uint64_t t=times[j];times[j]=times[i];times[i]=t;}
    return (double)times[2]/ITER;
}
int main(int argc,char**argv){
    assert(argc==2 || argc==3);
#ifndef USE_GUM
    int direct = argc==3 && strcmp(argv[2],"direct")==0;
    int got = argc==3 && !direct;
#endif
    int mode=atoi(argv[1]);assert(mode>=0&&mode<=2);
    size_t page=sysconf(_SC_PAGESIZE);unsigned char*code=mmap(0,page,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);assert(code!=MAP_FAILED);
#ifdef __aarch64__
    // nop; add x0, x0, #1; ret
    const uint32_t body[]={0xd503201f,0x91000400,0xd65f03c0};
#elif defined(__x86_64__)
    const unsigned char body[]={0x0f,0x1f,0x84,0,0,0,0,0,0x48,0x8d,0x47,1,0xc3};
#else
#error Unsupported architecture
#endif
    for(unsigned i=0;i<N;i++){memcpy(code+64*i,body,sizeof(body));}
#ifdef __aarch64__
    __builtin___clear_cache((char *)code,(char *)code+64*N);
#endif
    assert(mprotect(code,page,PROT_READ|PROT_EXEC)==0);
    uint64_t(*f)(uint64_t)=(void*)code;
#ifndef USE_GUM
    void *slots[N];for(unsigned i=0;i<N;i++)slots[i]=code+64*i;
#endif
    double baseline=latency(f,0);long before_init=rss();
#ifdef USE_GUM
    gum_init_embedded();GumInterceptor*g=gum_interceptor_obtain();GumInvocationListener*l[N]={0};
    for(unsigned i=0;i<N&&mode!=2;i++)l[i]=mode==0?gum_make_probe_listener(enter,0,0):gum_make_call_listener(0,leave,0,0);
#else
    ih_site*s[N]={0};ih_options o={mode==0?enter:0,mode==1?leave:0,mode==2?replacement:0,0,IH_LIVE};
    if(getenv("IH_MODE"))o.flags |= strtoul(getenv("IH_MODE"),0,10);
    printf("flags=%lu ",(unsigned long)o.flags);
#endif
    long base=rss();uint64_t t=now();
    for(unsigned i=0;i<N;i++){
#ifdef USE_GUM
        if(mode==2)assert(gum_interceptor_replace(g,code+64*i,(void*)replacement,0,0)==GUM_REPLACE_OK);
        else assert(gum_interceptor_attach(g,code+64*i,l[i],0)==GUM_ATTACH_OK);
#else
        if (direct) {
            assert(ih_pointer_replace(slots+i,code+64*i,(void*)direct_override)==0);
            continue;
        }
        assert((got?ih_got_attach(slots+i,&o,s+i):ih_attach(code+64*i,&o,s+i))==0);
#endif
    }
    uint64_t attach=now()-t;long attached=rss();double hit=latency(
#ifndef USE_GUM
        (got||direct)?(void*)slots[0]:f,
#else
        f,
#endif
        mode==2);long warm=rss();t=now();
    for(unsigned i=0;i<N;i++){
#ifdef USE_GUM
        if(mode==2)gum_interceptor_revert(g,code+64*i);else gum_interceptor_detach(g,l[i]);
#else
        if (direct) {
            assert(ih_pointer_replace(slots+i,(void*)direct_override,code+64*i)==0);
            assert(slots[i]==code+64*i);
        } else assert(ih_detach(s[i])==0);
#endif
    }
    uint64_t detach=now()-t;t=now();
#ifdef USE_GUM
    assert(gum_interceptor_flush(g));
#else
    if (!direct) for(unsigned i=0;i<N;i++)assert(ih_reclaim_quiescent(s[i])==0);
#endif
    uint64_t reclaim=now()-t;assert(f(7)==8);
    printf("path=%s mode=%s N=%d iterations=%d median_of=5 baseline_ns=%.2f hit_ns=%.2f attach_ns=%.2f detach_ns=%.2f reclaim_or_flush_ns=%.2f rss_before_init=%ld rss_base=%ld rss_attached=%ld rss_warm=%ld rss_delta=%ld observations=%llu\n",
#ifdef USE_GUM
    "gum",
#else
    direct?"direct":got?"got":"inline",
#endif
    mode==0?"entry":mode==1?"return":"override",N,ITER,baseline,hit,(double)attach/N,(double)detach/N,(double)reclaim/N,before_init,base,attached,warm,attached-base,(unsigned long long)observations);
    return 0;
}
