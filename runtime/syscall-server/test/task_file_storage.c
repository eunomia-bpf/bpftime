/* SPDX-License-Identifier: MIT */
#define _GNU_SOURCE
#include <bpf/btf.h>
#include <bpf/libbpf.h>
#include <errno.h>
#include <dirent.h>
#include <stdlib.h>
#include <fcntl.h>
#include <linux/bpf.h>
#include <linux/btf.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <pthread.h>
#include <stdatomic.h>
#include <time.h>
#define CHECK(c) do { if (!(c)) { fprintf(stderr,"storage check failed line %d: %s (errno=%d)\n",__LINE__,#c,errno); return 3; } } while (0)
#define I(c,d,s,o,n) ((struct bpf_insn){.code=(c),.dst_reg=(d),.src_reg=(s),.off=(o),.imm=(n)})
static int bpf(int command,union bpf_attr *a){return syscall(SYS_bpf,command,a,sizeof(*a));}
static int member(const struct btf *btf,int id,const char *name,int depth){
 if(depth>16)return -1;
 id=btf__resolve_type(btf,id);
 const struct btf_type *type=btf__type_by_id(btf,id);
 if(!type||(!btf_is_struct(type)&&!btf_is_union(type)))return -1;
 const struct btf_member *members=btf_members(type);
 for(unsigned i=0;i<btf_vlen(type);++i){
  const char *field=btf__name_by_offset(btf,members[i].name_off);
  int offset=btf_member_bit_offset(type,i)/8;
  if(field&&strcmp(field,name)==0)return offset;
  if(field&&!*field){int nested=member(btf,members[i].type,name,depth+1);if(nested>=0)return offset+nested;}
 }
 return -1;
}
static int native_watch_count(void){
 DIR *directory=opendir("/proc/self/fd");if(!directory)return -1;
 int total=0;struct dirent *entry;
 while((entry=readdir(directory))){
  char *end;long number=strtol(entry->d_name,&end,10);
  if(!*entry->d_name||*end||number<0)continue;
  char path[80],target[128];snprintf(path,sizeof(path),"/proc/self/fd/%ld",number);
  ssize_t bytes=readlink(path,target,sizeof(target)-1);
  if(bytes>=0){target[bytes]=0;if(strcmp(target,"anon_inode:[eventpoll]")==0)++total;}
 }
 closedir(directory);return total;
}

struct active_state { uint32_t phase, release; uint64_t value; };
static atomic_int active_done;
static ssize_t active_result;
static int active_error;
static void *active_read(void *argument){
 char bytes[8];errno=0;
 active_result=read((int)(intptr_t)argument,bytes,sizeof(bytes));active_error=errno;
 atomic_store(&active_done,1);return NULL;
}
static uint64_t monotonic_ns(void){
 struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);
 return (uint64_t)t.tv_sec*1000000000+t.tv_nsec;
}
static int active_close(int iter,int link,int prog,int storage,int status_map,
                        int btf_fd,int socket_fd,int alias,int watches_before){
 int observer=syscall(SYS_fcntl,status_map,F_DUPFD_CLOEXEC,3);CHECK(observer>=0);
 pthread_t thread;atomic_store(&active_done,0);
 CHECK(pthread_create(&thread,NULL,active_read,(void *)(intptr_t)iter)==0);
 uint32_t key=0;struct active_state state={0};union bpf_attr a={0};
 a.map_fd=observer;a.key=(uintptr_t)&key;a.value=(uintptr_t)&state;
 uint64_t deadline=monotonic_ns()+5000000000ULL;
 do{
  CHECK(bpf(BPF_MAP_LOOKUP_ELEM,&a)==0);
  if(state.phase==1)break;
  CHECK(!atomic_load(&active_done)&&monotonic_ns()<deadline);
  struct timespec pause={.tv_nsec=1000000};nanosleep(&pause,NULL);
 }while(1);
 CHECK(!atomic_load(&active_done));
 CHECK(close(storage)==0&&close(status_map)==0&&close(prog)==0);
 CHECK(close(link)==0&&close(iter)==0&&close(socket_fd)==0&&close(alias)==0);
 CHECK(bpf(BPF_MAP_LOOKUP_ELEM,&a)==0&&state.phase==1);
 int active=native_watch_count();CHECK(active==watches_before+1);
 CHECK(!atomic_load(&active_done));
 printf("{\"phase\":\"active-close-retained\",\"watch_count\":%d,\"reader_active\":true,\"user_handles_closed\":true}\n",active);fflush(stdout);
 state.release=1;CHECK(bpf(BPF_MAP_UPDATE_ELEM,&a)==0);
 CHECK(pthread_join(thread,NULL)==0&&active_result==0);
 CHECK(bpf(BPF_MAP_LOOKUP_ELEM,&a)==0&&state.phase==3&&state.value==42);
 int remaining=native_watch_count();
 printf("{\"phase\":\"active-close-complete\",\"marker\":%u,\"value\":%llu,\"before\":%d,\"remaining\":%d,\"read_errno\":%d}\n",state.phase,(unsigned long long)state.value,watches_before,remaining,active_error);fflush(stdout);
 CHECK(remaining==watches_before);
 CHECK(close(observer)==0&&close(btf_fd)==0);
 return 0;
}

int main(int argc,char **argv){
 const char *mode=argc>1?argv[1]:"socket";
 int active=strcmp(mode,"active-close")==0;
 int watches_before=native_watch_count();CHECK(watches_before>=0);
 int use_helper=strcmp(mode,"socket")!=0;
 int absent=strcmp(mode,"create-zero")==0||strcmp(mode,"create-init")==0||strcmp(mode,"absent")==0||strcmp(mode,"fault")==0||strcmp(mode,"invalid-absent")==0;
 int initialize=strcmp(mode,"create-init")==0||strcmp(mode,"existing-init")==0;
 int fault=strcmp(mode,"fault")==0;
 int invalid=strncmp(mode,"invalid",7)==0;
 int flags=invalid?2:(initialize||fault||strcmp(mode,"create-zero")==0?1:0);
 int returns_value=use_helper&&!invalid&&(!absent||flags==1)&&!fault;
 uint64_t expected=absent?(initialize?78:1):(returns_value?42:41);
 int query_absent=absent&&!returns_value;
 struct btf *kernel=btf__parse_raw("/sys/kernel/btf/vmlinux");
 CHECK(kernel&&libbpf_get_error(kernel)==0);
 int target=btf__find_by_name_kind(kernel,"bpf_iter_task_file",BTF_KIND_FUNC);
 int context=btf__find_by_name_kind(kernel,"bpf_iter__task_file",BTF_KIND_STRUCT);
 int socket_type=btf__find_by_name_kind(kernel,"socket",BTF_KIND_STRUCT);
 CHECK(target>0&&context>0&&socket_type>0);
 int file=member(kernel,context,"file",0),fd=member(kernel,context,"fd",0),sk=member(kernel,socket_type,"sk",0);
 CHECK(file>=0&&file<32768&&fd>=0&&fd<32768&&sk>=0&&sk<32768);
 btf__free(kernel);
 struct btf *types=btf__new_empty();CHECK(types&&libbpf_get_error(types)==0);
 int key_type=btf__add_int(types,"int",4,BTF_INT_SIGNED),value_type=btf__add_int(types,"value",8,0);
 CHECK(key_type>0&&value_type>0);
 uint32_t bytes=0;const void *raw=btf__raw_data(types,&bytes);CHECK(raw&&bytes);
 union bpf_attr a={0};a.btf=(uintptr_t)raw;a.btf_size=bytes;
 int btf_fd=bpf(BPF_BTF_LOAD,&a);CHECK(btf_fd>=0);btf__free(types);
 a=(union bpf_attr){0};a.map_type=BPF_MAP_TYPE_SK_STORAGE;a.key_size=4;a.value_size=8;a.map_flags=BPF_F_NO_PREALLOC;
 a.btf_fd=btf_fd;a.btf_key_type_id=key_type;a.btf_value_type_id=value_type;
 int storage=bpf(BPF_MAP_CREATE,&a);CHECK(storage>=0);
 int socket_fd=socket(AF_INET,SOCK_DGRAM|SOCK_CLOEXEC,0);CHECK(socket_fd>=0);
 int alias=syscall(SYS_fcntl,socket_fd,F_DUPFD_CLOEXEC,3);CHECK(alias>=0);
 uint64_t input=41,output=0;
 a=(union bpf_attr){0};a.map_fd=storage;a.key=(uintptr_t)&socket_fd;a.value=(uintptr_t)&input;a.flags=BPF_NOEXIST;
 if(!absent)CHECK(bpf(BPF_MAP_UPDATE_ELEM,&a)==0);
 a.flags=0;a.key=(uintptr_t)&alias;a.value=(uintptr_t)&output;
 int before=bpf(BPF_MAP_LOOKUP_ELEM,&a);
 CHECK(absent?(before==-1&&errno==ENOENT):(before==0&&output==41));
 a=(union bpf_attr){0};a.map_type=BPF_MAP_TYPE_ARRAY;a.key_size=4;a.value_size=active?sizeof(struct active_state):4;a.max_entries=1;
 int status_map=bpf(BPF_MAP_CREATE,&a);CHECK(status_map>=0);
 printf("{\"phase\":\"storage-ready\",\"uid\":%u,\"socket\":%d,\"alias\":%d,\"value\":%llu,\"helper\":%s}\n",getuid(),socket_fd,alias,(unsigned long long)output,use_helper?"true":"false");fflush(stdout);
 struct bpf_insn program[96];unsigned n=0,exits[8],exit_count=0;
#define ADD(c,d,s,o,v) (program[n++]=I(c,d,s,o,v))
#define EXIT_IF(c,r,v) do {exits[exit_count++]=n;ADD(BPF_JMP|(c)|BPF_K,r,0,0,v);} while (0)
#define MAP(r,m) do {ADD(BPF_LD|BPF_DW|BPF_IMM,r,BPF_PSEUDO_MAP_FD,0,m);ADD(0,0,0,0,0);} while (0)
 ADD(BPF_ALU64|BPF_MOV|BPF_X,6,1,0,0);
 ADD(BPF_LDX|BPF_DW|BPF_MEM,1,6,file,0);EXIT_IF(BPF_JEQ,1,0);
 ADD(BPF_LDX|BPF_W|BPF_MEM,1,6,fd,0);EXIT_IF(BPF_JNE,1,strcmp(mode,"alias")==0?alias:socket_fd);
 ADD(BPF_LDX|BPF_DW|BPF_MEM,1,6,file,0);ADD(BPF_JMP|BPF_CALL,0,0,0,BPF_FUNC_sock_from_file);EXIT_IF(BPF_JEQ,0,0);
 ADD(BPF_LDX|BPF_DW|BPF_MEM,9,0,sk,0);EXIT_IF(BPF_JEQ,9,0);
 ADD(BPF_ST|BPF_W|BPF_MEM,10,0,-4,0);MAP(1,status_map);
 ADD(BPF_ALU64|BPF_MOV|BPF_X,2,10,0,0);ADD(BPF_ALU64|BPF_ADD|BPF_K,2,0,0,-4);
 ADD(BPF_JMP|BPF_CALL,0,0,0,BPF_FUNC_map_lookup_elem);EXIT_IF(BPF_JEQ,0,0);
 ADD(BPF_ST|BPF_W|BPF_MEM,0,0,0,1);
 if(active){
  ADD(BPF_ALU64|BPF_MOV|BPF_K,7,0,0,10000000);
  unsigned again=n;
  MAP(1,status_map);ADD(BPF_ALU64|BPF_MOV|BPF_X,2,10,0,0);ADD(BPF_ALU64|BPF_ADD|BPF_K,2,0,0,-4);
  ADD(BPF_JMP|BPF_CALL,0,0,0,BPF_FUNC_map_lookup_elem);EXIT_IF(BPF_JEQ,0,0);
  ADD(BPF_ALU64|BPF_MOV|BPF_X,8,0,0,0);ADD(BPF_LDX|BPF_W|BPF_MEM,1,8,4,0);
  unsigned released=n;ADD(BPF_JMP|BPF_JNE|BPF_K,1,0,0,0);
  ADD(BPF_ALU64|BPF_SUB|BPF_K,7,0,0,1);
  int back=(int)again-(int)n-1;ADD(BPF_JMP|BPF_JNE|BPF_K,7,0,back,0);
  ADD(BPF_ST|BPF_W|BPF_MEM,8,0,0,4);EXIT_IF(BPF_JA,0,0);
  program[released].off=n-released-1;
 }
 if(use_helper){
  MAP(1,storage);ADD(BPF_ALU64|BPF_MOV|BPF_X,2,9,0,0);
  if(initialize){
   ADD(BPF_ST|BPF_DW|BPF_MEM,10,0,-16,77);
   ADD(BPF_ALU64|BPF_MOV|BPF_X,3,10,0,0);ADD(BPF_ALU64|BPF_ADD|BPF_K,3,0,0,-16);
  }else ADD(BPF_ALU64|BPF_MOV|BPF_K,3,0,0,fault?1:0);
  ADD(BPF_ALU64|BPF_MOV|BPF_K,4,0,0,flags);
  ADD(BPF_JMP|BPF_CALL,0,0,0,BPF_FUNC_sk_storage_get);EXIT_IF(BPF_JEQ,0,0);
  ADD(BPF_LDX|BPF_DW|BPF_MEM,1,0,0,0);ADD(BPF_ALU64|BPF_ADD|BPF_K,1,0,0,1);ADD(BPF_STX|BPF_DW|BPF_MEM,0,1,0,0);
  if(active){ADD(BPF_STX|BPF_DW|BPF_MEM,8,1,8,0);ADD(BPF_ST|BPF_W|BPF_MEM,8,0,0,3);}
 }
 for(unsigned i=0;i<exit_count;++i)program[exits[i]].off=n-exits[i]-1;
 ADD(BPF_ALU64|BPF_MOV|BPF_K,0,0,0,0);ADD(BPF_JMP|BPF_EXIT,0,0,0,0);
 a=(union bpf_attr){0};a.prog_type=BPF_PROG_TYPE_TRACING;a.expected_attach_type=BPF_TRACE_ITER;a.attach_btf_id=target;a.insns=(uintptr_t)program;a.insn_cnt=n;a.license=(uintptr_t)"GPL";
 int prog=bpf(BPF_PROG_LOAD,&a);CHECK(prog>=0);
 union bpf_iter_link_info filter={0};filter.task.tid=syscall(SYS_gettid);
 a=(union bpf_attr){0};a.link_create.prog_fd=prog;a.link_create.attach_type=BPF_TRACE_ITER;a.link_create.iter_info=(uintptr_t)&filter;a.link_create.iter_info_len=sizeof(filter);
 int link=bpf(BPF_LINK_CREATE,&a);CHECK(link>=0);
 a=(union bpf_attr){0};a.iter_create.link_fd=link;int iter=bpf(BPF_ITER_CREATE,&a);CHECK(iter>=0);
 if(active)return active_close(iter,link,prog,storage,status_map,btf_fd,socket_fd,alias,watches_before);
 char buffer[8];errno=0;int read_result=read(iter,buffer,sizeof(buffer)),read_error=errno;
 printf("{\"phase\":\"iterator-read\",\"result\":%d,\"errno\":%d,\"helper\":%s}\n",read_result,read_error,use_helper?"true":"false");fflush(stdout);
 CHECK(read_result==0);
 uint32_t key=0,status=0;a=(union bpf_attr){0};a.map_fd=status_map;a.key=(uintptr_t)&key;a.value=(uintptr_t)&status;CHECK(bpf(BPF_MAP_LOOKUP_ELEM,&a)==0&&status==1);
 a=(union bpf_attr){0};a.map_fd=storage;a.key=(uintptr_t)&alias;a.value=(uintptr_t)&output;
 int lookup=bpf(BPF_MAP_LOOKUP_ELEM,&a);
 CHECK(query_absent?(lookup==-1&&errno==ENOENT):(lookup==0&&output==expected));
 if(strcmp(mode,"lifetime")==0){
  int active=native_watch_count();CHECK(active==watches_before+1);
  CHECK(close(storage)==0&&close(status_map)==0&&close(prog)==0);
  CHECK(close(link)==0&&close(iter)==0);
  int remaining=native_watch_count();
  printf("{\"phase\":\"deferred-watch-close\",\"before\":%d,\"active\":%d,\"remaining\":%d}\n",watches_before,active,remaining);fflush(stdout);
  CHECK(remaining==watches_before);
  CHECK(close(btf_fd)==0&&close(alias)==0&&close(socket_fd)==0);
 }else{
 CHECK(close(iter)==0&&close(link)==0&&close(prog)==0&&close(storage)==0&&close(status_map)==0&&close(btf_fd)==0&&close(alias)==0&&close(socket_fd)==0);
  CHECK(native_watch_count()==watches_before);
 }

 printf("{\"phase\":\"completed\",\"mode\":\"%s\",\"status\":%u,\"present\":%s,\"value\":%llu}\n",mode,status,query_absent?"false":"true",(unsigned long long)output);
 return 0;
}
