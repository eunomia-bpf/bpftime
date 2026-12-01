#define _GNU_SOURCE
#include <errno.h>
#include <dirent.h>
#include <pthread.h>
#include <sys/socket.h>
#include <string.h>
#include <fcntl.h>
#include <linux/bpf.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/syscall.h>
#include <unistd.h>
static int bpf(int cmd, union bpf_attr *a){return syscall(SYS_bpf,cmd,a,sizeof(*a));}
#define I(c,d,s,o,n) ((struct bpf_insn){.code=(c),.dst_reg=(d),.src_reg=(s),.off=(o),.imm=(n)})
#define CHECK(condition) do { if (!(condition)) { \
 fprintf(stderr,"alias check failed at line %d: %s (errno=%d)\n",__LINE__,#condition,errno); return 3; \
} } while (0)
static int aliases(int iter,int link,int prog,int map){
 int plain=syscall(SYS_fcntl,iter,F_DUPFD,3),cloexec=syscall(SYS_fcntl,iter,F_DUPFD_CLOEXEC,3);
 CHECK(plain>=0&&cloexec>=0);
 CHECK((syscall(SYS_fcntl,plain,F_GETFD)&FD_CLOEXEC)==0);
 CHECK((syscall(SYS_fcntl,cloexec,F_GETFD)&FD_CLOEXEC)==FD_CLOEXEC);
 CHECK((syscall(SYS_fcntl,iter,F_GETFD)&FD_CLOEXEC)==FD_CLOEXEC);
 int map_alias=syscall(SYS_fcntl,map,F_DUPFD_CLOEXEC,3);
 CHECK(map_alias>=0);
 errno=0;CHECK(syscall(SYS_dup3,-1,plain,O_CLOEXEC)==-1&&errno==EBADF);
 errno=0;CHECK(syscall(SYS_dup3,plain,plain,O_CLOEXEC)==-1&&errno==EINVAL);
 CHECK(close(iter)==0&&close(link)==0&&close(prog)==0&&close(map)==0);
 char output[8];
 CHECK(read(plain,output,sizeof(output))==0);
 CHECK(read(cloexec,output,sizeof(output))==0);
 uint32_t key=0;uint64_t value[2]={0};union bpf_attr a={0};
 a.map_fd=map_alias;a.key=(uintptr_t)&key;a.value=(uintptr_t)value;
 CHECK(bpf(BPF_MAP_LOOKUP_ELEM,&a)==0&&value[0]>0&&value[1]==1);
 CHECK(read(cloexec,output,sizeof(output))==0);
 int native=open("/dev/zero",O_RDONLY|O_CLOEXEC);CHECK(native>=0);
 CHECK(syscall(SYS_dup3,native,plain,O_CLOEXEC)==plain);
 CHECK((syscall(SYS_fcntl,plain,F_GETFD)&FD_CLOEXEC)==FD_CLOEXEC);
 CHECK(read(plain,output,sizeof(output))==sizeof(output));
 CHECK(output[0]==0&&output[7]==0);
 CHECK(syscall(SYS_dup3,cloexec,plain,0)==plain);
 CHECK((syscall(SYS_fcntl,plain,F_GETFD)&FD_CLOEXEC)==0);
 CHECK(read(plain,output,sizeof(output))==0);
 CHECK(close(cloexec)==0&&read(plain,output,sizeof(output))==0);
 CHECK(close(plain)==0&&close(native)==0);
 CHECK(bpf(BPF_MAP_LOOKUP_ELEM,&a)==0&&value[1]==1);
 CHECK(close(map_alias)==0);
 puts("{\"phase\":\"aliases\",\"status\":\"passed\"}");
 return 0;
}
static int descriptor_snapshot(unsigned char present[1024]){
 DIR *directory=opendir("/proc/self/fd");CHECK(directory);
 memset(present,0,1024);
 for(;;){
  errno=0;struct dirent *entry=readdir(directory);
  if(!entry){CHECK(errno==0);break;}
  char *end;long fd=strtol(entry->d_name,&end,10);
  if(end==entry->d_name||*end||fd==dirfd(directory))continue;
  CHECK(fd>=0&&fd<1024);present[fd]=1;
 }
 CHECK(closedir(directory)==0);return 0;
}
static int parity_case(int iter,int link,int prog,int map,const char *selection){
 unsigned char expected[1024],after[1024];
 CHECK(descriptor_snapshot(expected)==0);
 char output[8];CHECK(read(iter,output,sizeof(output))==0);
 CHECK(read(iter,output,sizeof(output))==0);
 CHECK(descriptor_snapshot(after)==0&&memcmp(expected,after,sizeof(expected))==0);
 uint32_t key=0;uint64_t totals[2]={0},value[2];union bpf_attr attr={0};
 attr.map_fd=map;attr.key=(uintptr_t)&key;attr.value=(uintptr_t)totals;
 CHECK(bpf(BPF_MAP_LOOKUP_ELEM,&attr)==0);
 unsigned count=0;
 for(unsigned fd=0;fd<1024;++fd){
  key=fd+1;attr.value=(uintptr_t)value;
  CHECK(bpf(BPF_MAP_LOOKUP_ELEM,&attr)==0);count+=expected[fd];
  if(value[0]!=expected[fd]||value[1]){
   fprintf(stderr,"parity mismatch fd=%u expected=%u observed=%lu final=%lu\n",fd,expected[fd],value[0],value[1]);return 3;
  }
 }
 CHECK(totals[0]==count&&totals[1]==1);
 printf("{\"phase\":\"parity\",\"selection\":\"%s\",\"uid\":%u,\"expected\":%u,\"callbacks\":%lu,\"final_callbacks\":%lu,\"match\":true}\n",selection,getuid(),count,totals[0],totals[1]);
 CHECK(close(iter)==0&&close(link)==0&&close(prog)==0&&close(map)==0);return 0;
}
static void *shared_files_worker(void *argument){
 int fd=*(int *)argument;char token='r';
 if(write(fd,&token,1)!=1||read(fd,&token,1)!=1)return (void *)(uintptr_t)1;
 return NULL;
}
int main(int argc,char **argv){
 if(argc!=2&&argc!=3)return 2;int target=atoi(argv[1]);const char *selection=argc==3?argv[2]:"basic";
 int group=strcmp(selection,"parity-pid")==0||strcmp(selection,"parity-pidfd")==0;
 int parity=group||strcmp(selection,"parity")==0;
 int channel[2]={-1,-1};pthread_t worker;
 if(group){
  CHECK(socketpair(AF_UNIX,SOCK_STREAM|SOCK_CLOEXEC,0,channel)==0);
  CHECK(pthread_create(&worker,NULL,shared_files_worker,&channel[1])==0);
  char token;CHECK(read(channel[0],&token,1)==1&&token=='r');
 }
 union bpf_attr a={0};a.map_type=BPF_MAP_TYPE_ARRAY;a.key_size=4;a.value_size=16;a.max_entries=parity?1025:1;
 int map=bpf(BPF_MAP_CREATE,&a);if(map<0){perror("map");return 2;}
 struct bpf_insn p[32]={
  I(BPF_ALU64|BPF_MOV|BPF_X,6,1,0,0),
  I(BPF_ST|BPF_W|BPF_MEM,10,0,-4,0),
  I(BPF_ALU64|BPF_MOV|BPF_X,2,10,0,0),
  I(BPF_ALU64|BPF_ADD|BPF_K,2,0,0,-4),
  I(BPF_LD|BPF_DW|BPF_IMM,1,BPF_PSEUDO_MAP_FD,0,map),I(0,0,0,0,0),
  I(BPF_JMP|BPF_CALL,0,0,0,BPF_FUNC_map_lookup_elem),
  I(BPF_JMP|BPF_JEQ|BPF_K,0,0,6,0),
  I(BPF_LDX|BPF_DW|BPF_MEM,1,6,24,0),
  I(BPF_JMP|BPF_JNE|BPF_K,1,0,1,0),
  I(BPF_ALU64|BPF_ADD|BPF_K,0,0,0,8),
  I(BPF_ALU64|BPF_MOV|BPF_K,1,0,0,1),
  I(BPF_STX|BPF_DW|BPF_ATOMIC,0,1,0,BPF_ADD),
  I(BPF_ALU64|BPF_MOV|BPF_K,0,0,0,0),
  I(BPF_JMP|BPF_EXIT,0,0,0,0)
 };
 unsigned instruction_count=15;
 if(parity){
  instruction_count=13;
#define P(instruction) (p[instruction_count++]=(instruction))
  P(I(BPF_LDX|BPF_DW|BPF_MEM,1,6,24,0));
  unsigned null_file=instruction_count;P(I(BPF_JMP|BPF_JEQ|BPF_K,1,0,0,0));
  P(I(BPF_LDX|BPF_W|BPF_MEM,1,6,16,0));P(I(BPF_ALU64|BPF_ADD|BPF_K,1,0,0,1));
  P(I(BPF_STX|BPF_W|BPF_MEM,10,1,-4,0));
  P(I(BPF_LD|BPF_DW|BPF_IMM,1,BPF_PSEUDO_MAP_FD,0,map));P(I(0,0,0,0,0));
  P(I(BPF_ALU64|BPF_MOV|BPF_X,2,10,0,0));P(I(BPF_ALU64|BPF_ADD|BPF_K,2,0,0,-4));
  P(I(BPF_JMP|BPF_CALL,0,0,0,BPF_FUNC_map_lookup_elem));
  unsigned null_value=instruction_count;P(I(BPF_JMP|BPF_JEQ|BPF_K,0,0,0,0));
  P(I(BPF_ALU64|BPF_MOV|BPF_K,1,0,0,1));P(I(BPF_STX|BPF_DW|BPF_ATOMIC,0,1,0,BPF_ADD));
  unsigned done=instruction_count;P(I(BPF_ALU64|BPF_MOV|BPF_K,0,0,0,0));P(I(BPF_JMP|BPF_EXIT,0,0,0,0));
  p[7].off=done-8;p[null_file].off=done-null_file-1;p[null_value].off=done-null_value-1;
#undef P
 }
 a=(union bpf_attr){0};a.prog_type=BPF_PROG_TYPE_TRACING;a.expected_attach_type=BPF_TRACE_ITER;a.attach_btf_id=target;a.insns=(uintptr_t)p;a.insn_cnt=instruction_count;a.license=(uintptr_t)"GPL";
 int prog=bpf(BPF_PROG_LOAD,&a);if(prog<0){perror("program");close(map);return 2;}
 struct bpf_prog_info info={0};a=(union bpf_attr){0};a.info.bpf_fd=prog;a.info.info=(uintptr_t)&info;a.info.info_len=sizeof(info);int query=bpf(BPF_OBJ_GET_INFO_BY_FD,&a);
 union bpf_iter_link_info filter={0};int pidfd=-1;
 if(strcmp(selection,"parity-pidfd")==0){pidfd=syscall(SYS_pidfd_open,getpid(),0);CHECK(pidfd>=0);filter.task.pid_fd=pidfd;}
 else if(group)filter.task.pid=getpid();
 else filter.task.tid=syscall(SYS_gettid);
 a=(union bpf_attr){0};a.link_create.prog_fd=prog;a.link_create.attach_type=BPF_TRACE_ITER;a.link_create.iter_info=(uintptr_t)&filter;a.link_create.iter_info_len=sizeof(filter);
 int link=bpf(BPF_LINK_CREATE,&a);if(link<0){perror("link");close(prog);close(map);return 2;}
 if(pidfd>=0)CHECK(close(pidfd)==0);
 uint32_t key=0;uint64_t value[2]={0};a=(union bpf_attr){0};a.map_fd=map;a.key=(uintptr_t)&key;a.value=(uintptr_t)value;int lookup=bpf(BPF_MAP_LOOKUP_ELEM,&a);
 printf("{\"phase\":\"linked\",\"uid\":%u,\"pid\":%d,\"map\":%d,\"program\":%d,\"link\":%d,\"query_rc\":%d,\"stored_target\":%u,\"requested_target\":%d,\"lookup_rc\":%d,\"callbacks\":%lu,\"final_callbacks\":%lu}\n",getuid(),getpid(),map,prog,link,query,info.attach_btf_id,target,lookup,value[0],value[1]);fflush(stdout);
 a=(union bpf_attr){0};a.iter_create.link_fd=link;errno=0;int iter=bpf(BPF_ITER_CREATE,&a);int saved=errno;
 printf("{\"phase\":\"create\",\"fd\":%d,\"errno\":%d}\n",iter,saved);fflush(stdout);
 if(argc==3&&iter>=0){
  int result=parity?parity_case(iter,link,prog,map,selection):aliases(iter,link,prog,map);
  if(group){
   char token='d';void *status;CHECK(write(channel[0],&token,1)==1);
   CHECK(pthread_join(worker,&status)==0&&status==NULL);
   CHECK(close(channel[0])==0&&close(channel[1])==0);
  }
  return result;
 }
 int result=77;
 if(iter>=0){char output[4096];ssize_t n=read(iter,output,sizeof(output));int e=errno;a=(union bpf_attr){0};a.map_fd=map;a.key=(uintptr_t)&key;a.value=(uintptr_t)value;lookup=bpf(BPF_MAP_LOOKUP_ELEM,&a);printf("{\"phase\":\"read\",\"returned\":%ld,\"errno\":%d,\"lookup_rc\":%d,\"callbacks\":%lu,\"final_callbacks\":%lu}\n",n,e,lookup,value[0],value[1]);fflush(stdout);result=n==0&&lookup==0&&value[0]>0&&value[1]==1?0:3;close(iter);}
 close(link);close(prog);close(map);return result;
}
