#define _GNU_SOURCE
#include <arpa/inet.h>
#include <bpf/btf.h>
#include <bpf/libbpf.h>
#include <errno.h>
#include <fcntl.h>
#include <linux/bpf.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <unistd.h>
#define CHECK(condition) do { if (!(condition)) { \
 fprintf(stderr,"socket check failed at line %d: %s (errno=%d)\n",__LINE__,#condition,errno); return 3; \
} } while (0)
static int bpf(int command,union bpf_attr *attr){return syscall(SYS_bpf,command,attr,sizeof(*attr));}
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
struct result {uint32_t seen,present,type,family;unsigned char address[16];};
#define I(c,d,s,o,n) ((struct bpf_insn){.code=(c),.dst_reg=(d),.src_reg=(s),.off=(o),.imm=(n)})
int main(void){
 struct btf *btf=btf__parse_raw("/sys/kernel/btf/vmlinux");
 CHECK(btf&&libbpf_get_error(btf)==0);
 int target=btf__find_by_name_kind(btf,"bpf_iter_task_file",BTF_KIND_FUNC);
 int context=btf__find_by_name_kind(btf,"bpf_iter__task_file",BTF_KIND_STRUCT);
 int socket_type=btf__find_by_name_kind(btf,"socket",BTF_KIND_STRUCT);
 int sock_type=btf__find_by_name_kind(btf,"sock",BTF_KIND_STRUCT);
 int common_type=btf__find_by_name_kind(btf,"sock_common",BTF_KIND_STRUCT);
 CHECK(target>0&&context>0&&socket_type>0&&sock_type>0&&common_type>0);
 int file=member(btf,context,"file",0),fd=member(btf,context,"fd",0);
 int type=member(btf,socket_type,"type",0),sk=member(btf,socket_type,"sk",0);
 int common=member(btf,sock_type,"__sk_common",0);
 int family=member(btf,common_type,"skc_family",0);
 int addr4=member(btf,common_type,"skc_daddr",0),addr6=member(btf,common_type,"skc_v6_daddr",0);
 CHECK(file>=0&&fd>=0&&type>=0&&sk>=0&&common>=0&&family>=0&&addr4>=0&&addr6>=0);
 CHECK(file<32768&&fd<32768&&type<32768&&sk<32768&&common+family<32768&&common+addr4<32768&&common+addr6+12<32768);
 btf__free(btf);
 int descriptors[3]={open("/dev/null",O_RDONLY|O_CLOEXEC),socket(AF_INET,SOCK_DGRAM|SOCK_CLOEXEC,0),socket(AF_INET6,SOCK_DGRAM|SOCK_CLOEXEC,0)};
 CHECK(descriptors[0]>=0&&descriptors[1]>=0&&descriptors[2]>=0);
 struct sockaddr_in peer4={.sin_family=AF_INET,.sin_port=htons(45678)};
 struct sockaddr_in6 peer6={.sin6_family=AF_INET6,.sin6_port=htons(45679),.sin6_addr=IN6ADDR_LOOPBACK_INIT};
 CHECK(inet_pton(AF_INET,"127.0.0.2",&peer4.sin_addr)==1);
 CHECK(connect(descriptors[1],(struct sockaddr *)&peer4,sizeof(peer4))==0);
 CHECK(connect(descriptors[2],(struct sockaddr *)&peer6,sizeof(peer6))==0);
 int maxfd=descriptors[0];for(int i=1;i<3;++i)if(descriptors[i]>maxfd)maxfd=descriptors[i];
 union bpf_attr attr={0};attr.map_type=BPF_MAP_TYPE_ARRAY;attr.key_size=4;attr.value_size=sizeof(struct result);attr.max_entries=maxfd+1;
 int map=bpf(BPF_MAP_CREATE,&attr);CHECK(map>=0);
 struct bpf_insn program[64];unsigned n=0,exits[4],exit_count=0;
#define ADD(c,d,s,o,v) (program[n++]=I(c,d,s,o,v))
#define IF_NULL(r) do {exits[exit_count++]=n;ADD(BPF_JMP|BPF_JEQ|BPF_K,r,0,0,0);} while (0)
 ADD(BPF_ALU64|BPF_MOV|BPF_X,6,1,0,0);
 ADD(BPF_LDX|BPF_DW|BPF_MEM,1,6,file,0);IF_NULL(1);
 ADD(BPF_LDX|BPF_W|BPF_MEM,1,6,fd,0);
 ADD(BPF_STX|BPF_W|BPF_MEM,10,1,-4,0);
 ADD(BPF_LD|BPF_DW|BPF_IMM,1,BPF_PSEUDO_MAP_FD,0,map);ADD(0,0,0,0,0);
 ADD(BPF_ALU64|BPF_MOV|BPF_X,2,10,0,0);ADD(BPF_ALU64|BPF_ADD|BPF_K,2,0,0,-4);
 ADD(BPF_JMP|BPF_CALL,0,0,0,BPF_FUNC_map_lookup_elem);IF_NULL(0);
 ADD(BPF_ALU64|BPF_MOV|BPF_X,8,0,0,0);ADD(BPF_ST|BPF_W|BPF_MEM,8,0,0,1);
 ADD(BPF_LDX|BPF_DW|BPF_MEM,1,6,file,0);ADD(BPF_JMP|BPF_CALL,0,0,0,BPF_FUNC_sock_from_file);IF_NULL(0);
 ADD(BPF_ST|BPF_W|BPF_MEM,8,0,4,1);
 ADD(BPF_LDX|BPF_H|BPF_MEM,1,0,type,0);ADD(BPF_STX|BPF_W|BPF_MEM,8,1,8,0);
 ADD(BPF_LDX|BPF_DW|BPF_MEM,9,0,sk,0);IF_NULL(9);
 ADD(BPF_LDX|BPF_H|BPF_MEM,1,9,common+family,0);ADD(BPF_STX|BPF_W|BPF_MEM,8,1,12,0);
 unsigned ipv6_jump=n;ADD(BPF_JMP|BPF_JNE|BPF_K,1,0,0,AF_INET);
 ADD(BPF_LDX|BPF_W|BPF_MEM,1,9,common+addr4,0);ADD(BPF_STX|BPF_W|BPF_MEM,8,1,16,0);
 unsigned done_jump=n;ADD(BPF_JMP|BPF_JA,0,0,0,0);
 program[ipv6_jump].off=n-ipv6_jump-1;
 for(int i=0;i<4;++i){ADD(BPF_LDX|BPF_W|BPF_MEM,1,9,common+addr6+i*4,0);ADD(BPF_STX|BPF_W|BPF_MEM,8,1,16+i*4,0);}
 program[done_jump].off=n-done_jump-1;
 for(unsigned i=0;i<exit_count;++i)program[exits[i]].off=n-exits[i]-1;
 ADD(BPF_ALU64|BPF_MOV|BPF_K,0,0,0,0);ADD(BPF_JMP|BPF_EXIT,0,0,0,0);
 attr=(union bpf_attr){0};attr.prog_type=BPF_PROG_TYPE_TRACING;attr.expected_attach_type=BPF_TRACE_ITER;attr.attach_btf_id=target;attr.insns=(uintptr_t)program;attr.insn_cnt=n;attr.license=(uintptr_t)"GPL";
 int prog=bpf(BPF_PROG_LOAD,&attr);CHECK(prog>=0);
 union bpf_iter_link_info filter={0};filter.task.tid=syscall(SYS_gettid);
 attr=(union bpf_attr){0};attr.link_create.prog_fd=prog;attr.link_create.attach_type=BPF_TRACE_ITER;attr.link_create.iter_info=(uintptr_t)&filter;attr.link_create.iter_info_len=sizeof(filter);
 int link=bpf(BPF_LINK_CREATE,&attr);CHECK(link>=0);
 attr=(union bpf_attr){0};attr.iter_create.link_fd=link;int iter=bpf(BPF_ITER_CREATE,&attr);CHECK(iter>=0);
 char output[8];CHECK(read(iter,output,sizeof(output))==0);
 for(int i=0;i<3;++i){
  uint32_t key=descriptors[i];struct result observed={0},expected={.seen=1};
  if(i){
   socklen_t length=sizeof(expected.type);CHECK(getsockopt(descriptors[i],SOL_SOCKET,SO_TYPE,&expected.type,&length)==0);
   struct sockaddr_storage peer={0};length=sizeof(peer);CHECK(getpeername(descriptors[i],(struct sockaddr *)&peer,&length)==0);
   expected.present=1;expected.family=peer.ss_family;
   if(peer.ss_family==AF_INET)memcpy(expected.address,&((struct sockaddr_in *)&peer)->sin_addr,4);
   else memcpy(expected.address,&((struct sockaddr_in6 *)&peer)->sin6_addr,16);
  }
  attr=(union bpf_attr){0};attr.map_fd=map;attr.key=(uintptr_t)&key;attr.value=(uintptr_t)&observed;CHECK(bpf(BPF_MAP_LOOKUP_ELEM,&attr)==0);
  printf("{\"phase\":\"socket\",\"uid\":%u,\"fd\":%u,\"seen\":%u,\"present\":%u,\"type\":%u,\"family\":%u,\"match\":%s}\n",getuid(),key,observed.seen,observed.present,observed.type,observed.family,memcmp(&observed,&expected,sizeof(expected))==0?"true":"false");fflush(stdout);
  CHECK(memcmp(&observed,&expected,sizeof(expected))==0);
 }
 CHECK(read(iter,output,sizeof(output))==0);
 CHECK(close(iter)==0&&close(link)==0&&close(prog)==0&&close(map)==0);
 for(int i=0;i<3;++i)CHECK(close(descriptors[i])==0);
 return 0;
}
