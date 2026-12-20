// SPDX-License-Identifier: MIT
#include "jit_elf.hpp"
#include <cerrno>
#if defined(__linux__) && defined(__x86_64__)
#include <array>
#include <cstring>
#include <elf.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <cstdlib>

namespace bpftime::vm::ubpf {
namespace {
// Bounded CFI: the producer records only the native entry/exit frame changes.
struct frame_writer {
 std::array<uint8_t, 2048> bytes{};
 size_t used = 0;
 bool valid = true;
 void byte(uint8_t v) { if (used < bytes.size()) bytes[used++] = v; else valid = false; }
 void word(uint32_t v) { for (unsigned i=0;i<4;i++) byte(v >> (i*8)); }
 void uleb(uint32_t v) { do { uint8_t x=v&127;v>>=7;byte(x|(v?128:0)); } while(v); }
 void length(size_t start) {
  while (used%4) byte(0);
  uint32_t n=used-start-4;
  if (valid) std::memcpy(bytes.data()+start,&n,4);
 }
};
int put(int fd, const void *buffer, size_t size, off_t offset) {
 auto p=static_cast<const uint8_t *>(buffer);
 while(size) {
  ssize_t n=pwrite(fd,p,size,offset);
  if(n<0) { if(errno==EINTR) continue; return -errno; }
  if(!n) return -EIO;
  p+=n;offset+=n;size-=n;
 }
 return 0;
}
}
int publish_jit_elf(const void *code, size_t size, const jit_cfi_row *rows,
                    size_t count, void **published) noexcept {
 constexpr size_t page=4096;
 if(!published || !code || !size || !rows || !count || count>64 ||
    sysconf(_SC_PAGESIZE)!=page ||
    size>4*1024*1024) return -EINVAL;
 const size_t frame_offset=(page+size+7)&~size_t(7);
 frame_writer f;
 // CIE: zR augmentation, signed PC-relative FDE address, CFA=rsp+8.
 f.word(0);f.word(0);f.byte(1);f.byte('z');f.byte('R');f.byte(0);
 f.uleb(1);f.byte(0x78);f.uleb(16);f.uleb(1);f.byte(0x1b);
 f.byte(0x0c);f.uleb(7);f.uleb(8);f.byte(0x90);f.uleb(1);f.length(0);
 size_t start=f.used;f.word(0);f.word(f.used);
 int64_t relative=int64_t(page)-int64_t(frame_offset+f.used);
 f.word(static_cast<uint32_t>(relative));f.word(size);f.uleb(0);
 uint32_t pc=0;
 for(size_t i=0;i<count;i++) {
  const auto &row=rows[i];
  if(row.pc<pc || row.pc>=size || row.reg>16) return -EINVAL;
  if(row.pc!=pc) { f.byte(0x04);f.word(row.pc-pc);pc=row.pc; }
  if(row.operation==0x0c) { f.byte(0x0c);f.uleb(row.reg);f.uleb(row.value); }
  else if(row.operation==0x80) { f.byte(0x80|row.reg);f.uleb(row.value); }
  else if(row.operation==0xc0) f.byte(0xc0|row.reg);
  else return -EINVAL;
 }
 f.length(start);f.word(0);
 if(!f.valid) return -E2BIG;
 constexpr char names[]="\0.text\0.eh_frame\0.shstrtab\0";
 size_t names_offset=frame_offset+f.used;
 size_t sections_offset=(names_offset+sizeof(names)+7)&~size_t(7);
 std::array<Elf64_Shdr,4> sections{};
 sections[1]={1,SHT_PROGBITS,SHF_ALLOC|SHF_EXECINSTR,page,page,size,0,0,16,0};
 sections[2]={7,SHT_PROGBITS,SHF_ALLOC,frame_offset,frame_offset,f.used,0,0,8,0};
 sections[3]={17,SHT_STRTAB,0,0,names_offset,sizeof(names),0,0,1,0};
 Elf64_Ehdr h{};std::memcpy(h.e_ident,ELFMAG,SELFMAG);
 h.e_ident[EI_CLASS]=ELFCLASS64;h.e_ident[EI_DATA]=ELFDATA2LSB;h.e_ident[EI_VERSION]=EV_CURRENT;
 h.e_type=ET_DYN;h.e_machine=EM_X86_64;h.e_version=EV_CURRENT;
 h.e_ehsize=sizeof(h);h.e_phoff=sizeof(h);h.e_phentsize=sizeof(Elf64_Phdr);h.e_phnum=1;
 h.e_shoff=sections_offset;h.e_shentsize=sizeof(Elf64_Shdr);h.e_shnum=4;h.e_shstrndx=3;
 Elf64_Phdr ph{PT_LOAD,PF_R|PF_X,page,page,0,size,size,page};
 // Respect the host file-size limit before a write can raise SIGXFSZ.
 struct rlimit limit{};
 if(getrlimit(RLIMIT_FSIZE,&limit)) return -errno;
 const size_t file_size=sections_offset+sizeof(sections);
 if(file_size>limit.rlim_cur || file_size>4*1024*1024) return -EFBIG;
 const char *directory=std::getenv("BPFTIME_JIT_ELF_DIR");
 if(!directory || !*directory) return -ENOTSUP;
 int dir=open(directory,O_RDONLY|O_DIRECTORY|O_CLOEXEC|O_NOFOLLOW);
 if(dir<0) return -errno;
 struct stat info{};
 if(fstat(dir,&info) || info.st_uid!=geteuid() || (info.st_mode&0777)!=0700) {
  close(dir);return -EACCES;
 }
 // Exclusive fixed names bound the entire session, including concurrent VMs.
 char name[]="jit-00.elf";
 int fd=-1;
 for(unsigned slot=0;slot<64;slot++) {
  name[4]='0'+slot/10;name[5]='0'+slot%10;
  fd=openat(dir,name,O_CREAT|O_EXCL|O_RDWR|O_CLOEXEC|O_NOFOLLOW,0600);
  if(fd>=0 || errno!=EEXIST) break;
 }
 if(fd<0) { close(dir);return -ENOSPC; }
 int rc=0;
 if(ftruncate(fd,sections_offset+sizeof(sections))) rc=-errno;
 if(!rc) rc=put(fd,&h,sizeof(h),0);
 if(!rc) rc=put(fd,&ph,sizeof(ph),sizeof(h));
 if(!rc) rc=put(fd,code,size,page);
 if(!rc) rc=put(fd,f.bytes.data(),f.used,frame_offset);
 if(!rc) rc=put(fd,names,sizeof(names),names_offset);
 if(!rc) rc=put(fd,sections.data(),sizeof(sections),sections_offset);
 // Publication leaves the existing executable intact on every failure.
 void *image = MAP_FAILED;
 if(!rc) {
  image=mmap(nullptr,size,PROT_READ|PROT_EXEC,MAP_PRIVATE,fd,page);
  if(image==MAP_FAILED) rc=-errno;
 }
 if(!rc) *published=image;
 close(fd);
 if(rc) unlinkat(dir,name,0);
 close(dir);
 return rc;
}
}
#else
namespace bpftime::vm::ubpf {
int publish_jit_elf(const void *, size_t, const jit_cfi_row *, size_t, void **) noexcept { return -ENOTSUP; }
}
#endif

#if defined(__linux__) && defined(__x86_64__)
extern "C" __attribute__((visibility("hidden"))) void *bpftime_publish_jit_elf(const void *code, size_t size)
{
 using namespace bpftime::vm::ubpf;
 const char *directory=std::getenv("BPFTIME_JIT_ELF_DIR");
 if(!directory || !*directory) return nullptr;
 if(size<8) return nullptr;
 const auto *bytes=static_cast<const uint8_t *>(code);
 uint32_t count=0,magic=0;
 std::memcpy(&count,bytes+size-8,4);std::memcpy(&magic,bytes+size-4,4);
 std::array<jit_cfi_row,64> rows{};
 if(magic!=0x43464942 || !count || count>rows.size() ||
    count*sizeof(jit_cfi_row)>size-8) return nullptr;
 std::memcpy(rows.data(),bytes+size-8-count*sizeof(jit_cfi_row),count*sizeof(jit_cfi_row));
 void *published=nullptr;
 return publish_jit_elf(code,size,rows.data(),count,&published)==0 ? published : nullptr;
}
#endif
