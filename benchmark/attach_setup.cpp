// SPDX-License-Identifier: MIT
// Compare the merge-base headers and current C ABI in the same process.
#include "uprobe_attach_utils.hpp"
#include "bpftime_attach_rs.h"
#include <chrono>
#include <cstdio>
extern "C" __attribute__((noinline,used)) int setup_fixture(int x) { return x + 1; }
int main() {
 using namespace bpftime::attach;
 if(find_function_addr_by_name("setup_fixture") != (void*)setup_fixture || bpftime_attach_rs_find_function_addr_by_name("setup_fixture") != (void*)setup_fixture) return 1;
 for (int rep=0;rep<9;rep++) for(int swap=0;swap<2;swap++) {
  int current=(rep+swap)%2;
  for(int kind=0;kind<2;kind++) {
   int n=kind?200:2000;
   auto start=std::chrono::steady_clock::now();
   for(int i=0;i<n;i++) {
    void *p=kind ? (current ? bpftime_attach_rs_find_function_addr_by_name("setup_fixture") : find_function_addr_by_name("setup_fixture")) : (current ? bpftime_attach_rs_resolve_function_addr_by_module_offset((const uint8_t*)"",0,1) : resolve_function_addr_by_module_offset("",1));
    asm volatile("" : : "r"(p) : "memory");
   }
   auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-start).count();
   printf("%d,%d,%d,%.2f\n",rep,current,kind,(double)ns/n);
  }
 }
}
