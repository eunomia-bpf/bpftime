/* SPDX-License-Identifier: MIT */
#include <pthread.h>
#include <stdio.h>
static pthread_key_t key;
static int marker;
__attribute__((constructor)) static void initialize_host_key(void)
{
 if (pthread_key_create(&key, NULL) || pthread_setspecific(key, &marker))
  __builtin_trap();
}
int main(void)
{
 int preserved = pthread_getspecific(key) == &marker;
 if (!preserved)
  fputs("preloaded runtime changed a host pthread key\n", stderr);
 pthread_key_delete(key);
 return preserved ? 0 : 1;
}
