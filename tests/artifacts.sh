#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
dir=target/release
if [ "${1:-}" = aarch64 ]; then dir=target/aarch64-unknown-linux-gnu/release; fi
lib=$dir/libinline_hook
loader=ld-linux-x86-64.so.2
if [ "${1:-}" = aarch64 ]; then loader=ld-linux-aarch64.so.1; fi
needed=$(readelf -d "$lib.so" | awk '/NEEDED/ {gsub(/[][]/, "", $NF); print $NF}' | LC_ALL=C sort)
test "$needed" = "$(printf '%s\n' "$loader" libc.so.6)"
nm -D --defined-only "$lib.so"
readelf --dyn-syms --wide "$lib.so"
exports=$(nm -D --defined-only --format=just-symbols "$lib.so" | LC_ALL=C sort)
expected=$(sed -n '/global:/,/local:/p' bindings/c/exports.map | grep -o 'ih_[a-z_]*' | LC_ALL=C sort)
test "$exports" = "$expected"
# The shared link rejects undefined references. An archive defers resolution
# until the consumer link, so also inspect all members for the panic sentinel.
for file in "$lib.so" "$lib.a"; do
  symbols=$(readelf -Ws "$file")
  if printf '%s\n' "$symbols" | grep -F ih_unreachable_panic; then exit 1; fi
done
tool=
size=592
versions='GLIBC_2\.(2\.5|14)'
if [ "$loader" = ld-linux-aarch64.so.1 ]; then
  tool=aarch64-linux-gnu-
  versions='GLIBC_2\.17'
fi
tls=$(readelf -lW "$lib.so" | awk '$1=="TLS"{print $5,$6,$NF}')
test "$tls" = "$(printf '0x000000 0x%06x 0x8' "$size")"
memsz=$(printf '%s\n' "$tls" | awk '{print $2}')
test "$((memsz))" -le 600
if readelf -Ws "$lib.so" | grep -E "__tls_get_addr|getauxval|__errno_location|\b(malloc|calloc|realloc|free)\b"; then exit 1; fi
if readelf -V "$lib.so" | awk '/Name:/{print $3}' | grep -Ev "^($versions)$"; then exit 1; fi
test "$(printf '%s\n' "$exports" | wc -l)" -eq 10
# The stripped shared object has no local names. Inspect the release archive.
body=$("$tool"objdump -dr --no-show-raw-insn --disassemble=ih_dispatch_fast "$lib.a" |
  sed -n '/<ih_dispatch_fast>:/,/^$/p')
printf '%s\n' "$body" | grep -q ih_tls_address
if printf '%s\n' "$body" | sed -E "s/^[^:]*:/:/; s/[[:xdigit:]]+ <[^>]+>//g" | grep -Ei '\b([xyz]mm|mm|[vqdsbhzp])[0-9]+\b|%st\b|\b(fpcr|fpsr|mxcsr)\b|:[[:space:]]+(f[a-z]+|v[a-z]+|emms|[fx]rstor|[fx]save)'; then exit 1; fi
if printf '%s\n' "$body" | grep 'R_' | grep -Ev 'ih_(tls_address|fast_return|int_return|return|fast_override|stack_fast_enter|stack_int_enter)|\.bss\.[[:alnum:]_]*RETURN_SITES(-0x4)?$'; then exit 1; fi
