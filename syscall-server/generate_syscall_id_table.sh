#! /bin/sh

# script to print all the syscalls in a system
# usage <script_name> <file_name>
# usage ./generate_syscall_id_table syscalls.txt

generate_linux_table() {
    # Split compiler launchers and arguments without expanding globs.
    set -f
    set -- ${CC:-cc}
    printf '#include <sys/syscall.h>\n' | "$@" -E -dM - | \
    awk '$1 == "#define" && $2 ~ /^__NR_[A-Za-z0-9_]+$/ &&
         $2 !~ /^__NR_(syscalls|arch_specific_syscall)$/ {
        printf "\"%s\" %s\n", substr($2, 6), $2
    }' | { printf '#include <sys/syscall.h>\n'; cat; } | "$@" -E -P - | \
    awk '
        /^"[^"]+"[ \t]+[0-9()+ \-]+$/ {
            name = substr($1, 2, length($1) - 2)
            $1 = ""
            gsub(/[() \t]/, "")
            if (!/^[0-9]+(\+[0-9]+)?$/) next
            split($0, parts, "+")
            print name, parts[1] + parts[2]
        }
    '
}

case "$(uname)" in
    Linux) generate_linux_table > "$1" ;;
    Darwin)
        echo '#include <sys/syscall.h>' | gcc -E -dM - |
        awk '/^#define SYS_.*[0-9]$/ {print substr($2, 5), $3}' > "$1"
        ;;
esac
