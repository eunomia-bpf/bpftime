import Lake
open Lake DSL
package bpftimeRuntime
require flowlean from git "https://github.com/eunomia-bpf/flowlean.git" @ "63b3c372c5e576b4262f7b9a5f02b5599e1a5e16"
@[default_target] lean_lib BpftimeRuntime
