//! NVIDIA attach backend. The internal C entry points go away with the
//! corresponding C++ callers in Wave 2.
mod compiler;
mod device;
mod elf;
mod gdr;
mod maps;
mod ptx;
