import InlineHookCore.Isa.X86_64

namespace X86Dispatcher

-- BEGIN TEXT
def tls_addressCode : List (BitVec 8) := [
  0x64, 0x48, 0x8b, 0x04, 0x25, 0x00, 0x00, 0x00, 0x00, 0x48, 0x03, 0x05, 0x00, 0x00, 0x00, 0x00,
  0xc3]

def plain_returnCode : List (BitVec 8) := [
  0xf3, 0x0f, 0x1e, 0xfa]

def returnCode : List (BitVec 8) := [
  0xf3, 0x0f, 0x1e, 0xfa, 0x48, 0x8d, 0x64, 0x24, 0x80, 0x41, 0x53, 0x49, 0xc7, 0xc3, 0x00, 0x00,
  0x00, 0x00, 0xe9, 0x00, 0x00, 0x00, 0x00]

def overrideCode : List (BitVec 8) := [
  0xf3, 0x0f, 0x1e, 0xfa, 0x48, 0x8d, 0xa4, 0x24, 0x88, 0x00, 0x00, 0x00, 0xc3]

def entryCode : List (BitVec 8) := [
  0xf3, 0x0f, 0x1e, 0xfa, 0x9c, 0x50, 0x51, 0x52, 0x53, 0x55, 0x56, 0x57, 0x41, 0x50, 0x41, 0x51,
  0x41, 0x52, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57, 0x4d, 0x89, 0xdd, 0x48, 0x89, 0xe5,
  0x64, 0x4c, 0x8b, 0x24, 0x25, 0x00, 0x00, 0x00, 0x00, 0x4c, 0x03, 0x25, 0x00, 0x00, 0x00, 0x00,
  0x41, 0x80, 0xbc, 0x24, 0xec, 0x00, 0x00, 0x00, 0x00, 0x75, 0x76, 0x41, 0xc6, 0x84, 0x24, 0xec,
  0x00, 0x00, 0x00, 0x01, 0x4d, 0x89, 0xe6, 0x48, 0x81, 0xec, 0x88, 0x0a, 0x00, 0x00, 0x48, 0x83,
  0xe4, 0xc0, 0x49, 0x89, 0xe4, 0x49, 0x8d, 0xbc, 0x24, 0x00, 0x02, 0x00, 0x00, 0x31, 0xc0, 0xb9,
  0x08, 0x00, 0x00, 0x00, 0xfc, 0xf3, 0x48, 0xab, 0x8b, 0x05, 0x00, 0x00, 0x00, 0x00, 0x85, 0xc0,
  0x74, 0x09, 0x31, 0xd2, 0x49, 0x0f, 0xae, 0x24, 0x24, 0xeb, 0x05, 0x49, 0x0f, 0xae, 0x04, 0x24,
  0x4c, 0x89, 0xdf, 0x48, 0x89, 0xee, 0xe8, 0x00, 0x00, 0x00, 0x00, 0x48, 0x89, 0x45, 0xf8, 0x8b,
  0x05, 0x00, 0x00, 0x00, 0x00, 0x85, 0xc0, 0x74, 0x09, 0x31, 0xd2, 0x49, 0x0f, 0xae, 0x2c, 0x24,
  0xeb, 0x05, 0x49, 0x0f, 0xae, 0x0c, 0x24, 0x41, 0xc6, 0x86, 0xec, 0x00, 0x00, 0x00, 0x00, 0xeb,
  0x08, 0x49, 0x8b, 0x43, 0x28, 0x48, 0x89, 0x45, 0xf8, 0x48, 0x89, 0xec, 0x41, 0x5f, 0x41, 0x5e,
  0x4d, 0x85, 0xed, 0x41, 0x5d, 0x41, 0x5c, 0x41, 0x5a, 0x41, 0x59, 0x41, 0x58, 0x5f, 0x5e, 0x5d,
  0x5b, 0x5a, 0x59, 0x58, 0x74, 0x0a, 0x9d, 0x4c, 0x8b, 0x1c, 0x24, 0x3e, 0xff, 0x64, 0x24, 0x80,
  0x9d, 0x4c, 0x8b, 0x1c, 0x24, 0x48, 0x8d, 0x64, 0x24, 0x80, 0xc2, 0x00, 0x01]

def fast_overrideCode : List (BitVec 8) := [
  0xf3, 0x0f, 0x1e, 0xfa, 0xc3]

def fast_entryCode : List (BitVec 8) := [
  0xf3, 0x0f, 0x1e, 0xfa, 0x48, 0x8d, 0x64, 0x24, 0xf8, 0x41, 0x52, 0x50, 0x41, 0x51, 0x41, 0x50,
  0x51, 0x52, 0x56, 0x57, 0x4c, 0x89, 0xdf, 0x48, 0x89, 0xe6, 0x48, 0x8d, 0x64, 0x24, 0x80, 0x0f,
  0x29, 0x04, 0x24, 0x0f, 0x29, 0x4c, 0x24, 0x10, 0x0f, 0x29, 0x54, 0x24, 0x20, 0x0f, 0x29, 0x5c,
  0x24, 0x30, 0x0f, 0x29, 0x64, 0x24, 0x40, 0x0f, 0x29, 0x6c, 0x24, 0x50, 0x0f, 0x29, 0x74, 0x24,
  0x60, 0x0f, 0x29, 0x7c, 0x24, 0x70, 0xe8, 0x00, 0x00, 0x00, 0x00, 0x49, 0x89, 0xc3, 0x0f, 0x28,
  0x04, 0x24, 0x0f, 0x28, 0x4c, 0x24, 0x10, 0x0f, 0x28, 0x54, 0x24, 0x20, 0x0f, 0x28, 0x5c, 0x24,
  0x30, 0x0f, 0x28, 0x64, 0x24, 0x40, 0x0f, 0x28, 0x6c, 0x24, 0x50, 0x0f, 0x28, 0x74, 0x24, 0x60,
  0x0f, 0x28, 0x7c, 0x24, 0x70, 0x48, 0x8d, 0xa4, 0x24, 0x80, 0x00, 0x00, 0x00, 0x5f, 0x5e, 0x5a,
  0x59, 0x41, 0x58, 0x41, 0x59, 0x58, 0x41, 0x5a, 0x48, 0x8d, 0x64, 0x24, 0x08, 0x3e, 0x41, 0xff,
  0xe3]

def plain_fast_returnCode : List (BitVec 8) := [
  0xf3, 0x0f, 0x1e, 0xfa]

def fast_returnCode : List (BitVec 8) := [
  0xf3, 0x0f, 0x1e, 0xfa, 0x52, 0x50, 0x49, 0xc7, 0xc3, 0x00, 0x00, 0x00, 0x00, 0x4c, 0x89, 0xdf,
  0x48, 0x89, 0xe6, 0x48, 0x8d, 0x64, 0x24, 0xe0, 0x0f, 0x29, 0x04, 0x24, 0x0f, 0x29, 0x4c, 0x24,
  0x10, 0xe8, 0x00, 0x00, 0x00, 0x00, 0x49, 0x89, 0xc3, 0x0f, 0x28, 0x04, 0x24, 0x0f, 0x28, 0x4c,
  0x24, 0x10, 0x48, 0x8d, 0x64, 0x24, 0x20, 0x58, 0x5a, 0x3e, 0x41, 0xff, 0xe3]

def int_entryCode : List (BitVec 8) := [
  0xf3, 0x0f, 0x1e, 0xfa, 0x48, 0x8d, 0x64, 0x24, 0xf8, 0x41, 0x52, 0x50, 0x41, 0x51, 0x41, 0x50,
  0x51, 0x52, 0x56, 0x57, 0x4c, 0x89, 0xdf, 0x48, 0x89, 0xe6, 0xe8, 0x00, 0x00, 0x00, 0x00, 0x49,
  0x89, 0xc3, 0x5f, 0x5e, 0x5a, 0x59, 0x41, 0x58, 0x41, 0x59, 0x58, 0x41, 0x5a, 0x48, 0x8d, 0x64,
  0x24, 0x08, 0x3e, 0x41, 0xff, 0xe3]

def plain_int_returnCode : List (BitVec 8) := [
  0xf3, 0x0f, 0x1e, 0xfa]

def int_returnCode : List (BitVec 8) := [
  0xf3, 0x0f, 0x1e, 0xfa, 0x52, 0x50, 0x49, 0xc7, 0xc3, 0x00, 0x00, 0x00, 0x00, 0x4c, 0x89, 0xdf,
  0x48, 0x89, 0xe6, 0xe8, 0x00, 0x00, 0x00, 0x00, 0x49, 0x89, 0xc3, 0x58, 0x5a, 0x3e, 0x41, 0xff,
  0xe3]

def stack_returnCode : List (BitVec 8) := [
  0x0f, 0x1f, 0x40, 0x00, 0xf3, 0x0f, 0x1e, 0xfa, 0x5d, 0x48, 0x8d, 0x64, 0x24, 0x80, 0x41, 0x53,
  0x49, 0xc7, 0xc3, 0x01, 0x00, 0x00, 0x00, 0xe9, 0x00, 0x00, 0x00, 0x00]

def stack_enterCode : List (BitVec 8) := [
  0xf3, 0x0f, 0x1e, 0xfa, 0x48, 0x8d, 0x64, 0x24, 0xf0, 0x3e, 0xff, 0xa4, 0x24, 0x80, 0x00, 0x00,
  0x00]

def stack_fast_returnCode : List (BitVec 8) := [
  0x0f, 0x1f, 0x40, 0x00, 0xf3, 0x0f, 0x1e, 0xfa, 0x5d, 0x48, 0x8d, 0x64, 0x24, 0xf8, 0x52, 0x50,
  0x49, 0xc7, 0xc3, 0x01, 0x00, 0x00, 0x00, 0x4c, 0x89, 0xdf, 0x48, 0x89, 0xe6, 0x48, 0x8d, 0x64,
  0x24, 0xe0, 0x0f, 0x29, 0x04, 0x24, 0x0f, 0x29, 0x4c, 0x24, 0x10, 0xe8, 0x00, 0x00, 0x00, 0x00,
  0x0f, 0x28, 0x04, 0x24, 0x0f, 0x28, 0x4c, 0x24, 0x10, 0x48, 0x8d, 0x64, 0x24, 0x20, 0x58, 0x5a,
  0x48, 0x8d, 0x64, 0x24, 0x08, 0xc3]

def stack_fast_enterCode : List (BitVec 8) := [
  0xf3, 0x0f, 0x1e, 0xfa, 0x4c, 0x8d, 0x1d, 0xb3, 0xff, 0xff, 0xff, 0x4c, 0x89, 0x5c, 0x24, 0xf0,
  0x4c, 0x8b, 0x5c, 0x24, 0xf8, 0x48, 0x89, 0x6c, 0x24, 0xf8, 0x48, 0x8d, 0x6c, 0x24, 0xf8, 0x48,
  0x8d, 0x64, 0x24, 0xf0, 0x3e, 0x41, 0xff, 0xe3]

def stack_int_returnCode : List (BitVec 8) := [
  0x0f, 0x1f, 0x40, 0x00, 0xf3, 0x0f, 0x1e, 0xfa, 0x5d, 0x48, 0x8d, 0x64, 0x24, 0xf8, 0x52, 0x50,
  0x49, 0xc7, 0xc3, 0x01, 0x00, 0x00, 0x00, 0x4c, 0x89, 0xdf, 0x48, 0x89, 0xe6, 0xe8, 0x00, 0x00,
  0x00, 0x00, 0x58, 0x5a, 0x48, 0x8d, 0x64, 0x24, 0x08, 0xc3]

def stack_int_enterCode : List (BitVec 8) := [
  0xf3, 0x0f, 0x1e, 0xfa, 0x4c, 0x8d, 0x1d, 0xcf, 0xff, 0xff, 0xff, 0x4c, 0x89, 0x5c, 0x24, 0xf0,
  0x4c, 0x8b, 0x5c, 0x24, 0xf8, 0x48, 0x89, 0x6c, 0x24, 0xf8, 0x48, 0x8d, 0x6c, 0x24, 0xf8, 0x48,
  0x8d, 0x64, 0x24, 0xf0, 0x3e, 0x41, 0xff, 0xe3]

def bridgeCode : List (BitVec 8) := [
  0x48, 0x83, 0xec, 0x08, 0x4c, 0x89, 0xfa, 0x48, 0x89, 0xe9, 0xe8, 0x00, 0x00, 0x00, 0x00, 0x49,
  0x89, 0xd7, 0x48, 0x83, 0xc4, 0x08, 0xc3]

def return_offsetCode : List (BitVec 8) := [
  0xb8, 0x04, 0x00, 0x00, 0x00, 0x48, 0x8b, 0x15, 0x00, 0x00, 0x00, 0x00, 0x48, 0x85, 0xd2, 0x74,
  0x0b, 0x48, 0x3b, 0x15, 0x00, 0x00, 0x00, 0x00, 0x75, 0x02, 0x31, 0xc0, 0xc3]
-- END TEXT

-- BEGIN MACH
def darwinCode : List (BitVec 8) := [
  0x48, 0x8b, 0x3d, 0x00, 0x00, 0x00, 0x00, 0xff, 0x27, 0xf3, 0x0f, 0x1e, 0xfa, 0x48, 0x8d, 0x64,
  0x24, 0x80, 0x41, 0x53, 0x49, 0xc7, 0xc3, 0x00, 0x00, 0x00, 0x00, 0xe9, 0x00, 0x00, 0x00, 0x00,
  0xf3, 0x0f, 0x1e, 0xfa, 0x48, 0x8d, 0xa4, 0x24, 0x88, 0x00, 0x00, 0x00, 0xc3, 0xf3, 0x0f, 0x1e,
  0xfa, 0x9c, 0x50, 0x51, 0x52, 0x53, 0x55, 0x56, 0x57, 0x41, 0x50, 0x41, 0x51, 0x41, 0x52, 0x41,
  0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57, 0x4d, 0x89, 0xdd, 0x48, 0x89, 0xe5, 0x48, 0x83, 0xe4,
  0xf0, 0xe8, 0x00, 0x00, 0x00, 0x00, 0x49, 0x89, 0xc4, 0x4d, 0x89, 0xeb, 0x41, 0x80, 0xbc, 0x24,
  0xec, 0x00, 0x00, 0x00, 0x00, 0x75, 0x76, 0x41, 0xc6, 0x84, 0x24, 0xec, 0x00, 0x00, 0x00, 0x01,
  0x4d, 0x89, 0xe6, 0x48, 0x81, 0xec, 0x88, 0x0a, 0x00, 0x00, 0x48, 0x83, 0xe4, 0xc0, 0x49, 0x89,
  0xe4, 0x49, 0x8d, 0xbc, 0x24, 0x00, 0x02, 0x00, 0x00, 0x31, 0xc0, 0xb9, 0x08, 0x00, 0x00, 0x00,
  0xfc, 0xf3, 0x48, 0xab, 0x8b, 0x05, 0x00, 0x00, 0x00, 0x00, 0x85, 0xc0, 0x74, 0x09, 0x31, 0xd2,
  0x49, 0x0f, 0xae, 0x24, 0x24, 0xeb, 0x05, 0x49, 0x0f, 0xae, 0x04, 0x24, 0x4c, 0x89, 0xdf, 0x48,
  0x89, 0xee, 0xe8, 0x00, 0x00, 0x00, 0x00, 0x48, 0x89, 0x45, 0xf8, 0x8b, 0x05, 0x00, 0x00, 0x00,
  0x00, 0x85, 0xc0, 0x74, 0x09, 0x31, 0xd2, 0x49, 0x0f, 0xae, 0x2c, 0x24, 0xeb, 0x05, 0x49, 0x0f,
  0xae, 0x0c, 0x24, 0x41, 0xc6, 0x86, 0xec, 0x00, 0x00, 0x00, 0x00, 0xeb, 0x08, 0x49, 0x8b, 0x43,
  0x28, 0x48, 0x89, 0x45, 0xf8, 0x48, 0x89, 0xec, 0x41, 0x5f, 0x41, 0x5e, 0x4d, 0x85, 0xed, 0x41,
  0x5d, 0x41, 0x5c, 0x41, 0x5a, 0x41, 0x59, 0x41, 0x58, 0x5f, 0x5e, 0x5d, 0x5b, 0x5a, 0x59, 0x58,
  0x74, 0x0a, 0x9d, 0x4c, 0x8b, 0x1c, 0x24, 0x3e, 0xff, 0x64, 0x24, 0x80, 0x9d, 0x4c, 0x8b, 0x1c,
  0x24, 0x48, 0x8d, 0x64, 0x24, 0x80, 0xc2, 0x00, 0x01, 0xf3, 0x0f, 0x1e, 0xfa, 0xc3, 0xf3, 0x0f,
  0x1e, 0xfa, 0x48, 0x8d, 0x64, 0x24, 0xf8, 0x41, 0x52, 0x50, 0x41, 0x51, 0x41, 0x50, 0x51, 0x52,
  0x56, 0x57, 0x4c, 0x89, 0xdf, 0x48, 0x89, 0xe6, 0x48, 0x8d, 0x64, 0x24, 0x80, 0x0f, 0x29, 0x04,
  0x24, 0x0f, 0x29, 0x4c, 0x24, 0x10, 0x0f, 0x29, 0x54, 0x24, 0x20, 0x0f, 0x29, 0x5c, 0x24, 0x30,
  0x0f, 0x29, 0x64, 0x24, 0x40, 0x0f, 0x29, 0x6c, 0x24, 0x50, 0x0f, 0x29, 0x74, 0x24, 0x60, 0x0f,
  0x29, 0x7c, 0x24, 0x70, 0xe8, 0x00, 0x00, 0x00, 0x00, 0x49, 0x89, 0xc3, 0x0f, 0x28, 0x04, 0x24,
  0x0f, 0x28, 0x4c, 0x24, 0x10, 0x0f, 0x28, 0x54, 0x24, 0x20, 0x0f, 0x28, 0x5c, 0x24, 0x30, 0x0f,
  0x28, 0x64, 0x24, 0x40, 0x0f, 0x28, 0x6c, 0x24, 0x50, 0x0f, 0x28, 0x74, 0x24, 0x60, 0x0f, 0x28,
  0x7c, 0x24, 0x70, 0x48, 0x8d, 0xa4, 0x24, 0x80, 0x00, 0x00, 0x00, 0x5f, 0x5e, 0x5a, 0x59, 0x41,
  0x58, 0x41, 0x59, 0x58, 0x41, 0x5a, 0x48, 0x8d, 0x64, 0x24, 0x08, 0x3e, 0x41, 0xff, 0xe3, 0xf3,
  0x0f, 0x1e, 0xfa, 0x52, 0x50, 0x49, 0xc7, 0xc3, 0x00, 0x00, 0x00, 0x00, 0x4c, 0x89, 0xdf, 0x48,
  0x89, 0xe6, 0x48, 0x8d, 0x64, 0x24, 0xe0, 0x0f, 0x29, 0x04, 0x24, 0x0f, 0x29, 0x4c, 0x24, 0x10,
  0xe8, 0x00, 0x00, 0x00, 0x00, 0x49, 0x89, 0xc3, 0x0f, 0x28, 0x04, 0x24, 0x0f, 0x28, 0x4c, 0x24,
  0x10, 0x48, 0x8d, 0x64, 0x24, 0x20, 0x58, 0x5a, 0x3e, 0x41, 0xff, 0xe3, 0xf3, 0x0f, 0x1e, 0xfa,
  0x48, 0x8d, 0x64, 0x24, 0xf8, 0x41, 0x52, 0x50, 0x41, 0x51, 0x41, 0x50, 0x51, 0x52, 0x56, 0x57,
  0x4c, 0x89, 0xdf, 0x48, 0x89, 0xe6, 0xe8, 0x00, 0x00, 0x00, 0x00, 0x49, 0x89, 0xc3, 0x5f, 0x5e,
  0x5a, 0x59, 0x41, 0x58, 0x41, 0x59, 0x58, 0x41, 0x5a, 0x48, 0x8d, 0x64, 0x24, 0x08, 0x3e, 0x41,
  0xff, 0xe3, 0xf3, 0x0f, 0x1e, 0xfa, 0x52, 0x50, 0x49, 0xc7, 0xc3, 0x00, 0x00, 0x00, 0x00, 0x4c,
  0x89, 0xdf, 0x48, 0x89, 0xe6, 0xe8, 0x00, 0x00, 0x00, 0x00, 0x49, 0x89, 0xc3, 0x58, 0x5a, 0x3e,
  0x41, 0xff, 0xe3, 0x0f, 0x1f, 0x40, 0x00, 0xf3, 0x0f, 0x1e, 0xfa, 0x5d, 0x48, 0x8d, 0x64, 0x24,
  0x80, 0x41, 0x53, 0x49, 0xc7, 0xc3, 0x01, 0x00, 0x00, 0x00, 0xe9, 0x00, 0x00, 0x00, 0x00, 0xf3,
  0x0f, 0x1e, 0xfa, 0x48, 0x8d, 0x64, 0x24, 0xf0, 0x3e, 0xff, 0xa4, 0x24, 0x80, 0x00, 0x00, 0x00,
  0x0f, 0x1f, 0x40, 0x00, 0xf3, 0x0f, 0x1e, 0xfa, 0x5d, 0x48, 0x8d, 0x64, 0x24, 0xf8, 0x52, 0x50,
  0x49, 0xc7, 0xc3, 0x01, 0x00, 0x00, 0x00, 0x4c, 0x89, 0xdf, 0x48, 0x89, 0xe6, 0x48, 0x8d, 0x64,
  0x24, 0xe0, 0x0f, 0x29, 0x04, 0x24, 0x0f, 0x29, 0x4c, 0x24, 0x10, 0xe8, 0x00, 0x00, 0x00, 0x00,
  0x0f, 0x28, 0x04, 0x24, 0x0f, 0x28, 0x4c, 0x24, 0x10, 0x48, 0x8d, 0x64, 0x24, 0x20, 0x58, 0x5a,
  0x48, 0x8d, 0x64, 0x24, 0x08, 0xc3, 0xf3, 0x0f, 0x1e, 0xfa, 0x4c, 0x8d, 0x1d, 0x04, 0x00, 0x00,
  0x00, 0x4c, 0x89, 0x5c, 0x24, 0xf0, 0x4c, 0x8b, 0x5c, 0x24, 0xf8, 0x48, 0x89, 0x6c, 0x24, 0xf8,
  0x48, 0x8d, 0x6c, 0x24, 0xf8, 0x48, 0x8d, 0x64, 0x24, 0xf0, 0x3e, 0x41, 0xff, 0xe3, 0x0f, 0x1f,
  0x40, 0x00, 0xf3, 0x0f, 0x1e, 0xfa, 0x5d, 0x48, 0x8d, 0x64, 0x24, 0xf8, 0x52, 0x50, 0x49, 0xc7,
  0xc3, 0x01, 0x00, 0x00, 0x00, 0x4c, 0x89, 0xdf, 0x48, 0x89, 0xe6, 0xe8, 0x00, 0x00, 0x00, 0x00,
  0x58, 0x5a, 0x48, 0x8d, 0x64, 0x24, 0x08, 0xc3, 0xf3, 0x0f, 0x1e, 0xfa, 0x4c, 0x8d, 0x1d, 0x04,
  0x00, 0x00, 0x00, 0x4c, 0x89, 0x5c, 0x24, 0xf0, 0x4c, 0x8b, 0x5c, 0x24, 0xf8, 0x48, 0x89, 0x6c,
  0x24, 0xf8, 0x48, 0x8d, 0x6c, 0x24, 0xf8, 0x48, 0x8d, 0x64, 0x24, 0xf0, 0x3e, 0x41, 0xff, 0xe3,
  0x48, 0x83, 0xec, 0x08, 0x4c, 0x89, 0xfa, 0x48, 0x89, 0xe9, 0xe8, 0x00, 0x00, 0x00, 0x00, 0x49,
  0x89, 0xd7, 0x48, 0x83, 0xc4, 0x08, 0xc3]
-- END MACH

-- Object .tbss extent, alignment and __tls_get_addr references.
-- SP, CFA offset, RA, carrier, saved PC offset, predecessor offset, stub PC.
def unwindRow : List Nat := [7, 0, 16, 15, 0, 224, 4]
def ordinaryRow : List Nat := [7, 0, 16, 15, 0, 224, 0]
def darwinUnwindRow : List Nat := [7, 0, 16, 15, 0, 224, 4]
def stackUnwindRow : List Nat := [7, 16, 16, 6, 16, 8, 4]
def darwinStackUnwindRow : List Nat := [7, 16, 16, 6, 16, 8, 4]
def darwinCompactUnwindMode : Nat := 0x04000000
def tlsLayout : Nat × Nat × Nat := (592, 8, 0)

theorem pt_tls_bound :
    tlsLayout.1 = 16 + 22 * (2 + 8) + 4 + 2 * 22 * 8 ∧ tlsLayout.1 ≤ 592 ∧
    tlsLayout.2.1 = 2^3 ∧ tlsLayout.2.2 = 0 := by decide +kernel

open Isa X86_64
set_option maxHeartbeats 16000000
set_option maxRecDepth 8192

-- Keep offsets and the length of every instruction, including both sides of
-- conditional branches. Empty or undecodable tails cannot match the schedule.
def scan (code : List Byte) : Nat → List (Nat × Op)
  | 0 => []
  | fuel+1 =>
    if code.isEmpty then [] else
    let (n,op) := decode fun i => code[i]?.getD 0
    (n,op) :: scan (code.drop n) fuel

def order : List Reg := [0,1,2,3,5,6,7,8,9,10,12,13,14,15]
def width (r : Reg) := if r.val < 8 then 1 else 2

def prologue : List (Nat × Op) :=
  [(4,.nop),(1,.pushf)] ++ order.map (fun r => (width r,.push r)) ++
  [(3,.mov 13 11),(3,.mov 5 4),(9,.tls 12),(7,.rip 3 12 0 true),
   (9,.guardTest),(2,.jcc 5 118)]

def dispatch : List (Nat × Op) := [
  (9,.guardSet true),(3,.mov 14 12),(7,.allocate),(4,.alignSP),(3,.mov 12 4),
  (8,.header),(2,.clearAX),(5,.imm 1 8),(1,.cld),(3,.stosq),(6,.rip 139 0 0 false),
  (2,.testMask),(2,.jcc 4 9),(2,.clearDX),(5,.save false),(2,.jump false false 5),
  (5,.save false),(3,.mov 7 11),(3,.mov 6 5),(5,.jump true false 0),
  (4,.destination),(6,.rip 139 0 0 false),(2,.testMask),(2,.jcc 4 9),
  (2,.clearDX),(5,.save true),(2,.jump false false 5),(5,.save true),
  (8,.guardSet false),(2,.jump false false 8)]

def nested : List (Nat × Op) := [(4,.original),(4,.destination)]

def epilogue : List (Nat × Op) :=
  [(3,.mov 4 5),(2,.pop 15),(2,.pop 14),(3,.testSite)] ++
  (order.reverse.drop 2).map (fun r => (width r,.pop r)) ++
  [(2,.jcc 4 10),(1,.popf),(4,.reload),(5,.transfer),
   (1,.popf),(4,.reload),(5,.adjust (-128)),(3,.ret 256)]

theorem entry_bytes :
    scan entryCode 96 = prologue ++ dispatch ++ nested ++ epilogue ∧
    ((scan entryCode 96).map Prod.fst).sum = entryCode.length := by decide +kernel

theorem return_bytes : scan returnCode 6 = [(4,.nop),(5,.adjust (-128)),(2,.push 11),
    (7,.imm 11 0),(5,.jump false false 0)] := by decide +kernel

theorem override_bytes : scan overrideCode 4 = [(4,.nop),(8,.adjust 136),(1,.ret 0)] := by
  decide +kernel

def saveBase (p : Addr) := (p - 2696) &&& ~~~(63 : Addr)

theorem call_alignment (p : Addr) (room : 2767 ≤ p.toNat) :
    let q := (execute (execute {gpr := fun _ => p} .allocate 0) .alignSP 0).gpr 4
    q = saveBase p ∧ q &&& 63 = 0 ∧ q &&& 15 = 0 ∧ 8 ≤ q.toNat ∧
    q.toNat + 512 + 64 ≤ q.toNat + 2688 ∧ q.toNat + 2688 ≤ p.toNat - 8 ∧
    p.toNat - q.toNat ≤ 2759 := by
  let x := p - 2696
  have low : saveBase p &&& 63 = 0 := by
    rw [saveBase, BitVec.and_assoc, show ~~~(63 : Addr) &&& 63 = 0 by decide]
    exact BitVec.and_zero
  have call : saveBase p &&& 15 = 0 := by
    rw [saveBase, BitVec.and_assoc, show ~~~(63 : Addr) &&& 15 = 0 by decide]
    exact BitVec.and_zero
  have disjoint : saveBase p &&& (x &&& 63) = 0 := by
    rw [BitVec.and_comm x, ← BitVec.and_assoc, low]
    exact BitVec.zero_and
  have sum := BitVec.toNat_add_of_and_eq_zero disjoint
  have join : saveBase p ||| (x &&& 63) = x := by
    change (x &&& ~~~(63 : Addr)) ||| (x &&& 63) = x
    rw [← BitVec.and_or_distrib_left, BitVec.not_or_self, BitVec.and_allOnes]
  rw [BitVec.add_eq_or_of_and_eq_zero _ _ disjoint, join] at sum
  have small : (x &&& 63).toNat = x.toNat % 64 := by
    rw [BitVec.toNat_and]
    exact Nat.and_two_pow_sub_one_eq_mod _ 6
  have bound : (2696 : Addr) ≤ p := by change 2696 ≤ p.toNat; omega
  have hx : x.toNat = p.toNat - 2696 := BitVec.toNat_sub_of_le bound
  refine ⟨rfl,low,call,?_⟩
  change 8 ≤ (saveBase p).toNat ∧ (saveBase p).toNat + 512 + 64 ≤ (saveBase p).toNat + 2688 ∧
    (saveBase p).toNat + 2688 ≤ p.toNat - 8 ∧ p.toNat - (saveBase p).toNat ≤ 2759
  omega

-- Execute the actual register setup for the header, including CLD.
def setup (s : State) := ((dispatch.drop 1).take 9).foldl (fun t op => execute t op.2 0) s

theorem header_setup (s : State) :
    let t := setup s
    let q := saveBase (s.gpr 4)
    t.gpr 14 = s.gpr 12 ∧ t.gpr 12 = q ∧ t.gpr 4 = q ∧
    t.gpr 5 = s.gpr 5 ∧ t.fault = s.fault ∧ t.mem = write s.mem (q + 512) 64 0 := by
  have df (x : Addr) : (flag x 10 false)[10] = false := by simp [flag]
  simp [setup, dispatch, execute, put, df, saveBase]

theorem guard_release (s : State) :
    (execute (setup s) (.guardSet false) 0).mem (s.gpr 12 + 236) = 0 := by
  simp only [execute, (header_setup s).1]
  simp [write]

theorem return_sp (p : Addr) :
    p + 8 - 136 - 120 + 248 = p ∧ p + 8 - 16 + 8 = p := by
  simp only [BitVec.sub_eq_add_neg, BitVec.add_assoc]
  exact ⟨BitVec.add_zero p, BitVec.add_zero p⟩

-- Frame slots contain register provenance, independent of the saved values.
inductive Cell where
  | g (r : Reg) | flags | extended | other | replacement | destination | fallback | caller
  deriving DecidableEq

structure Frame where
  live : Cell → Cell := id
  stack : CallFrame.Bytes Cell := fun _ => (.other,0)
  savedState : Cell := .other
  depth : Nat := 0
  writes : List Nat := []
  pc : Cell := .other

def changeReg (f : Frame) (r v : Cell) : Frame :=
  {f with live := fun i => if i = r then v else f.live i}

def store (f : Frame) (c : Cell) :=
  {f with stack := CallFrame.store f.stack (512-f.depth-8) 8 (f.live c),
          depth := f.depth + 8, writes := (f.depth+8) :: f.writes}

def load (f : Frame) (c : Cell) :=
  changeReg {f with depth := f.depth - 8} c (CallFrame.readAs .other f.stack (512-f.depth) 8)

def trace (f : Frame) : Op → Frame
  | .push r => store f (.g r)
  | .pop r => load f (.g r)
  | .pushf => store f .flags
  | .popf => load f .flags
  | .save false => {f with savedState := f.live .extended}
  | .save true => changeReg f .extended f.savedState
  | .jump true _ _ => {f with live := fun _ => .other, writes := (f.depth+8) :: f.writes}
  | .adjust d => {f with depth := (f.depth - d.toInt).toNat}
  | .destination => {f with writes := (f.depth+8) :: f.writes}
  | .testSite | .guardTest | .testMask | .cld => changeReg f .flags .other
  | .reload => changeReg f (.g 11) (CallFrame.readAs .other f.stack (512-f.depth) 8)
  | .mov d r => changeReg f (.g d) (f.live (.g r))
  | .tls d | .imm d _ | .rip _ d _ _ => changeReg f (.g d) .other
  | .header => changeReg f (.g 7) .other
  | .stosq => changeReg (changeReg f (.g 7) .other) (.g 1) .other
  | .clearAX => changeReg f (.g 0) .other
  | .clearDX => changeReg f (.g 2) .other
  | .original => changeReg f (.g 0) .other
  | _ => f

def route (busy fx resume : Bool) : List Op :=
  let path := if busy then nested else dispatch.take 13 ++
    (if fx then (dispatch.drop 16).take 1 else (dispatch.drop 13).take 3) ++
    (dispatch.drop 17).take 7 ++
    (if fx then (dispatch.drop 27).take 1 else (dispatch.drop 24).take 3) ++ dispatch.drop 28
  let exitOps := epilogue.take 17 ++ if resume then epilogue.drop 20 else (epilogue.drop 17).take 3
  ([Op.adjust (-128),.push 11,.imm 11 0] ++ (prologue ++ path ++ exitOps).map Prod.snd)

def restored (f : Frame) : Bool :=
  (List.range 16).all (fun i => i == 4 || decide (f.live (.g (Fin.ofNat 16 i)) = .g (Fin.ofNat 16 i))) &&
  decide (f.live .flags = .flags) && decide (f.live .extended = .extended) &&
  f.writes.all (fun depth => 136 ≤ depth)

theorem frame_round_trip (busy fx resume : Bool) :
    restored ((route busy fx resume).foldl trace {}) = true := by
  cases busy <;> cases fx <;> cases resume <;> decide +kernel

theorem continuation_sp (p : Addr) : p - 136 + 136 = p := by
  exact BitVec.sub_add_cancel _ _

theorem resume_sp (p : Addr) : p - 136 - 128 + 8 + 256 = p := by
  simp only [BitVec.sub_eq_add_neg, BitVec.add_assoc]
  exact BitVec.add_zero p

end X86Dispatcher

namespace X86Dispatcher
open Isa X86_64
set_option maxRecDepth 8192
set_option maxHeartbeats 16000000

theorem helpers :
    scan tls_addressCode 4 = [(9,.tls 0),(7,.rip 3 0 0 true),(1,.ret 0)] ∧
    scan fast_overrideCode 3 = [(4,.nop),(1,.ret 0)] := by decide +kernel

theorem tls_result (s : State) (slot : Addr) :
    let a := execute s (.tls 0) 0
    let b := execute a (.rip 3 0 0 true) slot
    let r := execute b (.ret 0) 0
    r.gpr 0 = read s.mem s.fs_base 8 + read s.mem slot 8 ∧
      r.rip = read s.mem (s.gpr 4) 8 ∧ r.gpr 4 = s.gpr 4 + 8 := by
  simp [execute,put]
  have ones (x : Addr) : x &&& 18446744073709551615#64 = x := BitVec.and_allOnes
  rw [ones, ones]

theorem override_exit (s : State) (fast : Bool) :
    let a := if fast then s else execute s (.adjust 136) 0
    let r := execute a (.ret 0) 0
    r.rip = read s.mem (s.gpr 4 + (if fast then 0 else 136)) 8 ∧
    r.gpr 4 = s.gpr 4 + (if fast then 0 else 136) + 8 ∧ r.gpr 0 = s.gpr 0 := by
  cases fast <;> simp [execute,put]

def quick (leave intOnly : Bool) :=
  if leave then (if intOnly then int_returnCode else fast_returnCode)
  else (if intOnly then int_entryCode else fast_entryCode)

def runOp (leave intOnly replace pending : Bool) (s : CallFrame.State) : Op → CallFrame.State
  | .nop => s
  | .imm d n => {s with g := CallFrame.set s.g d.val (if n == 0 then .zero else .unknown)}
  | .adjust n => {s with sp := (s.sp + n.toInt).toNat}
  | .push r => CallFrame.access {s with sp := s.sp-8} false false r.val (s.sp-8)
  | .pop r => CallFrame.access {s with sp := s.sp+8} true false r.val s.sp
  | .mov d r => {s with g := CallFrame.set s.g d.val (if r.val == 4 then .frame s.sp else s.g r.val)}
  | .movaps load r off =>
    let p := s.sp + off.toNat
    CallFrame.access {s with valid := s.valid && p%16 == 0 && !intOnly} load true r.val p
  | .jump true false _ => CallFrame.dispatch s false leave intOnly replace pending
  | .jump11 => {s with pc := s.g 11}
  | _ => {s with valid := false}

theorem quick_preservation (leave intOnly replace pending : Bool)
    (legal : (leave && (replace || pending)) = false) (allowed : (pending && replace) = false) :
    let code := quick leave intOnly
    let ops := scan code 64
    (ops.map Prod.fst).sum = code.length ∧
      CallFrame.preserved ((ops.map Prod.snd).foldl (runOp leave intOnly replace pending)
        (CallFrame.initial false leave)) false leave intOnly replace pending = true := by
  cases leave <;> cases intOnly <;> cases replace <;> cases pending <;> first | contradiction | decide +kernel

def intStep (call : State → State) (s : State) (op : Op) :=
  match op with
  | .jump true false _ => call s
  | _ => execute s op 0

theorem int_vectors (call : State → State) (integer : ∀ s, (call s).xmm = s.xmm)
    (s : State) (leave : Bool) :
    (((scan (quick leave true) 64).map Prod.snd).foldl (intStep call) s).xmm = s.xmm := by
  cases leave
  · exact integer _
  · exact integer _
end X86Dispatcher

namespace X86Dispatcher
open Isa X86_64
set_option maxHeartbeats 16000000
set_option maxRecDepth 8192

-- The destination at rbp-8 is loaded at [rsp-128] or by ret 256.
-- Dispatch may replace only saved RAX (the fourteenth stacked GPR).
def fullStep (replace resume : Bool) (f : Frame) : Op → Frame
  | .jump true _ _ =>
    {f with live := fun c => if c = .g 0 then (if resume then .caller else .destination) else .other
            stack := if replace then CallFrame.store f.stack (512-f.depth+104) 8 .replacement else f.stack}
  | .original => changeReg f (.g 0) .fallback
  | .destination => {f with stack := CallFrame.store f.stack (512-f.depth-8) 8 (f.live (.g 0))}
  | .transfer => {f with pc := CallFrame.readAs .other f.stack (512-f.depth-128) 8}
  | .ret n => {f with pc := CallFrame.readAs .other f.stack (512-f.depth) 8,
                      depth := f.depth - (8+n.toNat)}
  | op => trace f op

theorem full_transfer (busy fx resume replace : Bool)
    (valid : (busy && resume) = false) (entryOnly : (replace && (busy || resume)) = false) :
    let f := (route busy fx resume).foldl (fullStep replace resume) {}
    f.pc = (if busy then .fallback else if resume then .caller else .destination) ∧
    f.depth = (if resume then 0 else 136) ∧
    f.live (.g 0) = (if replace then .replacement else .g 0) ∧
    restored (changeReg f (.g 0) (.g 0)) = true := by
  cases busy <;> cases fx <;> cases resume <;> cases replace <;>
    first | contradiction | decide +kernel
end X86Dispatcher

namespace X86Dispatcher
open Isa X86_64

-- The interpreter treats both extended-save encodings as a single region.
-- The callback can change all memory outside the saved slice.
theorem extended_roundtrip (s t : State) (next : Addr)
    (base : t.gpr 12 = s.gpr 12)
    (frame : ∀ i : Nat, i < 2688 → t.mem (s.gpr 12 + BitVec.ofNat 64 i) =
      (execute s (.save false) next).mem (s.gpr 12 + BitVec.ofNat 64 i)) :
    (execute t (.save true) next).xsave_state = s.xsave_state := by
  change read t.mem (t.gpr 12) 2688 = s.xsave_state
  rw [base]
  exact saved_slice s.mem t.mem (s.gpr 12) 2688 s.xsave_state (by decide) frame

end X86Dispatcher

namespace X86Dispatcher
open Isa X86_64

def imageAt (s : State) (code : List Byte) :=
  ∀ i : Nat, i < code.length → s.mem (s.rip + BitVec.ofNat 64 i) = code[i]?.getD 0

private def windowAt (s : State) (off : Nat) : Bytes :=
  fun i => s.mem (s.rip + BitVec.ofNat 64 off + BitVec.ofNat 64 i)

private theorem at_offset (s : State) (code : List Byte) (h : imageAt s code)
    (off i : Nat) (fits : off + i < code.length) :
    windowAt s off i = code[off+i]?.getD 0 := by
  unfold windowAt
  rw [BitVec.add_assoc,← BitVec.ofNat_add,h _ fits]

theorem override_steps (s : State) (fast : Bool)
    (ready : s.fault = false) (running : s.halted = false)
    (image : imageAt s (if fast then fast_overrideCode else overrideCode)) :
    let t := steps s (if fast then 2 else 3)
    let sp := s.gpr 4 + (if fast then 0 else 136)
    t.rip = read s.mem sp 8 ∧ t.gpr 4 = sp + 8 ∧ t.gpr 0 = s.gpr 0 ∧
    t.mem = s.mem ∧ t.rflags = s.rflags ∧ t.xsave_state = s.xsave_state ∧ t.fault = false := by
  have b := at_offset s _ image
  have head : decode (windowAt s 0) = (4,.nop) := by
    cases fast <;>
      simp [decode,b 0 0 (by decide),b 0 1 (by decide),b 0 2 (by decide),b 0 3 (by decide),
        overrideCode,fast_overrideCode]
  unfold windowAt at head
  rw [show s.rip + BitVec.ofNat 64 0 = s.rip from BitVec.add_zero _] at head
  cases fast
  · have adjust : decode (windowAt s 4) = (8,.adjust 136) := by
      simp [decode,dword,b 4 0 (by decide),b 4 1 (by decide),b 4 2 (by decide),
        b 4 3 (by decide),b 4 4 (by decide),b 4 5 (by decide),b 4 6 (by decide),
        b 4 7 (by decide),overrideCode]
    have ret : decode (windowAt s 12) = (1,.ret 0) := by
      simp [decode,b 12 0 (by decide),overrideCode]
    unfold windowAt at adjust ret
    erw [steps,step,head]
    simp only [ready,running,Bool.or_self,Bool.false_eq_true,ite_false,execute]
    erw [steps,step,adjust]
    simp only [Bool.or_self,Bool.false_eq_true,ite_false,execute,put,BitVec.add_assoc]
    erw [steps,step,ret]
    simp [steps,execute,put,BitVec.add_assoc]
  · have ret : decode (windowAt s 4) = (1,.ret 0) := by
      simp [decode,b 4 0 (by decide),fast_overrideCode]
    unfold windowAt at ret
    erw [steps,step,head]
    simp only [ready,running,Bool.or_self,Bool.false_eq_true,ite_false,execute]
    erw [steps,step,ret]
    simp [steps,execute,put]
end X86Dispatcher

namespace X86Dispatcher
open Isa X86_64

-- A trace records the length and opcode decoded at the current PC. Displacements
-- in the external call are left to the linker, so split at its instruction.
def fetched (s : State) : List (Nat × Op) → Prop
  | [] => True
  | i :: rest =>
    let b := fun j => s.mem (s.rip + BitVec.ofNat 64 j)
    decode b = i ∧ fetched (step s b) rest

def integerOps : List Op :=
  [.nop,.jump11,.adjust (-8),.adjust 8,.imm 11 0,.mov 7 11,.mov 6 4,.mov 11 0,
   .push 10,.push 0,.push 9,.push 8,.push 1,.push 2,.push 6,.push 7,
   .pop 10,.pop 0,.pop 9,.pop 8,.pop 1,.pop 2,.pop 6,.pop 7]

def deltaSP : Op → Addr
  | .push _ => -8
  | .pop _ => 8
  | .adjust n => n
  | _ => 0

set_option maxHeartbeats 16000000
set_option maxRecDepth 8192

private def Effect (s : State) (op : Op) (next : Addr) : Prop :=
    let t := execute s op next
    t.gpr 4 = s.gpr 4 + deltaSP op ∧ t.xsave_state = s.xsave_state ∧
    t.fault = s.fault ∧ t.halted = s.halted

private theorem integer_effect (s : State) (op : Op) (next : Addr)
    (allowed : integerOps.contains op) : Effect s op next := by
  have h : op ∈ integerOps := by simpa using allowed
  simp only [integerOps,List.mem_cons,List.not_mem_nil,or_false] at h
  rcases h with rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl <;>
    simp [Effect,execute,put,push,deltaSP,BitVec.sub_eq_add_neg]

theorem integer_steps (s : State) (code : List (Nat × Op))
    (ready : s.fault = false) (running : s.halted = false)
    (load : fetched s code) (ok : (code.map Prod.snd).all integerOps.contains) :
    let t := steps s code.length
    t.gpr 4 = s.gpr 4 + ((code.map Prod.snd).map deltaSP).sum ∧
    t.xsave_state = s.xsave_state ∧ t.fault = false ∧ t.halted = false := by
  induction code generalizing s with
  | nil => simp [steps,ready,running]
  | cons pair code ih =>
    obtain ⟨n,op⟩ := pair
    obtain ⟨dec,rest⟩ := load
    simp only [List.map_cons,List.all_cons,Bool.and_eq_true] at ok
    have head := integer_effect s op (s.rip + BitVec.ofNat 64 n) ok.1
    unfold Effect at head
    simp only [step,dec,ready,running,Bool.or_self,Bool.false_eq_true,ite_false] at rest
    have tail := ih _ (head.2.2.1.trans ready) (head.2.2.2.trans running) rest ok.2
    simp only [List.length_cons,steps,step,dec,ready,running,Bool.or_self,Bool.false_eq_true,
      ite_false,List.map_cons,List.sum_cons,tail.1,tail.2.1,tail.2.2.1,tail.2.2.2,head.1,
      head.2.1,BitVec.add_assoc,and_self]

def intCall (leave : Bool) : Nat := if leave then 6 else 12

theorem integer_halves (s t : State) (leave : Bool)
    (ready : s.fault = false) (running : s.halted = false)
    (returned : t.fault = false) (live : t.halted = false)
    (aligned : s.gpr 4 &&& 15 = if leave then 0 else 8)
    (pre : fetched s ((scan (quick leave true) 64).take (intCall leave)))
    (post : fetched t ((scan (quick leave true) 64).drop (intCall leave + 1))) :
    let a := steps s (intCall leave)
    let b := steps t (if leave then 4 else 11)
    a.gpr 4 &&& 15 = 0 ∧ a.xsave_state = s.xsave_state ∧
    b.xsave_state = t.xsave_state ∧ b.gpr 4 = t.gpr 4 + (if leave then 16 else 72) ∧
    (scan (quick leave true) 64)[intCall leave]? = some (5,.jump true false 0) := by
  have before := integer_steps s _ ready running pre (by cases leave <;> decide +kernel)
  have after := integer_steps t _ returned live post (by cases leave <;> decide +kernel)
  have facts :
      let ops := scan (quick leave true) 64
      let a := ops.take (intCall leave)
      let b := ops.drop (intCall leave + 1)
      a.length = intCall leave ∧ b.length = (if leave then 4 else 11) ∧
      ((a.map Prod.snd).map deltaSP).sum = -(if leave then 16 else 72) ∧
      ((b.map Prod.snd).map deltaSP).sum = (if leave then 16 else 72) ∧
      ops[intCall leave]? = some (5,.jump true false 0) := by
    cases leave <;> decide +kernel
  obtain ⟨la,lb,da,db,call⟩ := facts
  rw [la,da] at before
  rw [lb,db] at after
  refine ⟨?_,before.2.1,after.2.1,after.1,call⟩
  rw [before.1]
  have a := CallFrame.aligned (s.gpr 4) false leave true (by simpa using aligned)
  simpa [BitVec.sub_eq_add_neg] using a
end X86Dispatcher

namespace X86Dispatcher
open Isa X86_64

theorem fast_frame_pointer (s : State) :
    decode (fun i => (bridgeCode[i+7]?).getD 0) = (3,.mov 1 5) ∧
    (execute s (.mov 1 5) 0).gpr 1 = s.gpr 5 := by
  constructor
  · decide +kernel
  · simp [execute,put]
end X86Dispatcher

namespace X86Dispatcher
open Isa X86_64
set_option maxHeartbeats 16000000
set_option maxRecDepth 8192

-- Decode and verify every remaining Linux edge assembly stub so zero bytes in .text go unproved.
theorem edge_stubs_decoded :
    scan plain_returnCode 2 = [(4, .nop)] ∧
    scan plain_fast_returnCode 2 = [(4, .nop)] ∧
    scan plain_int_returnCode 2 = [(4, .nop)] ∧
    scan tls_addressCode 4 = [(9, .tls 0), (7, .rip 3 0 0 true), (1, .ret 0)] ∧
    scan bridgeCode 8 =
      [(4, .arith true 4 8), (3, .mov 2 15), (3, .mov 1 5), (5, .jump true false 0),
       (3, .mov 15 2), (4, .arith false 4 8), (1, .ret 0)] ∧
    return_offsetCode.length = 29 ∧
    return_offsetCode.take 5 = [0xb8, 0x04, 0x00, 0x00, 0x00] ∧
    return_offsetCode.getLast? = some 0xc3 := by
  decide +kernel

-- Operational check on ih_bridge: sub rsp,8 / add rsp,8 balance and r15/rbp forwarding.
theorem bridge_frame_balance (s : State) :
    let a := execute s (.arith true 4 8) 0
    let b := execute (execute a (.mov 2 15) 0) (.mov 1 5) 0
    let c := execute (execute b (.mov 15 2) 0) (.arith false 4 8) 0
    b.gpr 2 = s.gpr 15 ∧ b.gpr 1 = s.gpr 5 ∧ a.gpr 4 = s.gpr 4 - 8 ∧ c.gpr 4 = s.gpr 4 := by
  simp [execute, put, BitVec.sub_eq_add_neg, BitVec.add_assoc]

-- Exact Mach-O __text decomposition for x86_64-apple-darwin: every non-TLS stub
-- is byte-identical to its verified Linux counterpart, and _ih_entry matches Linux
-- entryCode identically except for the 16-byte aligned Mach-O TLV call.
def darwinTlsCode : List (BitVec 8) := darwinCode.take 9
def darwinEntryCode : List (BitVec 8) := (darwinCode.drop 45).take 236

-- Verify every IH_STACK_FRAME x86_64 stub: standard 16-byte CFA/FP/RA frame, zero r15 carrier
-- dependence, exact 4-byte NOP+ENDBR64 prefix, and exact SP balance across all 3 ABI modes.
theorem stack_frame_stubs_decoded :
    scan stack_returnCode 8 =
      [(4, .nop), (4, .nop), (1, .pop 5), (5, .adjust (-128)),
       (2, .push 11), (7, .imm 11 1), (5, .jump false false 0)] ∧
    ((scan stack_returnCode 8).map Prod.fst).sum = stack_returnCode.length ∧
    scan stack_fast_returnCode 24 =
      [(4, .nop), (4, .nop), (1, .pop 5), (5, .adjust (-8)), (1, .push 2), (1, .push 0),
       (7, .imm 11 1), (3, .mov 7 11), (3, .mov 6 4), (5, .adjust (-32)),
       (4, .movaps false 0 0), (5, .movaps false 1 16), (5, .jump true false 0),
       (4, .movaps true 0 0), (5, .movaps true 1 16), (5, .adjust 32),
       (1, .pop 0), (1, .pop 2), (5, .adjust 8), (1, .ret 0)] ∧
    ((scan stack_fast_returnCode 24).map Prod.fst).sum = stack_fast_returnCode.length ∧
    scan stack_int_returnCode 16 =
      [(4, .nop), (4, .nop), (1, .pop 5), (5, .adjust (-8)), (1, .push 2), (1, .push 0),
       (7, .imm 11 1), (3, .mov 7 11), (3, .mov 6 4), (5, .jump true false 0),
       (1, .pop 0), (1, .pop 2), (5, .adjust 8), (1, .ret 0)] ∧
    ((scan stack_int_returnCode 16).map Prod.fst).sum = stack_int_returnCode.length ∧
    stack_enterCode.length = 17 ∧
    scan (stack_enterCode.take 9) 4 = [(4, .nop), (5, .adjust (-16))] ∧
    stack_enterCode.drop 9 = [0x3e, 0xff, 0xa4, 0x24, 0x80, 0x00, 0x00, 0x00] ∧
    stack_fast_enterCode.length = 40 ∧
    stack_int_enterCode.length = 40 ∧
    scan (stack_fast_enterCode.take 11) 4 = [(4, .nop), (7, .rip 0x8d 11 (-77) true)] ∧
    scan (stack_int_enterCode.take 11) 4 = [(4, .nop), (7, .rip 0x8d 11 (-49) true)] ∧
    stack_fast_enterCode.drop 11 = stack_int_enterCode.drop 11 ∧
    scan (stack_fast_enterCode.drop 31) 4 = [(5, .adjust (-16)), (4, .jump11)] ∧
    stackUnwindRow = [7, 16, 16, 6, 16, 8, 4] ∧
    darwinStackUnwindRow = stackUnwindRow := by
  decide +kernel

def darwinStackFastEnterCode : List (BitVec 8) := (darwinCode.drop 694).take 40
def darwinStackIntEnterCode : List (BitVec 8) := (darwinCode.drop 776).take 40

theorem darwin_structure :
    darwinCode =
      darwinTlsCode ++ returnCode ++ overrideCode ++ darwinEntryCode ++
      fast_overrideCode ++ fast_entryCode ++ fast_returnCode ++
      int_entryCode ++ int_returnCode ++
      stack_returnCode ++ stack_enterCode ++
      stack_fast_returnCode ++ darwinStackFastEnterCode ++
      stack_int_returnCode ++ darwinStackIntEnterCode ++ bridgeCode ∧
    darwinTlsCode = [0x48, 0x8b, 0x3d, 0x00, 0x00, 0x00, 0x00, 0xff, 0x27] ∧
    darwinEntryCode.take 32 = entryCode.take 32 ∧
    (darwinEntryCode.drop 32).take 15 =
      [0x48, 0x83, 0xe4, 0xf0, 0xe8, 0x00, 0x00, 0x00, 0x00, 0x49, 0x89, 0xc4, 0x4d, 0x89, 0xeb] ∧
    darwinEntryCode.drop 47 = entryCode.drop 48 ∧
    darwinStackFastEnterCode.take 7 = stack_fast_enterCode.take 7 ∧
    (darwinStackFastEnterCode.drop 7).take 4 = [0x04, 0x00, 0x00, 0x00] ∧
    darwinStackFastEnterCode.drop 11 = stack_fast_enterCode.drop 11 ∧
    darwinStackIntEnterCode.take 7 = stack_int_enterCode.take 7 ∧
    (darwinStackIntEnterCode.drop 7).take 4 = [0x04, 0x00, 0x00, 0x00] ∧
    darwinStackIntEnterCode.drop 11 = stack_int_enterCode.drop 11 ∧
    darwinUnwindRow = unwindRow ∧
    darwinStackUnwindRow = stackUnwindRow ∧
    darwinCompactUnwindMode = 0x04000000 := by
  decide +kernel

end X86Dispatcher
