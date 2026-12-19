# Removes compiler_builtins' checked-overflow intrinsics (absv/addv/subv/
# mulv/negv for si/di/ti) from the no_std static archive. Those are the only
# objects referencing __compilerrt_abort_impl; they are unreachable here
# because the crate sets overflow-checks = false and uses exclusively
# checked_*/wrapping_* arithmetic. The remaining compiler_builtins objects
# (memcpy, division helpers) stay available for the final C++ link.
#
# Invoked as: cmake -DAR=/path/to/ar -DLIB=/path/to/lib.a -P this-script

if(NOT DEFINED AR OR NOT DEFINED LIB)
    message(FATAL_ERROR "strip_overflow_intrinsics: AR and LIB are required")
endif()

execute_process(
    COMMAND ${AR} t ${LIB}
    OUTPUT_VARIABLE MEMBERS
    RESULT_VARIABLE RC
)
if(NOT RC EQUAL 0)
    message(FATAL_ERROR "strip_overflow_intrinsics: failed to list ${LIB}")
endif()

set(PATTERN "-(absv|addv|subv|mulv|negv)(si|di|ti)[23]\\.o$")
string(REPLACE "\n" ";" MEMBER_LIST "${MEMBERS}")
foreach(MEMBER ${MEMBER_LIST})
    if(MEMBER MATCHES "${PATTERN}")
        execute_process(COMMAND ${AR} d ${LIB} ${MEMBER} RESULT_VARIABLE RC)
        if(NOT RC EQUAL 0)
            message(FATAL_ERROR "strip_overflow_intrinsics: failed to delete ${MEMBER}")
        endif()
    endif()
endforeach()
