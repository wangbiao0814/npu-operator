cmake_minimum_required(VERSION 3.16)

if(NOT IS_ABSOLUTE "${preprocess_dir}")
  message(FATAL_ERROR "Expected an absolute CANN preprocess build directory")
endif()

# The legacy CANN merge_obj_text.sh links each compiler output in place.
# On retry, Make sees an up-to-date .o even though it is now ET_EXEC.
foreach(core IN ITEMS aic aiv)
  file(GLOB_RECURSE objects "${preprocess_dir}/CMakeFiles/${core}_obj.dir/*.o")
  foreach(object IN LISTS objects)
    file(READ "${object}" elf_ident LIMIT 6 HEX)
    if(elf_ident STREQUAL "7f454c460201") # ELF64, little endian
      file(READ "${object}" elf_type OFFSET 16 LIMIT 2 HEX)
      if(elf_type STREQUAL "0200") # ET_EXEC
        message(STATUS "Recompiling linked CANN preprocess object: ${object}")
        file(REMOVE "${object}")
      endif()
    endif()
  endforeach()
endforeach()
