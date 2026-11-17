# The one reader of the canonical .f file lists (a unit's membership and
# compile order). Including this file sets RTL_ROOT, the rtl/ directory, in
# the including scope; every CMake file that reads a list includes it.
get_filename_component(RTL_ROOT "${CMAKE_CURRENT_LIST_DIR}" DIRECTORY)

# rtl_read_filelist(<out-var> <list.f>): the list's entries as absolute paths,
# in order. A relative <list.f>, and every entry, resolve against RTL_ROOT.
function(rtl_read_filelist out_var flist)
    if(NOT IS_ABSOLUTE "${flist}")
        set(flist "${RTL_ROOT}/${flist}")
    endif()
    # ENCODING UTF-8: without it file(STRINGS) splits lines at non-ASCII
    # bytes, turning comment tails into phantom file names.
    file(STRINGS "${flist}" _lines ENCODING UTF-8)
    set(_files "")
    foreach(_line IN LISTS _lines)
        string(STRIP "${_line}" _line)
        if(_line STREQUAL "" OR _line MATCHES "^#")
            continue()
        endif()
        list(APPEND _files "${RTL_ROOT}/${_line}")
    endforeach()
    set(${out_var} "${_files}" PARENT_SCOPE)
endfunction()
