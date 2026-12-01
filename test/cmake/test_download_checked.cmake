# Regression test for xsimd_download_checked, run with cmake -P. The endpoints
# are local file:// URLs, so no network is needed: the primary endpoint fails and
# the fallback must recover, and failure of every endpoint must fail.
if(NOT DEFINED TEST_TMP_DIR OR TEST_TMP_DIR STREQUAL "")
    message(FATAL_ERROR "TEST_TMP_DIR must name a writable scratch directory")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/download_checked.cmake")

# Percent-encode PATH so a scratch path with space, %, # or ? yields a valid
# file:// URL. '%' first, or the escapes below get re-encoded.
function(xsimd_file_url path out_var)
    string(REPLACE "%" "%25" encoded "${path}")
    string(REPLACE " " "%20" encoded "${encoded}")
    string(REPLACE "#" "%23" encoded "${encoded}")
    string(REPLACE "?" "%3F" encoded "${encoded}")
    # a Windows drive-letter path needs file:///C:/... with three slashes
    if(encoded MATCHES "^[A-Za-z]:[/\\\\]")
        set(encoded "/${encoded}")
    endif()
    set(${out_var} "file://${encoded}" PARENT_SCOPE)
endfunction()

string(RANDOM LENGTH 8 run_id)
# the name holds URL-unsafe characters so the URL encoding runs in every test
set(tmp "${TEST_TMP_DIR}/download checked %dir #1-${run_id}")
file(REMOVE_RECURSE "${tmp}")
file(MAKE_DIRECTORY "${tmp}")
set(good "${tmp}/good.h")
file(WRITE "${good}" "// fake doctest.h\n")
file(SHA256 "${good}" good_hash)
xsimd_file_url("${good}" good_url)
xsimd_file_url("${tmp}/missing.h" missing_url)
set(wrong_hash "0000000000000000000000000000000000000000000000000000000000000000")

# the primary endpoint fails, the fallback must recover
set(urls "${missing_url};${good_url}")
set(hashes "${wrong_hash};${good_hash}")
xsimd_download_checked("${tmp}/dest.h" urls hashes ok)
if(NOT ok)
    message(FATAL_ERROR "the fallback did not recover from the primary failure")
endif()
file(READ "${tmp}/dest.h" downloaded)
if(NOT downloaded STREQUAL "// fake doctest.h\n")
    message(FATAL_ERROR "unexpected downloaded content: ${downloaded}")
endif()

# no working endpoint must fail
set(urls "${missing_url};${missing_url}")
set(hashes "${good_hash};${good_hash}")
xsimd_download_checked("${tmp}/dest2.h" urls hashes ok)
if(ok)
    message(FATAL_ERROR "download reported success with no working endpoint")
endif()
if(EXISTS "${tmp}/dest2.h")
    message(FATAL_ERROR "a failed download left ${tmp}/dest2.h behind")
endif()

# a hash mismatch is a failed attempt, not a success
set(urls "${good_url}")
set(hashes "${wrong_hash}")
xsimd_download_checked("${tmp}/dest3.h" urls hashes ok)
if(ok)
    message(FATAL_ERROR "a hash mismatch reported success")
endif()
if(EXISTS "${tmp}/dest3.h")
    message(FATAL_ERROR "a hash mismatch left ${tmp}/dest3.h behind")
endif()

# a failure removes only the temp file and never touches an existing header
file(WRITE "${tmp}/dest4.h" "// old\n")
set(urls "${missing_url}")
set(hashes "${good_hash}")
xsimd_download_checked("${tmp}/dest4.h" urls hashes ok)
if(ok)
    message(FATAL_ERROR "download reported success with no working endpoint")
endif()
file(READ "${tmp}/dest4.h" kept)
if(NOT kept STREQUAL "// old\n")
    message(FATAL_ERROR "a failed download replaced ${tmp}/dest4.h")
endif()
file(GLOB temps "${tmp}/*.tmp")
if(temps)
    message(FATAL_ERROR "a failed download left temp files: ${temps}")
endif()

file(REMOVE_RECURSE "${tmp}")
message(STATUS "download_checked tests passed")
