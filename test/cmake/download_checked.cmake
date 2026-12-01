# Download DEST from the first URL in ${URLS_VAR} whose content matches ${HASHES_VAR}.
# The hashes are parallel to the URLs. Sets ${OUT_VAR} to TRUE on success and to
# FALSE when every URL fails, and sets DOWNLOAD_DOCTEST_ERROR_MESSAGE to the last
# failure message. A hash mismatch is a failed attempt.
function(xsimd_download_checked DEST URLS_VAR HASHES_VAR OUT_VAR)
    set(urls "${${URLS_VAR}}")
    set(hashes "${${HASHES_VAR}}")
    list(LENGTH urls url_count)
    if(url_count EQUAL 0)
        set(DOWNLOAD_DOCTEST_ERROR_MESSAGE "no download URL given" PARENT_SCOPE)
        set(${OUT_VAR} FALSE PARENT_SCOPE)
        return()
    endif()
    math(EXPR url_last "${url_count} - 1")
    set(error_message "no download URL given")
    # a private staging name per call; string(RANDOM) seeds per cmake run, so
    # concurrent configures cannot pick the same name for one DEST
    string(RANDOM LENGTH 12 ALPHABET 0123456789abcdef tmp_id)
    set(tmp_dest "${DEST}.${tmp_id}.tmp")
    foreach(url_index RANGE ${url_last})
        list(GET urls ${url_index} url)
        list(GET hashes ${url_index} expected_hash)
        file(DOWNLOAD "${url}" "${tmp_dest}"
            TIMEOUT 60
            INACTIVITY_TIMEOUT 15
            STATUS download_status)
        list(GET download_status 0 status_code)
        if(status_code EQUAL 0)
            file(SHA256 "${tmp_dest}" actual_hash)
            if(actual_hash STREQUAL expected_hash)
                file(RENAME "${tmp_dest}" "${DEST}")
                set(${OUT_VAR} TRUE PARENT_SCOPE)
                return()
            endif()
            set(error_message "SHA-256 mismatch: expected ${expected_hash}, got ${actual_hash}")
        else()
            list(GET download_status 1 error_message)
        endif()
        message(WARNING "download of ${DEST} from ${url} failed: ${error_message}")
        file(REMOVE "${tmp_dest}")
    endforeach()
    set(DOWNLOAD_DOCTEST_ERROR_MESSAGE "${error_message}" PARENT_SCOPE)
    set(${OUT_VAR} FALSE PARENT_SCOPE)
endfunction()
