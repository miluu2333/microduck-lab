# Drop-in replacement for cmake/third_party_deps/filament.cmake that links
# against the official prebuilt Filament v1.79.0 Windows release instead of
# building Filament from source (which takes ~1h and needs the full source tree).
#
# Set -DMJSTUDIO_FILAMENT_DIR=<path to extracted filament-v1.79.0-windows> to
# override the default location.

if(TARGET filament)
  return()
endif()

set(MJSTUDIO_FILAMENT_DIR
    "D:/资料/MicroDuck/mjstudio-mod/deps/filament"
    CACHE PATH "Extracted filament-v*-windows release")

set(_fil_lib "${MJSTUDIO_FILAMENT_DIR}/lib/x86_64/md")
set(_fil_inc "${MJSTUDIO_FILAMENT_DIR}/include")

if(NOT EXISTS "${_fil_lib}/filament.lib")
  message(FATAL_ERROR "filament.lib not found under ${_fil_lib}")
endif()

set(_mjstudio_filament_libs
    filament
    backend
    bluegl
    bluevk
    filabridge
    filaflat
    ibl
    image
    ktxreader
    utils
    geometry
    camutils
    filameshio
)

foreach(_lib ${_mjstudio_filament_libs})
  if(EXISTS "${_fil_lib}/${_lib}.lib")
    add_library(${_lib} STATIC IMPORTED)
    set_target_properties(${_lib} PROPERTIES
        IMPORTED_LOCATION "${_fil_lib}/${_lib}.lib"
        INTERFACE_INCLUDE_DIRECTORIES "${_fil_inc}")
  endif()
endforeach()

# Header-only helper targets used by MuJoCo sources.
add_library(filament_headers INTERFACE)
target_include_directories(filament_headers INTERFACE "${_fil_inc}")

# Material compiler from the release package.
if(NOT TARGET matc)
  add_executable(matc IMPORTED)
  set_target_properties(matc PROPERTIES
      IMPORTED_LOCATION "${MJSTUDIO_FILAMENT_DIR}/bin/matc.exe")
endif()
