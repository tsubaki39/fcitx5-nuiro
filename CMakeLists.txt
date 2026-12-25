cmake_minimum_required(VERSION 3.22)
project(fcitx5-nuiro VERSION 2.0.3 LANGUAGES CXX)

include(GNUInstallDirs)
include(CTest)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)
add_compile_options(-Wall -Wextra -Wpedantic)

find_package(Fcitx5Core 5.1.13 REQUIRED)
find_package(Fcitx5ModuleEmoji REQUIRED)
find_package(Fcitx5ModuleQuickPhrase REQUIRED)
find_package(Fcitx5ModuleSpell REQUIRED)
find_package(ggml CONFIG REQUIRED)
find_package(Gettext REQUIRED)

add_library(
    nuiro-core
    STATIC
    src/core/catalog.cpp
    src/core/decoder.cpp
    src/core/latin.cpp
    src/core/lattice.cpp
    src/core/lexicon.cpp
    src/core/model.cpp
)
set_target_properties(nuiro-core PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(nuiro-core PUBLIC src/core)
target_link_libraries(nuiro-core PRIVATE ggml::ggml)
if(GGML_BACKEND_DIR)
    target_compile_definitions(nuiro-core PRIVATE NUIRO_BACKEND_DIR="${GGML_BACKEND_DIR}")
endif()

add_executable(nuiro-dict tools/dict.cpp)
target_include_directories(nuiro-dict PRIVATE src/core)

add_fcitx5_addon(nuiro
    src/fcitx/engine.cpp
    src/fcitx/history.cpp
    src/fcitx/keys.cpp
)
target_link_libraries(
    nuiro
    PRIVATE
        nuiro-core
        Fcitx5::Core
        Fcitx5::Config
        Fcitx5::Module::Emoji
        Fcitx5::Module::QuickPhrase
        Fcitx5::Module::Spell
)
target_compile_definitions(
    nuiro
    PRIVATE FCITX_GETTEXT_DOMAIN="fcitx5-nuiro" NUIRO_LOCALEDIR="${FCITX_INSTALL_LOCALEDIR}"
)
target_link_options(nuiro PRIVATE -Wl,-z,defs)

configure_file(data/nuiro-addon.conf.in addon/nuiro.conf @ONLY)
configure_file(data/nuiro.conf inputmethod/nuiro.conf COPYONLY)

install(TARGETS nuiro DESTINATION "${FCITX_INSTALL_ADDONDIR}")
install(
    FILES "${CMAKE_CURRENT_BINARY_DIR}/addon/nuiro.conf"
    DESTINATION "${FCITX_INSTALL_PKGDATADIR}/addon"
)
install(FILES data/nuiro.conf DESTINATION "${FCITX_INSTALL_PKGDATADIR}/inputmethod")
install(
    FILES data/fcitx-nuiro.svg
    DESTINATION "${CMAKE_INSTALL_DATADIR}/icons/hicolor/scalable/apps"
)

if(BUILD_TESTING)
    add_executable(nuiro-unit tests/unit.cpp src/fcitx/history.cpp)
    target_include_directories(nuiro-unit PRIVATE src/fcitx)
    target_link_libraries(nuiro-unit PRIVATE nuiro-core Fcitx5::Core ggml::ggml)

    add_test(NAME dict-help COMMAND nuiro-dict --help)
    foreach(fixture mini extra)
        add_test(
            NAME compile-${fixture}
            COMMAND
                nuiro-dict -o ${fixture}.nuiro
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/${fixture}.dict.yaml"
        )
        set_tests_properties(compile-${fixture} PROPERTIES FIXTURES_SETUP dictionaries)
    endforeach()

    add_test(
        NAME unit
        COMMAND nuiro-unit mini.nuiro extra.nuiro "${CMAKE_CURRENT_BINARY_DIR}/test.history"
    )
    set_tests_properties(unit PROPERTIES FIXTURES_REQUIRED dictionaries)
endif()

add_custom_command(
    OUTPUT fcitx5-nuiro.mo
    COMMAND
        "${GETTEXT_MSGFMT_EXECUTABLE}" -o fcitx5-nuiro.mo "${CMAKE_CURRENT_SOURCE_DIR}/po/zh_CN.po"
    DEPENDS po/zh_CN.po
    VERBATIM
)
add_custom_target(nuiro-translations ALL DEPENDS fcitx5-nuiro.mo)
install(
    FILES "${CMAKE_CURRENT_BINARY_DIR}/fcitx5-nuiro.mo"
    DESTINATION "${FCITX_INSTALL_LOCALEDIR}/zh_CN/LC_MESSAGES"
)
