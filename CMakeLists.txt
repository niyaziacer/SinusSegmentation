cmake_minimum_required(VERSION 3.16.3...3.19.7 FATAL_ERROR)

project(SinusSegmentation)

set(EXTENSION_HOMEPAGE "https://github.com/niyaziacer/SinusSegmentation")
set(EXTENSION_CATEGORY "Segmentation")
set(EXTENSION_CONTRIBUTORS "Niyazi Acer")
set(EXTENSION_DESCRIPTION "Seed-free segmentation and volumetry of the paranasal sinuses (maxillary, frontal, sphenoid, ethmoid; right/left) on CT.")
set(EXTENSION_ICONURL "https://raw.githubusercontent.com/niyaziacer/SinusSegmentation/master/SinusSegmentation.png")
set(EXTENSION_SCREENSHOTURLS "https://raw.githubusercontent.com/niyaziacer/SinusSegmentation/master/docs/case_A.png")
set(EXTENSION_DEPENDS "NA")

find_package(Slicer REQUIRED)
include(${Slicer_USE_FILE})

add_subdirectory(SinusSegmentation)

include(${Slicer_EXTENSION_GENERATE_CONFIG})
include(${Slicer_EXTENSION_CPACK})
