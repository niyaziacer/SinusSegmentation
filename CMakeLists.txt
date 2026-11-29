cmake_minimum_required(VERSION 3.16.3...3.19.7 FATAL_ERROR)

project(ParanasalSinusSegmentation)

set(EXTENSION_HOMEPAGE "https://github.com/niyaziacer/SlicerParanasalSinusSegmentation")
set(EXTENSION_CATEGORY "Segmentation")
set(EXTENSION_CONTRIBUTORS "Niyazi Acer")
set(EXTENSION_DESCRIPTION "Automatic, seed-free segmentation and volumetry of the paranasal sinuses (maxillary, frontal, sphenoid, ethmoid; right and left) on CT, with per-sinus volume and surface area.")
set(EXTENSION_ICONURL "https://raw.githubusercontent.com/niyaziacer/SlicerParanasalSinusSegmentation/master/ParanasalSinusSegmentation.png")
set(EXTENSION_SCREENSHOTURLS "https://raw.githubusercontent.com/niyaziacer/SlicerParanasalSinusSegmentation/master/docs/slicer_screenshot.png https://raw.githubusercontent.com/niyaziacer/SlicerParanasalSinusSegmentation/master/docs/case_A.png")
set(EXTENSION_DEPENDS "NA")

find_package(Slicer REQUIRED)
include(${Slicer_USE_FILE})

add_subdirectory(ParanasalSinusSegmentation)

include(${Slicer_EXTENSION_GENERATE_CONFIG})
include(${Slicer_EXTENSION_CPACK})
