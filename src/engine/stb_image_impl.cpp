// Single translation unit for the stb_image implementation. Windows uses the WIC system
// codec instead, so CMake excludes this file from Windows builds.

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_ONLY_GIF
#define STBI_ONLY_BMP
#define STBI_ONLY_TGA
#define STBI_ONLY_PNM
#define STBI_FAILURE_USERMSG
#include "third_party/stb_image.h"
