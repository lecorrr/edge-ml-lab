# ESP-IDF project for the ESP32-S3: the sensors model, its detector and its boot checks.
#   idf.py set-target esp32s3 build flash monitor
# The model files in main/model/ come from `edgeml sensors export` (see the README).
cmake_minimum_required(VERSION 3.16)
include($ENV{IDF_PATH}/tools/cmake/project.cmake)
project(edgeml_sensors)
