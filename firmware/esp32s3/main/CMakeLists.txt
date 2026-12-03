set(common "${CMAKE_CURRENT_LIST_DIR}/../../common")
set(model "${CMAKE_CURRENT_LIST_DIR}/model")
if(NOT EXISTS "${model}/model_config.h")
  message(FATAL_ERROR "No model files in ${model}. Write them with "
                      "`uv run edgeml sensors export --run runs/<run> --out ${model}`.")
endif()

# esp-tflite-micro is added by the component manager from idf_component.yml.
idf_component_register(
  SRCS app_main.cc "${common}/detector.cc" "${common}/replay.cc" "${common}/app.cc"
       "${model}/model_data.cc"
  INCLUDE_DIRS . "${common}" "${model}"
  PRIV_REQUIRES esp_timer)

# The detector mirrors numpy operation by operation; a fused multiply-add rounds differently.
target_compile_options(${COMPONENT_LIB} PRIVATE -ffp-contract=off)
