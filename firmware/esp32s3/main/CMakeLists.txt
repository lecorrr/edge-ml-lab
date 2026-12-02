set(common "${CMAKE_CURRENT_LIST_DIR}/../../common")
set(model "${CMAKE_CURRENT_LIST_DIR}/model")
if(NOT EXISTS "${model}/model_config.h")
  message(FATAL_ERROR "No model files in ${model}. Write them with "
                      "`uv run edgeml sensors export --run runs/<run> --out ${model}`.")
endif()

# esp-tflite-micro comes from idf_component.yml; the component manager adds it to this
# component's requirements.
idf_component_register(
  SRCS app_main.cc "${common}/detector.cc" "${common}/replay.cc" "${common}/app.cc"
       "${model}/model_data.cc"
  INCLUDE_DIRS . "${common}" "${model}"
  PRIV_REQUIRES esp_timer)

# The detector mirrors numpy's arithmetic operation by operation; a fused multiply-add on the
# S3's FPU would round differently, so none are allowed in this component.
target_compile_options(${COMPONENT_LIB} PRIVATE -ffp-contract=off)
