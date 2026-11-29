set(MODULE_NAME ParanasalSinusSegmentation)

set(MODULE_PYTHON_SCRIPTS
  ${MODULE_NAME}.py
  sinus_core/__init__.py
  sinus_core/anatomy.py
  sinus_core/auto_segment.py
  sinus_core/phantom.py
  )

set(MODULE_PYTHON_RESOURCES
  Resources/Icons/${MODULE_NAME}.png
  )

slicerMacroBuildScriptedModule(
  NAME ${MODULE_NAME}
  SCRIPTS ${MODULE_PYTHON_SCRIPTS}
  RESOURCES ${MODULE_PYTHON_RESOURCES}
  WITH_GENERIC_TESTS
  )
