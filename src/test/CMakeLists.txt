# In-process unit / integral / force tests. Not installed.
foreach(t basictests chkcompare integraltest cdforcetest forcetest aim_wfx_test aim_h5_test aim_direct_test)
  add_executable(${t} ${t}.cpp)
  set_target_properties(${t} PROPERTIES OUTPUT_NAME "${t}${SUFFIX}")
  target_link_libraries(${t} liberkale_emd liberkale)
endforeach()
