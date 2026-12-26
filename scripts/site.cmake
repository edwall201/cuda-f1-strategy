# Puts the page without a server together, from the programs that Emscripten made: files that any web server can hand out.
#   cmake -DPROGRAMS=build-web -DOUT=build-web/site [-DALL_RACES=ON] -P scripts/site.cmake
set(root ${CMAKE_CURRENT_LIST_DIR}/..)
file(REMOVE_RECURSE ${OUT})
file(COPY ${PROGRAMS}/f1_web.js ${PROGRAMS}/f1_web.wasm ${root}/web/here.js ${root}/web/worker.js
  ${root}/web/gpu.js DESTINATION ${OUT})

# The page is the same. But its questions go to a worker, it says itself what f1_server says in a header, and there is one more
# footnote.
file(READ ${root}/web/index.html page)
set(first "<meta charset=\"utf-8\">")
set(last "  </footer>")
foreach(line ${first} ${last})
  string(FIND "${page}" "${line}" at)
  if(at EQUAL -1)
    message(FATAL_ERROR "web/index.html has no line ${line}")
  endif()
endforeach()
string(REPLACE "${last}" "    <p>All of this runs in your browser, and nothing that you do here leaves it. The \
<a style=\"color: inherit\" href=\"https://github.com/edwall201/cuda-f1-strategy\">source code</a> has faster engines for \
NVIDIA GPUs, and says how well the forecasts fit real races.</p>
${last}" page "${page}")
string(REPLACE "${first}" "${first}
<meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; script-src 'self' 'unsafe-inline'; \
style-src 'unsafe-inline'; img-src data:; connect-src 'self'; worker-src 'self'; base-uri 'none'; form-action 'none'\">
<script src=\"here.js\"></script>" page "${page}")
file(WRITE ${OUT}/index.html "${page}")

# The races. The files with every lap are not ours to redistribute, so they are only there if somebody asks for them, and then
# come first. The list has the lines that say what there is.
if(ALL_RACES)
  file(GLOB races ${root}/races/laps/*.txt)
endif()
file(GLOB others ${root}/races/*.txt)
foreach(race ${races} ${others})
  get_filename_component(name ${race} NAME)
  if(NOT EXISTS ${OUT}/races/${name})
    file(COPY ${race} DESTINATION ${OUT}/races)
    file(STRINGS ${race} lines REGEX "^(race|title|date|laps|lap) " ENCODING UTF-8)  # or São Paulo ends after the S
    list(JOIN lines "\n" lines)
    file(APPEND ${OUT}/races/list.txt "${lines}\n")
  endif()
endforeach()
