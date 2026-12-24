Pit now, or later? An F1 strategy simulator
===========================================

Open start.cmd. It starts the server in a window of its own and opens the page, http://127.0.0.1:8017, in your browser.
Close that window when you are done. Only this computer can reach the page.

With an NVIDIA GPU, RTX 20 series or later, with a driver from 2023 or later, the answers come at once. Without one, the
CPU does the work, and they take some seconds.

On the command line, in this folder:

    f1_strategy --lap 17 --car NOR          when should NOR stop, after lap 17 of Spain 2024?
    f1_strategy --lap 17 --car NOR --sc     and if a safety car comes out now?
    f1_bench                                how fast is each engine on this computer? Takes half a minute

Windows may warn that it does not know the publisher: the programs are not signed.

How it works, how it was checked, and the source code: https://github.com/edwall201/cuda-f1-strategy

This is an unofficial project, not associated with Formula 1. The race was fitted to timing data of OpenF1
(openf1.org) and Jolpica (github.com/jolpica/jolpica-f1, CC BY-NC-SA 4.0). The programs contain cpp-httplib (its license
is in the folder licenses) and the CUDA runtime of NVIDIA, and the libraries next to them are the Visual C++ runtime of
Microsoft.
