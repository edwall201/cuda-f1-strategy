@echo off
rem Starts the server in this window and opens the page in the browser. Close the window to stop it.
"%~dp0f1_server.exe" --open
if errorlevel 1 pause
