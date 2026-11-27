@echo off
REM Build DroneAudioQt.exe (PySide6) with PyInstaller (run from project folder).
REM Needs: pip install -r requirements_qt.txt
REM Set PYEXE to another python (e.g. .venv_cv\Scripts\python.exe) to bundle ClearVoice.
REM Output: %DRONE_OUT%\DroneAudioQt\DroneAudioQt.exe  (onedir = most failsafe)
REM Excludes were verified safe with a full-workload harness
REM (DSP + torch AI + base ONNX AI + plots) during development.
REM PySide6/QtMultimedia come via PyInstaller hooks.
setlocal
if not defined DRONE_OUT set DRONE_OUT=dist
if not defined PYEXE set PYEXE=python
cd /d "%~dp0"
if exist %DRONE_OUT% rmdir /s /q %DRONE_OUT%
if exist build rmdir /s /q build
del /q DroneAudioQt.spec 2>nul
REM ClearVoice present in this Python? then build the FULL (large) exe with it.
set CVF=
%PYEXE% -c "import clearvoice" >nul 2>nul && set CVF=1
if defined CVF goto cvbuild
%PYEXE% -m PyInstaller --noconfirm --clean --onedir --windowed ^
  --name DroneAudioQt --distpath %DRONE_OUT% ^
  --collect-submodules scipy ^
  --hidden-import einops ^
  --exclude-module cv2 ^
  --exclude-module spacy --exclude-module thinc --exclude-module murmurhash ^
  --exclude-module cymem --exclude-module preshed --exclude-module srsly ^
  --exclude-module transformers --exclude-module tokenizers ^
  --exclude-module tiktoken --exclude-module sentencepiece ^
  --exclude-module pandas --exclude-module pyarrow --exclude-module faiss ^
  --exclude-module datasets --exclude-module dill --exclude-module xxhash ^
  --exclude-module gradio --exclude-module gradio_client ^
  --exclude-module starlette --exclude-module uvicorn --exclude-module fastapi ^
  --exclude-module watchfiles --exclude-module websockets ^
  --exclude-module httptools --exclude-module altair ^
  --exclude-module mcp --exclude-module openai --exclude-module jiter ^
  --exclude-module sqlalchemy --exclude-module asyncpg --exclude-module greenlet ^
  --exclude-module aiohttp --exclude-module yarl --exclude-module multidict ^
  --exclude-module frozenlist --exclude-module propcache --exclude-module aiosignal ^
  --exclude-module redis --exclude-module smart_open --exclude-module blobfile ^
  --exclude-module grpc --exclude-module h2 ^
  --exclude-module protobuf --exclude-module onnx --exclude-module onnxscript ^
  --exclude-module ml_dtypes --exclude-module lxml --exclude-module bs4 ^
  --exclude-module Cryptodome --exclude-module cryptography ^
  --exclude-module coverage --exclude-module mypy --exclude-module pytest_asyncio ^
  --exclude-module tornado --exclude-module jsonschema --exclude-module rpds ^
  --exclude-module referencing --exclude-module rich --exclude-module orjson ^
  --exclude-module regex --exclude-module zstandard ^
  --exclude-module pydantic --exclude-module pydantic_core ^
  --exclude-module annotated_types --exclude-module typer --exclude-module click ^
  --exclude-module sklearn --exclude-module torch.onnx ^
  --exclude-module matplotlib.tests --exclude-module numpy.tests ^
  --exclude-module scipy.tests ^
  drone_app_qt.py
goto copyfiles
:cvbuild
echo Building WITH ClearVoice (big exe, torch+CUDA bundled) ...
%PYEXE% -m PyInstaller --noconfirm --clean --onedir --windowed ^
  --name DroneAudioQt --distpath %DRONE_OUT% ^
  --collect-submodules scipy --collect-all clearvoice ^
  --collect-submodules librosa --hidden-import einops --hidden-import soundfile ^
  --exclude-module matplotlib.tests --exclude-module numpy.tests ^
  --exclude-module scipy.tests ^
  drone_app_qt.py
:copyfiles
REM RE-USE runtime + model live NEXT TO the exe (not frozen into it)
if exist tools\audio_cuda (
  xcopy /e /i /y tools\audio_cuda %DRONE_OUT%\DroneAudioQt\tools\audio_cuda >nul
) else if exist tools\audio.cpp (
  xcopy /e /i /y tools\audio.cpp %DRONE_OUT%\DroneAudioQt\tools\audio.cpp >nul
)
if exist DFN2_finetune xcopy /i /y DFN2_finetune\*.pth %DRONE_OUT%\DroneAudioQt\DFN2_finetune\ >nul
if exist dpdfnet_repo\model xcopy /e /i /y dpdfnet_repo\model %DRONE_OUT%\DroneAudioQt\dpdfnet_repo\model >nul
if exist models xcopy /e /i /y models %DRONE_OUT%\DroneAudioQt\models >nul
REM ClearVoice weights (loaded from next to the exe)
if exist checkpoints xcopy /e /i /y checkpoints %DRONE_OUT%\DroneAudioQt\checkpoints >nul
echo.
echo EXE at: %DRONE_OUT%\DroneAudioQt\DroneAudioQt.exe
pause
