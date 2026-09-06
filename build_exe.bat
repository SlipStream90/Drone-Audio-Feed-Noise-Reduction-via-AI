@echo off
REM Build DroneAudioApp.exe with PyInstaller (run from the project folder).
REM Needs: pip install -r requirements_app.txt
REM Output: dist\DroneAudioApp\DroneAudioApp.exe  (onedir = most failsafe)
REM
REM Excludes below were verified safe with a full-workload harness
REM (DSP + torch AI + base ONNX AI + plots) during development.
REM DO NOT add torch.distributed / torch.testing /
REM torch.multiprocessing / msgpack to excludes - `import torch` and the
REM base-AI path need them (harness fails without them).
setlocal
cd /d "%~dp0"
if exist dist rmdir /s /q dist
if exist build rmdir /s /q build
del /q DroneAudioApp.spec 2>nul
python -m PyInstaller --noconfirm --clean --onedir --windowed ^
  --name DroneAudioApp ^
  --collect-submodules scipy ^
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
  drone_app_tk.py
echo.
echo EXE at: dist\DroneAudioApp\DroneAudioApp.exe
pause
