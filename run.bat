@echo off
cd /d "%~dp0"
where uv >nul 2>nul || (echo Install uv first: https://docs.astral.sh/uv/ & pause & exit /b 1)
if not exist models\model.int8.onnx uv run --group export python -m scripts.export_onnx
start "" /min cmd /c "timeout /t 10 >nul & start http://localhost:8000/docs"
uv run --env-file stage.env uvicorn app.main:create_app --factory
pause
