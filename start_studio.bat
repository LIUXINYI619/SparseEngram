@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\sparseengram-studio.exe" (
  echo 未找到项目环境 .venv，请先按 README 第 4 节安装。
  pause
  exit /b 1
)

rem 数据目录：记忆版本、资料、聊天记录、设置都保存在这里。可在运行前设置 SPARSEENGRAM_HOME 覆盖。
if "%SPARSEENGRAM_HOME%"=="" set "SPARSEENGRAM_HOME=%~dp0studio_data"

echo SparseEngram Studio 正在启动：http://127.0.0.1:8765
echo 数据目录：%SPARSEENGRAM_HOME%
echo 关闭此窗口即可停止服务。
".venv\Scripts\sparseengram-studio.exe" --data-dir "%SPARSEENGRAM_HOME%" --open %*
pause
