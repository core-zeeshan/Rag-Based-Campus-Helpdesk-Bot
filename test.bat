@echo off
title Campus Helpdesk Bot - Accuracy test
call venv\Scripts\activate.bat
echo Running the RAG accuracy test (uses a fictional sample handbook, not your documents)...
python tests\eval_rag.py
pause
